"""
Gemini Decision 1 picks the lookup before the chat model is asked (1.7.0, off unless turned on).

Without it, a reply built from the speaker's data costs at least two chat requests: one in which the
model asks for a lookup, and one in which it answers from the result. And every request carries the
tool declarations, needed or not. Decision 1 is a separate model with its own free quota (200
requests and 50K input tokens a minute, 10K requests a day). It reads a text, answers multiple-choice
and yes/no questions about it with a probability each, in a few hundred milliseconds, and writes
nothing. Asked about the conversation before the chat model runs, it settles one of three plans:

- Nothing to look up: the chat request goes without tool declarations, which on Gemma is a third to
  half of a plain request's input tokens.
- One lookup it can fully specify (the speaker's collection or copies in a given order, their
  balance, the events): aichat runs it first and puts the result in the message, so the chat model
  can answer in one request instead of two. The tools still go along, for anything more.
- Anything else, or not sure enough: function calling, exactly as without Decision.

Every failure lands on the third plan: an error, a timeout, its quota spent, an answer below
CONFIDENT. So the worst a failure costs is a fraction of a second. The wrong answer that costs
something is the first plan on a message that did need data, which is what CONFIDENT guards.

Decision 1 takes no system instruction, history or tools: the conversation goes in as plain text,
and each question says what it asks. Choice questions always share the probability out between
their options, even when none fits, so every choice here has a way out ("other", or the default
order), and the threshold is checked on the winner.
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

from .gemini_queue import RateLimiter
from .quota import UNMETERED_MODELS, DailyBudget, is_daily_quota_error, retry_delay
from .tokens import DATA, LOOKUP_NOTE_PREFIX, text_tokens
from .tools import COLLECTION_SORTS, INSTANCE_SORTS

log = logging.getLogger("ballsdex.packages.aichat")

DECISION_MODEL = "gemini-decision-1"
assert DECISION_MODEL in UNMETERED_MODELS
# Google's free tier for Decision 1 is 200 requests and 50K input tokens a minute and 10K requests
# a day. Like the chat profiles, aichat stops at 95% of the day's requests.
DECISION_RPM = 200
DECISION_TPM = 50_000
DECISION_DAILY_STOP = 9_500
# Google quotes 150-250 ms. Anything near this limit is a service in trouble, and the turn can go
# ahead without a plan.
DECISION_TIMEOUT_SECONDS = 5.0
# After a 5xx, a timeout or a per-minute 429, the turns of the next minute don't ask.
SET_ASIDE_SECONDS = 60.0
# The longest a turn waits for Decision's pacing (200 a minute is one every 0.3 s). Any longer, and
# the turn goes ahead without a plan.
MAX_WAIT_SECONDS = 1.0
# The probability an answer needs before aichat acts on it. Google's advice is to set it from your
# own traffic; 0.85 is a cautious start, and every decision is logged with its confidence.
CONFIDENT = 0.85
# How much of the conversation Decision reads, newest first. The last message decides; the ones
# before it are there for follow-ups such as "and the rarest?".
INPUT_TOKENS = 1_200
# Google counts a Decision request at about 1.2 times aichat's estimate (1,045 tokens reported for
# 865 estimated, the questions' structure counting for more than their JSON), so the pacer uses
# this until the real count comes back.
ESTIMATE_FACTOR = 1.25
# Only for tests and live checks against another server.
BASE_URL: str | None = None

_INTRO = 'A Discord conversation with a bot for a collectible-catching game. Lines from the bot start with "bot:".'

# Option ID -> (the lookup it runs, what it covers). The order is the order offered.
_LOOKUPS: dict[str, tuple[str | None, str]] = {
    "chat": (
        None,
        (
            "No game data needed: greetings, small talk, jokes, opinions, general knowledge, or something "
            "the conversation already answers."
        ),
    ),
    "collection": (
        "get_my_collection",
        (
            "The speaker's own collection as a whole: how many they own, how complete it is, which kinds "
            "they have, or their rarest, commonest, strongest or toughest kinds."
        ),
    ),
    "copies": (
        "get_my_instances",
        (
            "Particular copies the speaker owns: their best or worst copy, one copy's own stats or bonus, "
            "their latest catches, or their special or favourite copies."
        ),
    ),
    "balance": ("get_my_balance", "How much in-game currency the speaker has."),
    "commands": (
        "list_bot_commands",
        "How to do something with the bot, or which commands it has: how to earn currency, catch, trade, "
        "or what a command does.",
    ),
    "events": ("list_special_events", "Special events: which are on now, which are over, which are coming."),
    "collectible": (
        None,
        (
            "Facts about one particular collectible (its stats, rarity, ability or picture), or a search "
            "through all the collectibles."
        ),
    ),
    # 2.0.0: the owner's facts marked "When asked". Function calling picks the title.
    "notes": (
        "look_up_facts",
        "How this bot or server works, its rules or its people: something the owner may have written notes on.",
    ),
    "other": (None, "Anything else, more than one of these at once, or unclear."),
}
# The lookups that need a name the model has to read out of the message: function calling.
_BY_NAME = {"get_ball_info", "search_collectibles", "get_ball_image"}

_COLLECTION_ORDER = {
    "count": "Most copies first. Also when no particular order is asked for.",
    "rarest": "Rarest kinds first.",
    "commonest": "Commonest kinds first.",
    "recent": "Most recently caught first.",
    "oldest": "Caught longest ago first.",
    "strongest": "Highest attack first.",
    "toughest": "Highest health first.",
}
# Offered under the same words as the collection's orders: against Google, "strongest" came back
# surer than "best_attack" did. Option ID -> (sort_by, description).
_COPIES_ORDER = {
    "latest": ("recent", "Latest catches first."),
    "earliest": ("oldest", "Earliest catches first."),
    "strongest": ("best_attack", "Highest attack first."),
    "toughest": ("best_health", "Highest health first."),
    "weakest": ("worst_attack", "Lowest attack first."),
    "frailest": ("worst_health", "Lowest health first."),
    "rarest": ("rarest", "Rarest first."),
}
assert set(_COLLECTION_ORDER) == set(COLLECTION_SORTS)
assert {sort for sort, _ in _COPIES_ORDER.values()} == set(INSTANCE_SORTS)
# The order each lookup uses when the message asks for none: the tools' own defaults.
_DEFAULT_ORDER = {"collection": "count", "copies": "recent"}

# Yes/no questions: ID -> (question, meaning of yes, meaning of no). Asked against Google,
# "does it ask only about favourites?" came back unsure (0.35 to 0.55) on messages that never
# mention them; "does it mention them?" comes back sure either way.
_FLAGS: dict[str, tuple[str, str, str]] = {
    "named": (
        (
            "Does the last message name one or more particular collectibles, or ask about collectibles "
            "whose name contains some text?"
        ),
        "It names collectibles, as in 'my Frances' or 'how many Germany do I have'.",
        "It names none.",
    ),
    "ordered": (
        (
            "Does the last message ask for a ranking or an order, such as rarest, strongest, weakest, "
            "latest or most?"
        ),
        "It asks for a ranking or an order.",
        "It asks for no particular order.",
    ),
    "specials": (
        "Does the last message mention special or event copies?",
        "It mentions special or event copies.",
        "It doesn't mention them.",
    ),
    "favorites": (
        "Does the last message mention favourites: copies the speaker marked as favourite?",
        "It mentions favourites.",
        "It doesn't mention favourites.",
    ),
    "everything": (
        "Does the last message ask for a full list, or for more than about ten items?",
        "A full list, or more than about ten.",
        "Ten or fewer, or a single answer.",
    ),
}


@dataclass(frozen=True)
class Plan:
    """What the chat model gets this turn."""

    # Send the tool declarations.
    tools: bool = True
    # A lookup to run before the first request, and its arguments.
    lookup: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    # For the log.
    reason: str = "no decision"


def questions(allowed: set[str]) -> dict[str, dict]:
    """The questions for one turn, offering only the lookups this server allows."""
    options = {}
    for option, (tool, description) in _LOOKUPS.items():
        if option == "collectible" and not allowed & _BY_NAME:
            continue
        if tool is not None and tool not in allowed:
            continue
        options[option] = description
    asked = {
        "lookup": {
            "type": "choice",
            "instructions": "Which one lookup in the game's data does the bot need to answer the last "
            "message? The speaker is whoever wrote the last message.",
            "criteria": options,
        },
        "collection_order": {
            "type": "choice",
            "instructions": "If the last message is about the speaker's collection, which order of their "
            "kinds answers it best?",
            "criteria": _COLLECTION_ORDER,
        },
        "copies_order": {
            "type": "choice",
            "instructions": "If the last message is about the speaker's individual copies, which order "
            "answers it best?",
            "criteria": {option: description for option, (_, description) in _COPIES_ORDER.items()},
        },
    }
    for key, (question, yes, no) in _FLAGS.items():
        asked[key] = {
            "type": "noul",
            "instructions": question,
            "criteria": {"true_description": yes, "false_description": no},
        }
    return asked


def conversation_text(history: list[types.Content], max_tokens: int = INPUT_TOKENS) -> str:
    """
    The conversation as Decision reads it: one line per message, the bot's marked "bot:", newest
    kept when it has to be cut, and the last message repeated at the end so there's no doubt which
    one is being answered.
    """

    def line(content: types.Content) -> str:
        text = " ".join(p.text for p in content.parts or [] if p.text).strip()
        return f"bot: {text}" if content.role == "model" else text

    lines = [line(c) for c in history if c.parts]
    if not lines:
        return _INTRO
    last = lines[-1]
    budget = max_tokens - text_tokens(_INTRO) - 2 * text_tokens(last)
    kept: list[str] = []
    for text in reversed(lines[:-1]):
        budget -= text_tokens(text)
        if budget < 0:
            break
        kept.append(text)
    kept.reverse()
    body = "\n".join(kept + [last])
    return f"{_INTRO}\n\n{body}\n\nThe last message, the one the bot is answering:\n{last}"


def _choice(answers: dict, key: str) -> tuple[str | None, float]:
    answer = answers.get(key)
    return getattr(answer, "choice", None), float(getattr(answer, "confidence", 0.0) or 0.0)


def _yes(answers: dict, key: str, sure: float = CONFIDENT) -> bool | None:
    """True or False when Decision is sure enough either way, None when it isn't."""
    p = getattr(answers.get(key), "noul", None)
    if p is None:
        return None
    if p >= sure:
        return True
    if p <= 1 - sure:
        return False
    return None


def read_plan(answers: dict, allowed: set[str], rows_max: int, sure: float = CONFIDENT) -> Plan:
    """
    Turn Decision's answers into a plan, falling back to function calling on any doubt. `sure` is the
    Lookups tab's planning threshold, kept from 0.5 to 1 so that yes and no never overlap.
    """
    sure = min(max(sure, 0.5), 1.0)
    choice, confidence = _choice(answers, "lookup")
    said = f"{choice} at {confidence:.2f}"
    if choice is None or confidence < sure:
        return Plan(reason=f"not sure enough ({said})")
    tool = _LOOKUPS.get(choice, (None, ""))[0]
    if choice == "chat":
        return Plan(tools=False, reason=f"nothing to look up ({said})")
    if tool is None or tool not in allowed or tool == "look_up_facts":
        return Plan(reason=f"function calling for {said}")
    if tool in ("get_my_balance", "list_special_events", "list_bot_commands"):
        return Plan(lookup=tool, reason=said)

    # The collection or the copies: every argument has to be settled, or the model asks itself.
    named = _yes(answers, "named", sure)
    if named is not False:
        return Plan(reason=f"function calling: {said}, but {'a name' if named else 'maybe a name'} to read")
    ordered = _yes(answers, "ordered", sure)
    if ordered is None:
        return Plan(reason=f"function calling: {said}, but unsure whether it asks for an order")
    if ordered:
        order, order_confidence = _choice(answers, f"{choice}_order")
        sort = order if choice == "collection" else _COPIES_ORDER.get(order or "", (None, ""))[0]
        if sort is None or order_confidence < sure:
            return Plan(reason=f"function calling: {said}, but the order is unclear ({order} at {order_confidence:.2f})")
        how = f"{order} at {order_confidence:.2f}"
    else:
        sort, how = _DEFAULT_ORDER[choice], "no order asked"
    args: dict[str, Any] = {"sort_by": sort}
    for flag, arg in (("specials", "specials_only"), ("favorites", "favorites_only")):
        value = _yes(answers, flag, sure)
        if value is None:
            return Plan(reason=f"function calling: {said}, but unsure about {flag}")
        if value:
            args[arg] = True
    everything = _yes(answers, "everything", sure)
    if everything is None:
        return Plan(reason=f"function calling: {said}, but unsure how many")
    if everything:
        args["limit"] = rows_max
    return Plan(lookup=tool, args=args, reason=f"{said}, {how}")


def decision_client(api_key: str, timeout_seconds: float | None = None) -> genai.Client:
    """The client Decision requests go through (scripts/live_check.py uses it too)."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            base_url=BASE_URL,
            # google-genai sends to v1 by default, and Decisions is only on v1beta: v1 answers 404.
            api_version="v1beta",
            timeout=int((timeout_seconds or DECISION_TIMEOUT_SECONDS) * 1000),
            # The SDK retries Decisions up to four times by default, 429s included: that spends
            # the quota a 429 is about, and a plan that comes late is no use.
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _status(exc: BaseException) -> int | None:
    return getattr(exc, "status_code", None) or getattr(exc, "code", None)


class _QuotaView:
    """A Decisions error dressed as the chat API's, so quota.py's 429 readers can parse it."""

    def __init__(self, exc: BaseException):
        self.code = _status(exc)
        # The SDK hands over the error body already parsed; parse it here if it ever doesn't.
        body = getattr(exc, "body", None)
        if isinstance(body, (str, bytes)):
            try:
                body = json.loads(body or "{}")
            except ValueError:
                pass
        self.details = body if body is not None else str(exc)

    def __str__(self) -> str:
        return str(self.details)


class Decider:
    """
    Asks Decision 1 for a plan, within its own quota, and stays out of the way when it can't.

    One per cog, so its pacing and its "not now" state carry from turn to turn. Its requests are
    counted in Daily usage under DECISION_MODEL, but not against `daily_request_budget`, which is
    about the chat models (see quota.UNMETERED_MODELS).
    """

    def __init__(self, budget: DailyBudget):
        self.budget = budget
        self.limiter = RateLimiter(DECISION_RPM, DECISION_TPM)
        # The Lookups tab's planning threshold, set by the cog each turn.
        self.threshold = CONFIDENT
        self._aside_until = float("-inf")
        # Why Decision is off until the bot restarts: an error that won't fix itself.
        self.off: str | None = None

    def unavailable(self, tokens: int) -> str | None:
        """Why Decision can't be asked right now, or None if it can."""
        if self.off:
            return self.off
        if time.monotonic() < self._aside_until:
            return "set aside after an error"
        if DECISION_MODEL in self.budget.exhausted_models:
            return "its daily quota is spent"
        if self.budget.used(DECISION_MODEL) >= DECISION_DAILY_STOP:
            return f"it has reached its daily stop of {DECISION_DAILY_STOP}"
        if self.limiter.wait_time(tokens) > MAX_WAIT_SECONDS:
            # The turn doesn't wait long for a plan: it goes ahead without one.
            return "its per-minute allowance is full"
        return None

    async def plan(self, *, api_key: str, history: list[types.Content], allowed: set[str], rows_max: int) -> Plan:
        """A plan for this turn. Never raises: whatever goes wrong, the plan is function calling."""
        try:
            return await self._plan(api_key, history, allowed, rows_max)
        except Exception:
            log.exception("Lookup planning failed, using function calling")
            return Plan(reason="planning failed")

    async def _plan(self, api_key: str, history: list[types.Content], allowed: set[str], rows_max: int) -> Plan:
        text = conversation_text(history)
        asked = questions(allowed)
        estimate = int((text_tokens(text) + text_tokens(json.dumps(asked))) * ESTIMATE_FACTOR)
        why_not = self.unavailable(estimate)
        if why_not:
            return Plan(reason=f"Decision not asked: {why_not}")

        client = decision_client(api_key)
        entry = await self.limiter.acquire(estimate)
        await self.budget.record(DECISION_MODEL)
        started = time.monotonic()
        try:
            response = await client.aio.decisions.create(model=DECISION_MODEL, input=text, questions=asked)
        except Exception as e:
            return await self._failed(e)
        elapsed = time.monotonic() - started

        usage = getattr(response, "usage", None)
        reported = getattr(usage, "total_input_tokens", None) or None
        RateLimiter.settle(entry, reported)
        await self.budget.record_tokens(DECISION_MODEL, reported, 0)
        if DECISION_MODEL in self.budget.exhausted_models:
            await self.budget.mark_recovered(DECISION_MODEL)

        feedback = getattr(response, "prompt_feedback", None)
        if getattr(feedback, "block_reason", None):
            return Plan(reason=f"Decision blocked the input ({feedback.block_reason})")
        plan = read_plan(response.answers or {}, allowed, rows_max, self.threshold)
        return Plan(
            tools=plan.tools, lookup=plan.lookup, args=plan.args, reason=f"{plan.reason}, in {elapsed:.2f} s"
        )

    async def _failed(self, exc: BaseException) -> Plan:
        status = _status(exc)
        view = _QuotaView(exc)
        if status == 429 and is_daily_quota_error(view):
            await self.budget.mark_exhausted(DECISION_MODEL)
            why = "daily quota spent"
        elif status == 429:
            self.limiter.penalize(min(max(retry_delay(view), 5.0), SET_ASIDE_SECONDS))
            why = "per-minute quota full"
        elif status is not None and 400 <= status < 500:
            # A refused key, a model this key can't use, a request it can't read: asking again on
            # every turn would only repeat it.
            self.off = f"Decision refused aichat's request ({status}); off until the bot restarts"
            log.error(f"{self.off}: {getattr(exc, 'body', None) or exc}")
            return Plan(reason=self.off)
        else:
            # A 5xx, a timeout, a dropped connection.
            self._aside_until = time.monotonic() + SET_ASIDE_SECONDS
            why = "not answering"
        log.warning(f"Decision 1 failed ({why}), using function calling: {exc!r}")
        return Plan(reason=f"Decision failed: {why}")


def lookup_note(name: str, args: dict[str, Any], result: dict) -> str:
    """The text a pre-run lookup's result travels in, added to the message it answers."""
    shown = ", ".join(f"{k}={v}" for k, v in args.items())
    data = json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)
    return (
        f"{LOOKUP_NOTE_PREFIX} before you answer: {name}({shown}) returned {data}. "
        "Answer from it; call a tool only if it doesn't have what the message asks.]"
    )


def note_overhead(name: str, args: dict[str, Any]) -> int:
    """Estimated tokens of a lookup note around its result."""
    return text_tokens(lookup_note(name, args, {}), DATA)
