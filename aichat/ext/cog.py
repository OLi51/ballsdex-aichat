import asyncio
import contextlib
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

import discord
from discord import app_commands
from discord.ext import commands
from google.genai import types

from ballsdex.core.utils.formatting import pagify
from settings.models import settings

from .client import FALLBACK_REPLY, TurnUsage, is_key_error, run_chat
from .decide import Decider
from .gemini_queue import GeminiQueue, ModelLimiters, QueueFullError, TurnStats
from .local import (
    LOCAL,
    WARM_UP_SECONDS,
    LocalBusyError,
    LocalClient,
    LocalLimitError,
    LocalLine,
    is_own_server,
    local_profile,
    model_id,
)
from .profiles import Profile, resolve
from .quota import BudgetExhaustedError, ChainExhaustedError, DailyBudget, UserCooldown
from .tokens import TokenEstimator, content_tokens
from ..models import AIChatSettings, ChatMessage

if TYPE_CHECKING:
    from ballsdex.core.bot import BallsDexBot

log = logging.getLogger("ballsdex.packages.aichat")

# The stock Ballsdex /about description. Most people experimenting never change it, and it
# hardcodes the word "countryballs" — which contradicts a reskinned collectible (e.g. "melodies").
# We only feed the description to the AI if the owner actually customized it away from this.
STOCK_ABOUT_DEFAULT = "Collect countryballs on Discord, exchange them and battle with friends!"

# Shown when the owner's daily request budget is spent. Deliberately warm and specific about
# *when* it comes back, because the alternative — the generic 429 line, over and over for hours —
# reads as the bot being broken rather than resting.
BUDGET_SPENT_REPLY = (
    "I've used up my thinking budget for today — I'll be back to my chatty self tomorrow!"
)

# Reacting costs no API quota and doesn't add a message to the channel, so a user who is going too
# fast still gets told, without the throttle itself becoming the spam. The same reaction answers a
# message turned away at the waiting-list door: to the person, both mean "not now, shortly".
COOLDOWN_REACTION = "⏳"

# /chat's answer when the waiting-list door is shut (see AIChat._admit).
TOO_BUSY_REPLY = "Lots of people are talking to me right now — try again in a minute or two!"

# The reply is free-form generated text, and the bot sets no restrictive allowed_mentions default,
# so a reply containing a user, role or @everyone mention would actually ping it — and a user can
# simply ask for one. Nothing the AI says should ever notify anyone.
NO_PINGS = discord.AllowedMentions.none()

_MENTION_RE = re.compile(r"<(@[!&]?|#)(\d{15,21})>")


def _readable(
    text: str,
    *,
    bot_id: int,
    user_name: Callable[[int], str | None],
    role_name: Callable[[int], str | None],
    channel_name: Callable[[int], str | None],
) -> str:
    """
    Raw Discord mention codes turned into the names people actually see, and the bot's own removed.

    History used to store raw codes like `<@123456789012345678>`: the model can't tell who that is,
    and if it repeats the code, Discord renders it as a mention. A lookup that finds nothing still
    yields readable text rather than the raw code.
    """

    def replace(match: re.Match) -> str:
        kind, ident = match[1], int(match[2])
        if kind in ("@", "@!"):
            if ident == bot_id:
                return ""
            return f"@{user_name(ident) or 'someone'}"
        if kind == "@&":
            return f"@{role_name(ident) or 'a role'}"
        return f"#{channel_name(ident) or 'a channel'}"

    return _MENTION_RE.sub(replace, text).strip()


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s")


async def _command_rows(bot) -> list[dict]:
    """
    The bot's global slash commands for list_bot_commands: "/name sub" and Discord's description.

    Staff commands are left out: any command or group with default permissions set, which Discord
    hides from members without them ("0" means administrators only). So are server-specific
    commands, such as an admin server's, and context-menu commands.

    Names and descriptions go through the tree's translator when it has one, as members see them:
    Ballsdex's renames "countryball" to the bot's collectible, and a model shown "countryball" says
    it. Descriptions keep their first sentence only, since the list has to fit a small model.
    """
    tree = getattr(bot, "tree", None)
    if tree is None:
        return []
    translator = getattr(tree, "translator", None)
    where = app_commands.TranslationContextLocation

    async def shown(text: str, location, data) -> str:
        if translator is None or not text:
            return text
        try:
            context = app_commands.TranslationContext(location=location, data=data)
            translated = await translator.translate(
                app_commands.locale_str(text), discord.Locale.american_english, context
            )
        except Exception:
            return text
        return translated or text

    rows = []
    for command in tree.get_commands(type=discord.AppCommandType.chat_input):
        if getattr(command, "default_permissions", None) is not None:
            continue
        if isinstance(command, app_commands.Group):
            leaves = [c for c in command.walk_commands() if isinstance(c, app_commands.Command)]
        else:
            leaves = [command]
        for leaf in leaves:
            names, node = [], leaf
            while node is not None:
                group = isinstance(node, app_commands.Group)
                names.append(await shown(node.name, where.group_name if group else where.command_name, node))
                node = node.parent
            description = leaf.description if leaf.description not in ("", "…", "...") else ""
            description = await shown(description, where.command_description, leaf)
            description = _SENTENCE_END_RE.split(" ".join(description.split()), maxsplit=1)[0]
            rows.append({"command": "/" + " ".join(reversed(names)), "description": description})
    return sorted(rows, key=lambda r: r["command"])


@dataclass
class _Turn:
    """One accepted message, waiting for or getting its reply."""

    channel_id: int
    author_id: int
    author_name: str
    text: str

    @property
    def history_line(self) -> str:
        return f"{self.author_name}: {self.text}"


def _build_system_prompt(personality: str, speaker: str | None = None, facts: str = "") -> str:
    """
    Bake the bot's identity into every request by prepending the core Ballsdex settings
    (the same values that name the bot everywhere else) ahead of the admin-authored
    personality text. This way the AI always knows which bot it is and what's collected
    without the owner having to repeat it inside the personality field.

    Safeguards, because most people experimenting never touch the default settings:
    - The collectible name (which owners *do* customize) is the source of truth for identity,
      not the /about description (which they usually don't).
    - The /about description is only included if it was genuinely customized and doesn't still
      say "countryball" — otherwise the AI would introduce itself with the wrong collectible.
    - A behavioral guard tells the AI not to over-play its "I'm just a collector bot" identity
      or hide behind it to refuse ordinary requests.
    - 1.9.0, from the first tests with a small local model: it turned down a guessing game to talk
      about collections instead, and made up how the currency is earned. So: join in, and don't
      invent the game's rules, with the owner's `facts` (pinned facts) as the one place they're
      written down. Kept short, since a 4K-context model pays for every line on every turn. No
      language rule: the model answers in the language the chat is in, which is what owners want.
    - `speaker` names who sent the message being answered. A channel's history mixes several people,
      while the "my collection" tools only ever read the current speaker's data — without being told
      who that is, the model would happily answer Bob's "what's my rarest?" from Alice's answer a
      few messages up.
    """
    bot_name = settings.bot_name
    collectible = settings.collectible_name
    collectibles = settings.plural_collectible_name
    about = (settings.about_description or "").strip()

    parts = [
        f'You are the companion AI built into the Discord bot named "{bot_name}". '
        f"In this bot, players collect and trade {collectibles} (singular: {collectible}).",
    ]

    if about and about != STOCK_ABOUT_DEFAULT and "countryball" not in about.lower():
        parts.append(f"Here is how the bot describes itself: {about}")

    parts.append(
        f"Stay in character as part of this specific bot. When people ask what you are, you are "
        f"{bot_name}'s companion, not a generic assistant."
    )

    parts.append(
        "Talk like a normal, friendly person. Don't constantly announce that you're an AI, a bot, "
        f"or a {collectible} collector, and never hide behind that identity to dodge ordinary "
        'requests (avoid lines like "I\'m just a Discord collector bot, I can\'t do that"). If you '
        "genuinely can't help with something, say so briefly and naturally without exaggerating your "
        "limitations. Keep replies concise and in character."
    )

    parts.append("Join in with games and off-topic chat; don't steer every talk back to the game.")

    # The currency only when the game has one, as with the balance lookup (tools.build_tools).
    things = collectibles
    if settings.currency_enabled:
        things += f" or {settings.currency_plural or 'currency'}"
    sources = "the owner's facts below and your lookups" if facts.strip() else "your lookups"
    parts.append(
        f"Never make up how {bot_name} works (how to get {things}, commands, events, rules). "
        f"Go by {sources}; if they don't say, say you're not sure. When a lookup would help, use it "
        "now instead of saying you will."
    )

    # The personality field has a model-level default, but guard against it being blanked out.
    parts.append(
        "--- Your personality and behavior (set by the bot owner) ---\n"
        + (personality.strip() or "Be warm, brief, and friendly.")
    )

    if facts.strip():
        parts.append(
            "--- Facts about this bot and server (set by the bot owner; trust these over your guesses) "
            "---\n" + facts.strip()
        )

    if speaker:
        parts.append(
            f"--- This turn ---\nYou are replying to {speaker}, who sent the latest message. Earlier "
            "messages may be from other people; each one starts with its author's name. Tools about "
            f'"my" collection, copies or balance return {speaker}\'s own data, so never present what '
            f"was said about someone else's collection as {speaker}'s — look it up instead."
        )

    return "\n\n".join(parts)


async def _send_reply(send: Callable[..., Awaitable], text: str, attachment_path: Path | None = None):
    # pagify() (not a hand-rolled fixed-size slicer) breaks on line boundaries where possible, and
    # still escapes mass mentions as a second line of defence behind NO_PINGS. It yields nothing for
    # empty/whitespace-only text (it strips before checking), so fall back to a placeholder rather
    # than silently sending nothing.
    chunks = list(pagify(text)) or ["(empty response)"]
    file = discord.File(attachment_path) if attachment_path and attachment_path.exists() else None
    for i, chunk in enumerate(chunks):
        kwargs = {"file": file} if file and i == len(chunks) - 1 else {}
        await send(chunk, allowed_mentions=NO_PINGS, **kwargs)


def _fit_history(history: list[types.Content], budget: int) -> list[types.Content]:
    """
    The newest messages of `history` that fit in `budget` estimated tokens, oldest first.

    max_history counts messages, and messages vary wildly in length: ten one-liners and ten pasted
    walls of text cost very different amounts, and Gemma re-sends all of it on every tool round
    against a 16K-a-minute token quota. A window cut this way may open on a reply whose question
    was cut, so a leading reply goes too, as in _build_history.
    """
    kept: list[types.Content] = []
    used = 0
    for content in reversed(history):
        cost = content_tokens(content)
        if used + cost > budget:
            break
        kept.append(content)
        used += cost
    kept.reverse()
    while kept and kept[0].role == "model":
        kept.pop(0)
    return kept


def _brief(exc: BaseException) -> str:
    """
    An error for a log line that follows the turn's own: a failed chain is already itemised there
    (TurnUsage.summary), so only its size is repeated; anything else, in full.
    """
    failures = getattr(exc, "failures", None)
    if failures is not None:
        return f"all {len(failures)} attempts failed (see the turn line above)"
    return repr(exc)


def _friendly_error(exc: Exception) -> str:
    """
    What to tell the person, judged from every model that was tried, not just the last one.

    A refused key wins: nothing works until the owner fixes it, so retrying is pointless and they
    should know who can fix it. Otherwise any quota error means "busy, try later" — a chain that
    ended on, say, a stale fallback ID would read as a mysterious failure when the real cause was
    the primary being out of quota.
    """
    errors = [e for _, e in getattr(exc, "failures", None) or [("", exc)]]
    if any(is_key_error(e) for e in errors):
        return "I can't think right now — my API key isn't being accepted. Let the bot owner know!"
    if any(getattr(e, "code", None) == 429 for e in errors):
        return "I've hit my usage limit for the moment — give me a little while and try again!"
    return "Something went wrong on my end trying to think of a reply. Try again in a bit?"


class AIChat(commands.Cog):
    """
    A chatty companion cog: mention the bot or DM it to talk, powered by Gemini, a model of the
    owner's own, or both (see _answer).
    """

    def __init__(self, bot: "BallsDexBot"):
        self.bot = bot
        # a single queue serializes every Gemini call this bot makes (across every guild
        # it's in), so a shared API key never gets hit with concurrent requests or bursts
        # past its per-minute quota. Requests just wait their turn.
        self.queue = GeminiQueue()
        self.queue.start()
        # Quota protection, both configured live from the settings row on each use.
        self.cooldown = UserCooldown()
        self.budget = DailyBudget()
        self.decider = Decider(self.budget)
        # Learned across turns: how far the token estimate is off per model, and what a turn costs
        # (for the waiting-list door).
        self.estimator = TokenEstimator()
        self.stats = TurnStats()
        # People with a turn waiting in the queue or being answered. The cooldown alone spaces out
        # *arrivals*; when a turn takes longer than the cooldown, one person could still stack
        # several turns in the queue that everyone else then waits behind.
        self._active: set[int] = set()
        # The local model (local.py): its own line, so a slow local reply never holds up the cloud
        # queue, and its own pacing, for hosted gateways with a per-minute limit.
        self.local_line = LocalLine()
        self.local_limiters = ModelLimiters()
        self._warm_task: asyncio.Task | None = None

    async def cog_load(self):
        # A local model on this machine or network is loaded now, while nobody is waiting, rather
        # than by the first message after a restart. Not a hosted gateway: there every request
        # counts, and there is nothing to load.
        config = await AIChatSettings.objects.afirst()
        if config and config.enabled and config.local_ready and is_own_server(config.local_base_url):
            self._warm_task = asyncio.create_task(self._warm_up(config))

    def cog_unload(self):
        self.queue.stop()
        if self._warm_task is not None:
            self._warm_task.cancel()

    async def _warm_up(self, config: AIChatSettings):
        model = model_id(config)
        client = LocalClient(
            base_url=config.local_base_url,
            api_key=config.local_api_key,
            timeout=max(float(config.local_timeout_seconds), WARM_UP_SECONDS),
            context_tokens=config.local_context_tokens,
        )
        try:
            seconds = await client.warm_up(model)
        except Exception as e:
            log.info(f"Couldn't warm up the local model {model}; the first message will load it: {e!r}")
            return
        log.info(f"Local model {model} is loaded and ready ({seconds:.1f} s)")

    def _admit(self, config: AIChatSettings, user_id: int) -> str | None:
        """
        Claim a turn for this person, or say why not. None means admitted.

        Checking and claiming happen in one synchronous step — no await in between — so two
        messages from the same person arriving together can't both pass. Every admitted turn must
        end with _release(), in a finally.

        Both entry points share one cooldown bucket per person. Keeping them separate — as they
        were, with /chat on a hardcoded decorator — means raising one limit just moves the traffic
        to the other, and the decorator couldn't read the setting anyway.

        The waiting-list door: turns run one at a time, so a busy moment builds a line, and on a
        free-tier key the line moves at the pace of the quota, not of the model. The tenth person
        in it would wait minutes for a one-line answer. When the estimated wait (see TurnStats)
        passes max_wait_seconds, the message is turned away now instead. It doesn't use up the
        person's cooldown: trying again soon is exactly what they're told to do. With a local model
        that has room, the message goes to it instead (see _route). With only a local model, the
        door is the local line's own.
        """
        self.cooldown.seconds = config.user_cooldown_seconds
        retry_after = self.cooldown.retry_after(user_id)
        if retry_after > 0:
            # Rounded up, so "1s" never means "actually still 0.4s away, try again".
            return f"Give me a moment to catch up — try again in {math.ceil(retry_after)}s."
        if user_id in self._active:
            return "I'm still working on your last message — give me a moment!"
        self.local_line.configure(config.local_max_concurrent)
        if not config.api_key:
            if not self.local_line.can_wait:
                log.info("Waiting list full: every local slot is busy and the line is full")
                return TOO_BUSY_REPLY
        elif self._cloud_too_busy(config) and not (config.local_ready and self.local_line.has_room):
            wait = self._cloud_wait(config)
            log.info(f"Waiting list full: about {wait:.0f}s for {self.queue.turns_ahead} turns ahead")
            return TOO_BUSY_REPLY
        self.cooldown.stamp(user_id)
        self._active.add(user_id)
        return None

    def _release(self, user_id: int):
        self._active.discard(user_id)

    def _cloud_wait(self, config: AIChatSettings) -> float:
        return self.stats.estimated_wait(self.queue.turns_ahead, resolve(config))

    def _cloud_too_busy(self, config: AIChatSettings) -> bool:
        return config.max_wait_seconds > 0 and self._cloud_wait(config) > config.max_wait_seconds

    async def _get_settings(self) -> AIChatSettings | None:
        config = await AIChatSettings.objects.afirst()
        if not config or not config.enabled or not (config.api_key or config.local_ready):
            return None
        return config

    async def _build_history(self, channel_id: int, limit: int) -> list[types.Content]:
        """The latest `limit` stored messages of this channel, oldest first."""
        if limit <= 0:
            return []
        rows = [
            row
            async for row in ChatMessage.objects.filter(channel_id=channel_id).order_by("-created_at", "-pk")[:limit]
        ]
        rows.reverse()
        # A window that starts mid-exchange opens on a reply to a question that's no longer there.
        while rows and rows[0].role == ChatMessage.Role.ASSISTANT:
            rows.pop(0)
        history: list[types.Content] = []
        for row in rows:
            part = types.Part.from_text(text=row.content)
            if row.role == ChatMessage.Role.ASSISTANT:
                history.append(types.ModelContent(parts=[part]))
            else:
                history.append(types.UserContent(parts=[part]))
        return history

    async def _save_exchange(self, turn: _Turn, reply: str, model: str = ""):
        # One insert for both rows, the question first, so they share a timestamp order and the
        # (created_at, pk) ordering keeps the pair together. The reply keeps the model that wrote it.
        await ChatMessage.objects.abulk_create(
            [
                ChatMessage(
                    channel_id=turn.channel_id, author_id=turn.author_id, role=ChatMessage.Role.USER,
                    content=turn.history_line,
                ),
                ChatMessage(
                    channel_id=turn.channel_id, author_id=None, role=ChatMessage.Role.ASSISTANT, content=reply,
                    model=model[: ChatMessage.MODEL_LENGTH],
                ),
            ]
        )

    async def _trim_history(self, channel_id: int, max_history: int):
        keep_ids = [
            pk
            async for pk in ChatMessage.objects.filter(channel_id=channel_id)
            .order_by("-created_at", "-pk")
            .values_list("pk", flat=True)[:max_history]
        ]
        if keep_ids:
            await ChatMessage.objects.filter(channel_id=channel_id).exclude(pk__in=keep_ids).adelete()

    async def _chain(self, config: AIChatSettings, profile: Profile) -> list[str]:
        """
        The models this turn may use, best first, or a BudgetExhaustedError saying why there are none.

        Refreshes today's counts (budget.check), then drops models past the profile's daily stop.
        """
        await self.budget.check(config.daily_request_budget)
        chain = list(profile.models)
        stopped = self.budget.stopped(chain, profile.daily_stop)
        if stopped:
            chain = [m for m in chain if m not in stopped]
            if not chain:
                raise BudgetExhaustedError(f"every model has reached the daily stop of {profile.daily_stop} requests")
        if self.budget.chain_spent(chain):
            raise ChainExhaustedError("every model in the chain has spent its daily quota")
        return chain

    async def _local_chain(self, profile: Profile) -> list[str]:
        """The local model, or a LocalLimitError once it has reached its daily limit."""
        chain = list(profile.models)
        if profile.daily_stop:
            await self.budget.refresh()
            if self.budget.stopped(chain, profile.daily_stop):
                raise LocalLimitError(f"the local model has reached its daily limit of {profile.daily_stop} requests")
        return chain

    async def _run_turn(self, config: AIChatSettings, turn: _Turn, local: bool = False) -> tuple[str, Path | None]:
        """
        One whole turn, run as a single queue job (or, for the local model, in its own line).

        Everything that depends on what came before happens here, in the queue's single worker,
        rather than when the message arrived:
        - The budget is checked when the turn actually starts. Checked at arrival, every message
          queued behind the last affordable turn passed the check, and all of them then ran.
        - History is read now, so it includes every turn that finished while this one waited, in
          order. Read at arrival, two turns in one channel each saw the other's question but not its
          answer, and saved their rows in whatever order they finished.
        - The question is stored together with its answer, and only once there is one. Stored at
          arrival, every failed turn left an unanswered question that was replayed as context on
          every later turn — and was never trimmed, since trimming only ran after a success.

        A local turn runs beside the queue rather than in it, so it and a Google turn in the same
        channel at the same moment don't see each other's exchange. With one local slot (the
        default), local turns are still in order among themselves.

        Every turn that gets this far writes one log line (1.9.0), answered or not: the model that
        answered, the ones that failed before it, the lookups, tokens and time (TurnUsage.summary).
        """
        if local:
            profile = local_profile(config)
            chain = await self._local_chain(profile)
        else:
            profile = resolve(config)
            self.queue.configure(profile)
            chain = await self._chain(config, profile)

        # The current message is added in memory below, so read one fewer from the database. At
        # least the message itself is always sent, whatever max_history says.
        max_history = max(config.max_history, 1)
        history = await self._build_history(turn.channel_id, max_history - 1)
        current = types.UserContent(parts=[types.Part.from_text(text=turn.history_line)])
        if profile.history_tokens:
            history = _fit_history(history, profile.history_tokens - content_tokens(current))
        history.append(current)

        usage = TurnUsage()
        if local:
            usage.plan = "not asked (local)"
        started = time.monotonic()
        ask = self._ask_local if local else self._ask
        route = "local" if local else profile.key
        try:
            reply, attachment_path = await ask(config, profile, chain, turn, history, usage)
        except BaseException as e:
            # BaseException: the job timeout (the queue's, or the local line's) cancels the turn, and
            # that is the turn the log most needs to explain. Unloading the cog cancels it too.
            if isinstance(e, asyncio.CancelledError):
                why = "was cancelled (job timeout?)"
            else:
                why = f"failed ({type(e).__name__})"
            elapsed = time.monotonic() - started
            log.warning(f"Turn for {turn.author_name} ({route}) {why} after {elapsed:.1f} s: {usage.summary()}")
            raise
        finally:
            # The waiting-list door estimates the cloud queue's wait, which local turns don't add to.
            if usage.requests and not local:
                self.stats.observe(time.monotonic() - started, usage.requests, usage.input_tokens)

        # The "tangled up" line is an apology, not an answer; keeping it would only teach the model
        # to repeat it. The question goes too, so retrying doesn't send it twice.
        gave_up = reply == FALLBACK_REPLY
        log.info(
            f"Turn for {turn.author_name} ({route}) {'gave up' if gave_up else 'done'} in "
            f"{time.monotonic() - started:.1f} s: {usage.summary()}"
        )
        if not gave_up:
            await self._save_exchange(turn, reply, usage.answered_by or "")
            await self._trim_history(turn.channel_id, max_history)
        return reply, attachment_path

    async def _ask(
        self,
        config: AIChatSettings,
        profile: Profile,
        chain: list[str],
        turn: _Turn,
        history: list[types.Content],
        usage: TurnUsage,
    ) -> tuple[str, Path | None]:
        return await run_chat(
            api_key=config.api_key,
            models=chain,
            system_prompt=_build_system_prompt(config.personality, speaker=turn.author_name, facts=config.facts),
            history=history,
            discord_id=turn.author_id,
            allow_stats=config.allow_stats_lookup,
            allow_artwork=config.allow_artwork,
            allow_events=config.allow_special_events,
            allow_web_search=config.allow_web_search,
            limiters=self.queue.limiters,
            on_request=self.budget.record,
            # Read once per turn from the budget's cache, which check() has just refreshed from the
            # database — so this survives a restart and costs no extra query.
            exhausted_models=self.budget.exhausted_models,
            on_daily_exhausted=self.budget.mark_exhausted,
            on_daily_recovered=self.budget.mark_recovered,
            profile=profile,
            estimator=self.estimator,
            on_usage=self.budget.record_tokens,
            usage=usage,
            decider=self.decider if config.decide_lookups else None,
            bot_commands=await _command_rows(self.bot),
        )

    async def _ask_local(
        self,
        config: AIChatSettings,
        profile: Profile,
        chain: list[str],
        turn: _Turn,
        history: list[types.Content],
        usage: TurnUsage,
    ) -> tuple[str, Path | None]:
        """
        _ask for the local model: the same tool loop and caps, without Google's extras (web search,
        lookup planning, daily-quota flags), and paced only if the settings ask for it.
        """
        limiters = None
        if config.local_requests_per_minute:
            self.local_limiters.set_rate(config.local_requests_per_minute)
            limiters = self.local_limiters
        client = LocalClient(
            base_url=config.local_base_url,
            api_key=config.local_api_key,
            timeout=profile.request_timeout,
            context_tokens=config.local_context_tokens,
        )
        return await run_chat(
            api_key="",
            client=client,
            models=chain,
            system_prompt=_build_system_prompt(config.personality, speaker=turn.author_name, facts=config.facts),
            history=history,
            discord_id=turn.author_id,
            allow_stats=config.allow_stats_lookup,
            allow_artwork=config.allow_artwork,
            allow_events=config.allow_special_events,
            limiters=limiters,
            on_request=self.budget.record,
            profile=profile,
            estimator=self.estimator,
            on_usage=self.budget.record_tokens,
            usage=usage,
            bot_commands=await _command_rows(self.bot),
        )

    async def _ask_cloud(self, config: AIChatSettings, turn: _Turn) -> tuple[str, Path | None]:
        # Before submitting, so the job timeout for this turn is already the profile's: the queue
        # reads it when the job starts.
        self.queue.configure(resolve(config))
        return await self.queue.submit(lambda: self._run_turn(config, turn))

    async def _run_local(self, config: AIChatSettings, turn: _Turn) -> tuple[str, Path | None]:
        profile = local_profile(config)
        self.local_line.configure(config.local_max_concurrent)
        return await self.local_line.run(lambda: self._run_turn(config, turn, local=True), profile.job_timeout)

    def _route(self, config: AIChatSettings) -> str:
        """
        Where a turn that could go either way goes first: LOCAL or "cloud".

        Only to a local model with a free slot: one already busy would make the turn wait, while
        Google may answer at once. Then always in First mode, and in Fallback mode when Google's
        waiting list is too long to join (the turn the door in _admit let through for it).
        """
        self.local_line.configure(config.local_max_concurrent)
        if not self.local_line.has_room:
            return "cloud"
        if config.local_mode == AIChatSettings.LocalMode.FIRST or self._cloud_too_busy(config):
            return LOCAL
        return "cloud"

    async def _answer(self, config: AIChatSettings, turn: _Turn) -> tuple[str, Path | None]:
        """
        The reply to an admitted turn, from Google, the local model, or one after the other.

        Without a local model, Google; without an API key, the local model. With both, the turn
        goes where _route says, and if that fails, to the other. A local model gets the turns
        Google fails whichever its mode: a budget or daily limit reached, an error, a full queue.
        When both fail, Google's error is the one reported, since that says why Google couldn't
        answer.
        """
        if not config.local_ready:
            return await self._ask_cloud(config, turn)
        if not config.api_key:
            return await self._run_local(config, turn)
        if self._route(config) == LOCAL:
            try:
                return await self._run_local(config, turn)
            except Exception as e:
                log.warning(f"The local model couldn't answer, asking Google instead: {_brief(e)}")
                return await self._ask_cloud(config, turn)
        try:
            return await self._ask_cloud(config, turn)
        except Exception as cloud_error:
            log.warning(f"Google couldn't answer, asking the local model instead: {_brief(cloud_error)}")
            try:
                return await self._run_local(config, turn)
            except Exception as e:
                log.warning(f"The local model couldn't answer either: {_brief(e)}")
                raise cloud_error from None

    async def _converse(
        self,
        config: AIChatSettings,
        turn: _Turn,
        send: Callable[..., Awaitable],
        typing: Callable[[], contextlib.AbstractAsyncContextManager],
    ):
        """Answer an admitted turn, wait for it, and send whatever came of it."""
        try:
            async with typing():
                reply, attachment_path = await self._answer(config, turn)
        except BudgetExhaustedError:
            await _send_reply(send, BUDGET_SPENT_REPLY)
            return
        except (QueueFullError, LocalBusyError) as e:
            await _send_reply(send, str(e))
            return
        except Exception as e:
            log.error(f"Chat request failed: {e!r}")
            await _send_reply(send, _friendly_error(e))
            return
        await _send_reply(send, reply, attachment_path)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        if message.author.bot or not self.bot.user:
            return

        is_dm = message.guild is None
        if not is_dm and self.bot.user not in message.mentions:
            return

        users = {u.id: u.display_name for u in message.mentions}
        roles = {r.id: r.name for r in message.role_mentions}
        channels = {c.id: getattr(c, "name", None) for c in message.channel_mentions}
        text = _readable(
            message.content,
            bot_id=self.bot.user.id,
            user_name=users.get,
            role_name=roles.get,
            channel_name=channels.get,
        )
        if not text:
            return

        config = await self._get_settings()
        if not config:
            return
        # The channel whitelist only restricts server channels; DMs are always allowed (the user
        # explicitly chose to message the bot directly). Checked before the cooldown: a message the
        # bot ignores must neither get a reaction nor use up the person's cooldown.
        if not is_dm and config.allowed_channels and message.channel.id not in config.allowed_channels:
            return

        if self._admit(config, message.author.id) is not None:
            try:
                await message.add_reaction(COOLDOWN_REACTION)
            except discord.HTTPException:
                # Missing Add Reactions, or the message vanished. The throttle still applied, and
                # failing to signal it is not worth a log line on every rate-limited message.
                pass
            return

        turn = _Turn(message.channel.id, message.author.id, message.author.display_name, text)
        try:
            await self._converse(config, turn, message.channel.send, message.channel.typing)
        finally:
            self._release(message.author.id)

    @app_commands.command(name="chat")
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    # No @app_commands.checks.cooldown here on purpose: a decorator's interval is fixed at import
    # time, so it could neither honour user_cooldown_seconds nor share a bucket with the mention
    # path — and a per-path cooldown just relocates the spam. See _admit.
    async def chat(self, interaction: discord.Interaction, message: str):
        """
        Chat with the bot directly, without needing to mention it.

        Parameters
        ----------
        message: str
            What do you want to say?
        """
        # Every refusal is answered before deferring. After a public defer, Discord turns the first
        # followup into an edit of the "thinking…" message and ignores its ephemeral flag, so
        # refusals sent that way were posted for the whole channel to see.
        async def refuse(text: str):
            await interaction.response.send_message(text, ephemeral=True)

        config = await self._get_settings()
        if not config:
            await refuse("Chat isn't set up on this server yet.")
            return

        # guild_id, not guild: when the bot isn't in the server where the command was used,
        # `guild` is None there too, and that must not count as a DM that skips the whitelist.
        is_dm = interaction.guild_id is None
        if not is_dm and config.allowed_channels and interaction.channel_id not in config.allowed_channels:
            await refuse("I can't chat in this channel.")
            return

        guild = interaction.guild

        def user_name(user_id: int) -> str | None:
            user = (guild.get_member(user_id) if guild else None) or self.bot.get_user(user_id)
            return user.display_name if user else None

        text = _readable(
            message,
            bot_id=self.bot.user.id if self.bot.user else 0,
            user_name=user_name,
            role_name=lambda i: getattr(guild.get_role(i) if guild else None, "name", None),
            channel_name=lambda i: getattr(guild.get_channel(i) if guild else None, "name", None),
        )
        if not text:
            await refuse("Say something and I'll answer!")
            return

        refusal = self._admit(config, interaction.user.id)
        if refusal is not None:
            await refuse(refusal)
            return

        turn = _Turn(interaction.channel_id, interaction.user.id, interaction.user.display_name, text)
        try:
            await interaction.response.defer(thinking=True)
            await self._converse(config, turn, interaction.followup.send, contextlib.nullcontext)
        finally:
            self._release(interaction.user.id)

    @app_commands.command(name="forget")
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def forget(self, interaction: discord.Interaction):
        """
        Clear the bot's memory of this channel's conversation.
        """
        await ChatMessage.objects.filter(channel_id=interaction.channel_id).adelete()
        await interaction.response.send_message("Alright, clean slate!", ephemeral=True)
