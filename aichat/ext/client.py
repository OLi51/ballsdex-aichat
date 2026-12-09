import asyncio
import importlib
import logging
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .. import overrides
from .decide import Decider, Plan, lookup_note, note_overhead
from .gemini_queue import ModelLimiters, RequestTooLargeError
from .profiles import Profile
from .quota import is_daily_quota_error, model_name, retry_delay
from .tokens import TokenEstimator, data_tokens, request_tokens, text_tokens
from .tools import MEDIA_TOOLS, ToolContext, build_tools, dispatch, outside_names, shrink_result

log = logging.getLogger("ballsdex.packages.aichat")

# Each round is one API request, and the final text answer needs a round of its own — so N
# chained lookups cost N+1. Five allows the longest chain we actually see (rarest species → its
# individual copies → base stats → artwork → answer) and caps a worst-case turn at five requests.
# Rounds are only spent when the model uses them, and parallel calls share a round.
MAX_TOOL_ROUNDS = 5
FALLBACK_REPLY = "I got a bit tangled up thinking about that one — mind trying again?"

# One request that hangs should cost that model, not the whole turn: without a per-request limit a
# stalled connection sat there until the queue's job timeout killed the turn, and the fallback
# models never got a chance. A flash-lite reply takes seconds, so a minute is a ceiling, not a
# target. Profiles set their own (Gemma is slower).
REQUEST_TIMEOUT_SECONDS = 60

# How long a model is kept out of the rotation after a per-minute 429, whatever the 429 asks for:
# at least long enough not to collect another one at once, never so long that a bad hint stalls it.
# Advanced: minute_off_min and minute_off_max (5 and 60 seconds).
#
# How long a model that failed on the server's side (a 5xx, or no answer in time) is tried after
# the others: a minute the first time, longer each time it fails again, until it answers (1.9.0).
# Gemma's free tier has answered 503 for minutes at a time and hung for half a minute. A single
# minute (1.6.1) had worn off by the next turn, so a model that was down all day still led every
# turn with a failure. The Limits tab's back-off (overrides.backoff_seconds: 1, 2, 5, 15 minutes).

# Gemma 4 thinks before every answer unless told not to, and on the free tier that is slow: a
# 26-token answer has come with 242 tokens of thinking. "minimal" is the level the API accepts for
# Gemma 4 (a thinking budget, or "low", is refused with a 400). Gemini models keep their default.
# Matched against the model name without "local:" and with any gateway prefix ("google/"), so a
# local Gemma 4 (gemma4:e4b on Ollama) is asked too; LocalClient sends it as reasoning_effort.
# Advanced: thinking_levels, {pattern: level}.
# Models that refused the thinking level anyway (a 400 about thinking): asked without it from then on.
_THINKING_REFUSED: set[str] = set()

# Tokens kept spare when cutting tool results to fit the request cap: the estimate is calibrated to
# err high, but not by a fixed amount. Advanced: fit_margin (200).

# Turn-level defaults for when no profile is given: 1.5.1's behaviour, no token caps.
_DEFAULT_PROFILE = Profile(
    key="default", models=(), requests_per_minute=12, tool_rounds=MAX_TOOL_ROUNDS, request_timeout=REQUEST_TIMEOUT_SECONDS
)


@dataclass
class TurnUsage:
    """
    What one turn cost and how it went: API requests made, input/output tokens as reported (or
    estimated), and, for the turn's log line (1.9.0), which model answered, which failed before it
    and why, the lookups that ran and what lookup planning decided.
    """

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    models: list[str] = field(default_factory=list)
    answered_by: str | None = None
    failed: list[tuple[str, str]] = field(default_factory=list)
    lookups: list[str] = field(default_factory=list)
    plan: str | None = None
    # Replies that came back with neither text nor a lookup, each asked again while rounds were left.
    empty: int = 0

    def summary(self) -> str:
        """The turn in one line, for the log: who answered or that nobody did, then the cost."""
        failed = ", ".join(f"{model} {why}" for model, why in self.failed)
        if self.answered_by:
            head = f"answered by {self.answered_by}" + (f" (after {failed})" if failed else "")
        else:
            head = f"not answered ({failed or 'no model tried'})"
        lookups = ", ".join(self.lookups) or "none"
        plan = f", plan: {self.plan}" if self.plan else ""
        empty = f" ({self.empty} came back empty)" if self.empty else ""
        return (
            f"{head}; {self.requests} request{'' if self.requests == 1 else 's'}{empty}, lookups {lookups}, "
            f"{self.input_tokens:,} in / {self.output_tokens:,} out tokens{plan}"
        )

    def add(self, other: "TurnUsage"):
        """Count another lane's try at the same turn (2.0.0: one Turn record however many lanes tried)."""
        self.requests += other.requests
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.models += other.models
        self.failed += other.failed
        self.empty += other.empty
        if other.answered_by:
            self.answered_by = other.answered_by
            self.lookups = list(other.lookups)
        self.plan = self.plan or other.plan


@dataclass
class _Meter:
    """Everything _run_once needs to size, pace and account for its requests."""

    profile: Profile
    system_prompt: str
    decls: list[types.FunctionDeclaration]
    limiters: ModelLimiters | None
    estimator: TokenEstimator | None
    usage: TurnUsage
    on_request: Callable[[str], Awaitable[None]] | None = None
    on_usage: Callable[[str, int, int], Awaitable[None]] | None = None

    def estimate(self, model: str, contents: list[types.Content], with_tools: bool) -> tuple[int, int]:
        """(raw estimate, estimate scaled for this model) of a request's input tokens."""
        raw = request_tokens(self.system_prompt, self.decls if with_tools else [], contents)
        scaled = self.estimator.scale(model, raw) if self.estimator else raw
        return raw, scaled

    def factor(self, model: str) -> float:
        return self.estimator.factor(model) if self.estimator else 1.0


def _network_errors() -> tuple[type[BaseException], ...]:
    """
    Failures that say nothing about the model, only that this request didn't get through — so the
    next model in the chain may well work.

    Which HTTP library raises them depends on what's installed: google-genai uses aiohttp when it's
    there (it always is under discord.py), and otherwise httpx, or httpx2 in newer releases. Each
    is collected only if importable, so no particular one becomes a dependency. TimeoutError
    covers both libraries' timeouts and, like refused and reset connections, is an OSError.
    """
    errors: list[type[BaseException]] = [asyncio.TimeoutError, OSError]
    for module, name in (("aiohttp", "ClientError"), ("httpx", "HTTPError"), ("httpx2", "HTTPError")):
        try:
            errors.append(getattr(importlib.import_module(module), name))
        except (ImportError, AttributeError):
            pass
    return tuple(errors)


NETWORK_ERRORS = _network_errors()


class ChainFailedError(Exception):
    """
    Every attempt in the model chain failed. Carries each (model, error) pair, in the order tried.

    Raising only the last error, as before, made the reply depend on whichever model happened to be
    tried last: a quota-exhausted primary followed by a stale fallback ID read as a generic failure,
    when the real story was "out of quota".
    """

    def __init__(self, failures: list[tuple[str, BaseException]]):
        self.failures = failures
        super().__init__("; ".join(f"{model}: {exc}" for model, exc in failures) or "no models to try")


def is_key_error(exc: BaseException) -> bool:
    """
    True when the API key itself was refused, so every model in the chain would fail the same way.

    401 and 403 are about the key or its project, not a particular model. An invalid key is the odd one
    out: Google reports it as a 400 with reason API_KEY_INVALID. Every other 400 is left alone on
    purpose, because those are usually model-specific (a feature one model doesn't support) — the
    exact case a fallback model is there for.
    """
    code = getattr(exc, "code", None)
    if code in (401, 403):
        return True
    if code == 400:
        text = f"{getattr(exc, 'details', '')} {exc}"
        return "API_KEY_INVALID" in text or "API key not valid" in text
    return False


def model_supports_search(model: str) -> bool:
    """
    Heuristic for whether a model can use Google Search grounding on the free tier.

    Search grounding is available on Gemini 1.5 and 2.x; on Gemini 3.x the free search-grounding
    quota is zero (a grounded call just 429s), so we don't bother attaching the search tool there.
    Web search is a secondary nicety here — the bot's real value is its own tools, so we keep this
    simple rather than maintaining an exhaustive capability table.
    """
    m = model.lower()
    return any(tag in m for tag in ("gemini-2", "gemini-1.5"))


def thinking_config(model: str, level: str | None = None) -> types.ThinkingConfig | None:
    """
    The thinking level to ask `model` for, or None for the model's own default. `level` is the step's
    own (2.0.0): "auto" (or none given) goes by Advanced's thinking_levels; "none" is as little as the model
    allows, which an OpenAI-compatible server gets as reasoning_effort "none".
    """
    if model in _THINKING_REFUSED:
        return None
    if level and level != "auto":
        chosen = STEP_THINKING.get(level)
        return types.ThinkingConfig(thinking_level=chosen) if chosen else None
    name = model_name(model).lower()
    for pattern, found in overrides.value("thinking_levels").items():
        try:
            matched = re.search(pattern, name)
        except re.error:
            continue
        if matched and STEP_THINKING.get(found):
            return types.ThinkingConfig(thinking_level=STEP_THINKING[found])
    return None


# A step's thinking setting (2.0.0) as a level.
STEP_THINKING = {
    "none": types.ThinkingLevel.MINIMAL,
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}

# A step's safety setting (Google only) is one threshold for every category it can set.
_HARM_CATEGORIES = (
    types.HarmCategory.HARM_CATEGORY_HARASSMENT,
    types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
    types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
    types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
)


def generation(step: dict | None, reply_tokens: int | None = None) -> dict[str, Any]:
    """
    A step's generation settings (2.0.0), as GenerateContentConfig fields: temperature, top_p, the
    output cap (the step's own, else the reply length's), stop sequences, safety, and extra fields
    for the request body (an OpenAI-compatible server's own options, or Google's). LocalClient reads
    the same fields back into an OpenAI request. Anything unreadable is left out, with a warning,
    rather than failing the turn.
    """
    step = step or {}
    fields: dict[str, Any] = {}
    for key, kind in (("temperature", float), ("top_p", float), ("max_output_tokens", int)):
        if step.get(key) in (None, ""):
            continue
        try:
            fields[key] = kind(step[key])
        except (TypeError, ValueError):
            log.warning(f"A step's {key} of {step[key]!r} couldn't be read, so it's left out")
    if "max_output_tokens" not in fields and reply_tokens:
        fields["max_output_tokens"] = reply_tokens
    stop = step.get("stop")
    if stop:
        fields["stop_sequences"] = [stop] if isinstance(stop, str) else [str(s) for s in stop][:4]
    safety = str(step.get("safety") or "").upper()
    if safety in types.HarmBlockThreshold.__members__:
        fields["safety_settings"] = [types.SafetySetting(category=c, threshold=safety) for c in _HARM_CATEGORIES]
    extra = step.get("extra")
    if isinstance(extra, dict) and extra:
        fields["http_options"] = types.HttpOptions(extra_body=extra)
    return fields


def _is_thinking_refusal(exc: BaseException) -> bool:
    # Google says "thinking"; an OpenAI-compatible server refusing reasoning_effort says "reasoning".
    text = str(exc).lower()
    return getattr(exc, "code", None) == 400 and ("think" in text or "reasoning" in text)


def failure_reason(exc: BaseException) -> str:
    """A failed attempt in a few words, for the turn's log line: "503", "429 daily", "timeout"."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        if code == 429:
            return "429 daily" if is_daily_quota_error(exc) else "429"
        return str(code)
    if isinstance(exc, RequestTooLargeError):
        return "too large"
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    return type(exc).__name__


def _set_aside(limiters: ModelLimiters, model: str) -> float:
    """Set `model` aside for the next step of the Limits tab's back-off, and say for how long."""
    limiter = limiters.get(model)
    steps = overrides.backoff_seconds()
    seconds = steps[min(limiter.strikes, len(steps) - 1)]
    limiter.strikes += 1
    limiter.set_aside(seconds)
    return seconds


async def _prefetch(
    plan: Plan, history: list[types.Content], ctx: ToolContext, meter: _Meter, models: list[str]
) -> list[types.Content]:
    """
    `history` with the planned lookup run and its result added to the last message.

    The result is cut to keep the first request under the profile's cap, as _fit_results does for
    the model's own calls. The model isn't chosen yet, so the cut allows for the model whose
    estimate runs highest.
    """
    result = await dispatch(plan.lookup, dict(plan.args), ctx)
    meter.usage.lookups.append(f"{plan.lookup} (planned)")
    cap = meter.profile.max_request_tokens
    if cap:
        factor = max([meter.factor(m) for m in models] or [1.0])
        base, _ = meter.estimate(models[0] if models else "", history, True)
        budget = int(cap / factor - overrides.value("fit_margin") - base - note_overhead(plan.lookup, plan.args))
        if data_tokens(result) > budget:
            log.info(f"Cutting the planned {plan.lookup} result to about {max(budget, 0)} tokens to fit the request cap")
            result = shrink_result(result, max(budget, 0))
    last = history[-1]
    note = types.Part.from_text(text=lookup_note(plan.lookup, plan.args, result))
    return history[:-1] + [types.Content(role=last.role, parts=[*(last.parts or []), note])]


def _label(model: str, tools: list[types.Tool]) -> str:
    """The model as the log names an attempt: "+search" when it went with Google Search grounding."""
    return model + (" +search" if any(t.google_search is not None for t in tools) else "")


def _latest_text(history: list[types.Content]) -> str:
    """The text of the latest message: what small-context mode picks its lookups by."""
    if not history:
        return ""
    return " ".join(part.text for part in history[-1].parts or [] if part.text)


def _cut_at_cap(response: types.GenerateContentResponse) -> bool:
    """Whether the reply stopped at its output cap rather than where the model ended it."""
    candidates = getattr(response, "candidates", None) or []
    return bool(candidates) and getattr(candidates[0], "finish_reason", None) == types.FinishReason.MAX_TOKENS


def _without_tools(config: types.GenerateContentConfig) -> types.GenerateContentConfig:
    """Same config with tools stripped, so the model has to answer instead of calling one."""
    return config.model_copy(update={"tools": None})


def _without_thoughts(content: types.Content) -> types.Content:
    """
    The model's turn without its thinking text, for re-sending with the tool results.

    Thinking parts are the model's own scratch work. Re-sent, they'd be paid for again on every
    later round, against a 16K-a-minute token cap on Gemma. Function calls are always kept, with any
    thought signature they carry, because the API needs those back.
    """
    parts = [p for p in content.parts or [] if not (p.thought and p.function_call is None)]
    return types.Content(role=content.role or "model", parts=parts)


def _fit_results(
    meter: _Meter,
    model: str,
    contents: list[types.Content],
    calls: list[types.FunctionCall],
    results: list[dict],
    next_with_tools: bool,
) -> list[dict]:
    """
    Tool results cut down so the next request stays under the profile's request cap.

    The room left after everything else in the next request is shared evenly between the calls, and
    each result keeps as many of its rows as fit (see shrink_result). Without this, one "list all
    my cards" on Gemma made a request bigger than its whole per-minute token quota, which can never
    be sent.
    """
    cap = meter.profile.max_request_tokens
    if not cap or not results:
        return results
    # The next request is everything so far plus one user message of results; work in raw
    # (unscaled) tokens, because that's what the result sizes are measured in.
    raw_cap = cap / meter.factor(model) - overrides.value("fit_margin")
    base, _ = meter.estimate(model, contents + [types.Content(role="user", parts=[])], next_with_tools)
    share = (raw_cap - base) / len(results)
    fitted = []
    for call, result in zip(calls, results):
        budget = int(share - text_tokens(call.name))
        if data_tokens(result) > budget:
            log.info(f"Cutting the {call.name} result to about {max(budget, 0)} tokens to fit the request cap")
            result = shrink_result(result, max(budget, 0))
        fitted.append(result)
    return fitted


async def _send(
    *,
    client: genai.Client,
    model: str,
    config: types.GenerateContentConfig,
    contents: list[types.Content],
    meter: _Meter,
    with_tools: bool,
) -> types.GenerateContentResponse:
    """One API request: sized, paced, counted, and its reported usage recorded."""
    raw, estimate = meter.estimate(model, contents, with_tools)
    cap = meter.profile.max_request_tokens
    if cap and estimate > cap:
        raise RequestTooLargeError(f"about {estimate} input tokens is over this profile's {cap}-token request cap")

    # Every round is a separate API request, and so is every retry against a fallback model, so
    # the gate lives here, not around the turn as a whole. Each model has its own bucket, because
    # the free tier meters per model.
    entry = await meter.limiters.get(model).acquire(estimate) if meter.limiters is not None else None
    # Counted before the call, not after: a request that 429s or times out has still been made,
    # and a budget that only counts successes would keep spending after the key is done.
    meter.usage.requests += 1
    meter.usage.models.append(model)
    if meter.on_request is not None:
        await meter.on_request(model)
    response = await client.aio.models.generate_content(model=model, contents=contents, config=config)

    usage = getattr(response, "usage_metadata", None)
    reported_in = getattr(usage, "prompt_token_count", None) or None
    reported_out = (getattr(usage, "candidates_token_count", None) or 0) + (
        getattr(usage, "thoughts_token_count", None) or 0
    )
    if entry is not None:
        meter.limiters.get(model).settle(entry, reported_in)
    if meter.estimator is not None:
        meter.estimator.observe(model, raw, reported_in)
    meter.usage.input_tokens += reported_in or estimate
    meter.usage.output_tokens += reported_out
    if meter.on_usage is not None and (reported_in or reported_out):
        await meter.on_usage(model, reported_in or 0, reported_out)
    return response


async def _run_once(
    *,
    client: genai.Client,
    model: str,
    config: types.GenerateContentConfig,
    history: list[types.Content],
    ctx: ToolContext,
    meter: _Meter,
    lookups: list[str],
) -> tuple[str, Path | None]:
    """One model+toolset attempt, including the function-calling loop. The lookups it runs go in `lookups`."""
    ctx.pending_attachment = None  # reset in case a prior attempt half-populated it
    contents = list(history)
    rounds = max(meter.profile.tool_rounds, 1)
    cap = meter.profile.max_request_tokens
    asked_again = False
    for round_index in range(rounds):
        # Spend the last round answering rather than looking something else up. Without this,
        # a question that wants more lookups than we allow burns its final request on a tool
        # call whose result is then thrown away, and the user gets the generic failure line
        # instead of an answer built from everything already gathered.
        last_round = round_index == rounds - 1
        # Answer now, too, when the conversation has grown too big to send with the tool
        # declarations: dropping them is the last thing that makes the request smaller.
        if not last_round and cap and meter.estimate(model, contents, True)[1] > cap:
            log.info(f"Request would pass the {cap}-token cap with tools; asking {model} to answer now")
            last_round = True
        with_tools = not last_round and bool(config.tools)
        round_config = config if with_tools else _without_tools(config)

        response = await _send(
            client=client, model=model, config=round_config, contents=contents, meter=meter, with_tools=with_tools
        )
        calls = response.function_calls
        if not calls and not response.text:
            # Neither an answer nor a lookup. A small local model does this now and then (1.9.0
            # test: after a balance lookup); asked the same again, it answers. Once only, since a
            # reply blocked for safety would come back empty every time.
            meter.usage.empty += 1
            if not last_round and not asked_again and overrides.value("empty_reply_retry"):
                asked_again = True
                continue
        if not calls or last_round:
            if response.text and _cut_at_cap(response):
                log.info(f"{model}'s reply stopped at its output cap; raise the reply length or the step's cap")
            return response.text or FALLBACK_REPLY, ctx.pending_attachment

        contents.append(_without_thoughts(response.candidates[0].content))
        lookups.extend(call.name for call in calls)
        results = [await dispatch(call.name, dict(call.args or {}), ctx) for call in calls]
        next_with_tools = round_index + 1 < rounds - 1
        results = _fit_results(meter, model, contents, calls, results, next_with_tools)
        # Function results go back as role="user", NOT "tool". Gemini 3.x rejects "tool" outright
        # ("Role 'tool' is not supported"), which silently burned the primary model on every
        # tool-using request and left anyone without a fallback model with no tool calls at all.
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_function_response(name=call.name, response=result)
                    for call, result in zip(calls, results)
                ],
            )
        )

    return FALLBACK_REPLY, ctx.pending_attachment


async def run_chat(
    *,
    api_key: str,
    models: list[str],
    system_prompt: str,
    history: list[types.Content],
    discord_id: int,
    allow_stats: bool = False,
    allow_artwork: bool = False,
    allow_events: bool = False,
    allow_web_search: bool = False,
    limiters: ModelLimiters | None = None,
    on_request: Callable[[str], Awaitable[None]] | None = None,
    exhausted_models: set[str] | None = None,
    on_daily_exhausted: Callable[[str], Awaitable[None]] | None = None,
    on_daily_recovered: Callable[[str], Awaitable[None]] | None = None,
    profile: Profile | None = None,
    estimator: TokenEstimator | None = None,
    on_usage: Callable[[str, int, int], Awaitable[None]] | None = None,
    usage: TurnUsage | None = None,
    decider: Decider | None = None,
    client: Any = None,
    bot_commands: list[dict] | None = None,
    facts: list[dict] | None = None,
    step_settings: dict[str, dict] | None = None,
    reply_tokens: int | None = None,
    media: tuple[str, ...] = (),
    on_media: Callable[[str, dict], Awaitable[dict]] | None = None,
    can_manage: bool = False,
) -> tuple[str, Path | None]:
    """
    Runs one full turn of conversation against Gemini and returns (reply text, optional image
    path to attach).

    `client` replaces the Gemini client: the local model's (local.LocalClient, 1.8.0) takes the
    same calls and returns the same types, so it runs through everything below unchanged.

    Robustness:
    - `models` is tried in order; if one hits its quota, errors, or can't be reached, the next is
      used, so the bot keeps working after the primary model's daily allowance runs out. The one
      exception is a refused API key (see is_key_error): every model would refuse it the same way,
      so the chain stops there instead of spending a request per model. That order is first
      re-sorted by how congested each model's rate-limit bucket is, so a busy primary yields to an
      idle fallback rather than making the whole turn wait — see ModelLimiters.order.
    - A model that reports its *daily* quota spent is remembered and sorted last for the rest of
      the day, so the chain stops opening every turn with a request that can only be rejected.
      Per-minute 429s are deliberately not treated this way; see is_daily_quota_error. When a
      model with that flag answers after all, the flag is cleared (`on_daily_recovered`).
    - If every attempt fails, ChainFailedError carries all of the errors, not just the last one.
    - Web search is only attached to a model that actually supports it (see model_supports_search),
      so we never waste a call grounding a model whose search quota is zero. If a supported model's
      grounded call still fails, the same model is retried without search before moving on.
    - A per-minute 429 keeps that model out of the rotation for as long as the 429 asks (within
      Advanced's minute_off_min and minute_off_max), so the next turn goes to another model instead of collecting another 429.
    - A 5xx or a timeout sets that model aside: later turns try the other models first, without
      waiting for it (see RateLimiter.set_aside). A minute the first time, longer each time it
      fails again, back to a minute once it answers (the Limits tab's back-off).
    - Gemma 4 is asked for minimal thinking (Advanced: thinking_levels). If a model refuses the level,
      the same model is asked again without it, and never sent it again.
    - Automatic function calling (google-genai calling Python functions itself) is switched off:
      the tools are declarations, run here, and the SDK only logged that it was on.

    `usage` also collects what the turn's log line needs (TurnUsage.summary): the model that
    answered, each failed attempt, the lookups run and the lookup plan.

    Lookup planning (`decider`, 1.7.0): Gemini Decision 1 reads the conversation first. When it is
    sure nothing needs looking up, the requests go without tool declarations; when it is sure of one
    lookup and all its arguments, that lookup runs before the first request and its result goes in
    with the message. Otherwise, or if Decision fails, function calling as usual (see decide.py).

    Token caps (`profile`): each request's input tokens are estimated before it is sent, paced
    through the model's token window, and refused if over the profile's request cap. Tool results
    are cut down to keep the next request under the cap, and a conversation too big to send with
    tool declarations is answered without them. The token counts the API reports correct the
    estimate (`estimator`), settle the window, and go to `on_usage`; `usage` collects the turn's
    totals for the caller.

    Tool exposure: the collection tools are always available (speaker's own data only), and so is
    the bot's command list when `bot_commands` is given (1.9.0); events, stats/search and artwork
    are gated by the owner's settings. `facts` (2.0.0), the owner's facts marked "When asked", adds
    look_up_facts. A profile in small-context mode sends short declarations, only those the latest
    message seems to want (tools.choose_tools).

    `step_settings` (2.0.0) holds each model's step settings, by the name in `models`: temperature,
    thinking and the rest (see generation). `reply_tokens` caps a reply whose step sets no cap.

    `media` (2.0.0): the kinds of file the speaker may ask for, each offered as a tool whose call goes
    to `on_media` (the cog queues the job; the file follows the reply). Lookup planning can leave the
    lookups out, but never these.
    """
    profile = profile or _DEFAULT_PROFILE
    usage = usage if usage is not None else TurnUsage()
    step_settings = step_settings or {}
    if client is None:
        client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(profile.request_timeout * 1000))
        )
    exhausted_models = exhausted_models or set()
    facts = [f for f in facts or [] if f.get("title")]
    decls, allowed = build_tools(
        allow_stats=allow_stats,
        allow_artwork=allow_artwork,
        allow_events=allow_events,
        rows_default=profile.rows_default,
        rows_max=profile.rows_max,
        commands=bool(bot_commands),
        fact_titles=tuple(f["title"] for f in facts),
        small=profile.small_context,
        question=_latest_text(history),
        media=tuple(media) if on_media is not None else (),
        can_manage=can_manage,
    )
    ctx = ToolContext(
        facts=facts,
        discord_id=discord_id,
        allowed=allowed,
        rows_default=profile.rows_default,
        rows_max=profile.rows_max,
        commands=list(bot_commands or []),
        media=on_media,
    )
    meter = _Meter(
        profile=profile,
        system_prompt=system_prompt,
        decls=decls,
        limiters=limiters,
        estimator=estimator,
        usage=usage,
        on_request=on_request,
        on_usage=on_usage,
    )

    plan = Plan()
    if decider is not None and decls:
        plan = await decider.plan(api_key=api_key, history=history, allowed=allowed, rows_max=profile.rows_max)
        usage.plan = plan.reason
    if plan.lookup is not None:
        history = await _prefetch(plan, history, ctx, meter, models)

    base_tools: list[types.Tool] = []
    if decls and plan.tools:
        base_tools.append(types.Tool(function_declarations=decls))
    elif media_decls := [d for d in decls if d.name in MEDIA_TOOLS or d.name in outside_names()]:
        # Planning found no lookup to make, but a file may still be asked for, or an outside lookup used.
        base_tools.append(types.Tool(function_declarations=media_decls))

    # Build the ordered list of (model, toolset) attempts. For a search-capable model with web
    # search enabled, try it WITH search first, then plain; every model always has a plain attempt.
    attempts: deque[tuple[str, list[types.Tool]]] = deque()
    first_request = request_tokens(system_prompt, decls if base_tools else [], history)
    for model in limiters.order(models, exhausted_models, first_request) if limiters else models:
        if allow_web_search and model_supports_search(model):
            attempts.append((model, base_tools + [types.Tool(google_search=types.GoogleSearch())]))
        attempts.append((model, base_tools))

    failures: list[tuple[str, BaseException]] = []
    planned = list(usage.lookups)

    def failed(model: str, tools: list[types.Tool], exc: BaseException):
        failures.append((model, exc))
        usage.failed.append((_label(model, tools), failure_reason(exc)))

    while attempts:
        model, tools = attempts.popleft()
        step = step_settings.get(model) or {}
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools or None,
            thinking_config=thinking_config(model, step.get("thinking")),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            **generation(step, reply_tokens),
        )
        lookups: list[str] = []
        try:
            result = await _run_once(
                client=client,
                model=model,
                config=config,
                history=history,
                ctx=ctx,
                meter=meter,
                lookups=lookups,
            )
        except genai_errors.APIError as e:
            if config.thinking_config is not None and _is_thinking_refusal(e):
                _THINKING_REFUSED.add(model)
                log.warning(f"{model} refused the thinking level; asking it again without one: {e}")
                attempts.appendleft((model, tools))
                continue
            failed(model, tools, e)
            if is_key_error(e):
                log.warning(f"The API key was refused (model={model}); not trying other models: {e}")
                raise ChainFailedError(failures) from e
            # A model that says its *daily* quota is gone will say so again on every turn until
            # Pacific midnight. Remember it, so the chain stops leading with a model that can only
            # reject it — the per-minute limiter can't help here, since the problem isn't pacing.
            if is_daily_quota_error(e):
                if on_daily_exhausted is not None:
                    await on_daily_exhausted(model)
            elif getattr(e, "code", None) == 429 and limiters is not None:
                low, high = overrides.value("minute_off_min"), overrides.value("minute_off_max")
                limiters.get(model).penalize(min(max(retry_delay(e), low), high))
            elif (getattr(e, "code", None) or 0) >= 500 and limiters is not None:
                aside = _set_aside(limiters, model)
                log.warning(f"Attempt failed (model={model}), set aside for {aside:.0f} s, trying next: {e}")
                continue
            log.warning(f"Attempt failed (model={model}), trying next: {e}")
            continue
        except RequestTooLargeError as e:
            # Another model's token estimate may differ enough to fit; usually none will, and the
            # failure says why.
            failed(model, tools, e)
            log.warning(f"Request too large for {model}, trying next: {e}")
            continue
        except NETWORK_ERRORS as e:
            failed(model, tools, e)
            aside = f", set aside for {_set_aside(limiters, model):.0f} s" if limiters is not None else ""
            log.warning(f"Attempt could not complete (model={model}){aside}, trying next: {e!r}")
            continue

        # The daily-exhausted flag is a belief formed from one response. A model that answers has
        # just proved it wrong (a quota raised mid-day, a mislabelled 429), so stop sorting it last.
        if model in exhausted_models and on_daily_recovered is not None:
            exhausted_models.discard(model)
            await on_daily_recovered(model)
        if limiters is not None:
            limiters.get(model).recovered()
        usage.answered_by = _label(model, tools)
        usage.lookups = planned + lookups
        return result

    raise ChainFailedError(failures)
