"""
The chat route as a turn runs it (2.0.0): its enabled steps, grouped into lanes, in the route's pattern.

A lane is a run of steps on one provider, next to each other in the route. One turn goes to one lane
at a time:
- A Google lane runs in that provider's queue, one turn at a time, and run_chat shares the turn among
  the lane's models, the one with room soonest first (ModelLimiters.order), as 1.x's profiles did.
- An OpenAI-compatible lane runs in that provider's own line (local.LocalLine), so a slow reply on a
  home graphics card never holds up a Google turn.
When a lane can't answer (an error, a limit reached, a line too long), the turn goes to the next.

Patterns, across lanes:
- Priority: in the steps' order, except that a lane that is full right now (a Google queue past the
  waiting-list door, a local line with no free slot) goes behind the ones that aren't.
- Crisscross: whichever lane has room soonest.
- Round-robin: each turn starts one step further along.

Each lane gets a Profile made from its steps (lane_profile): the caps that 1.x's profiles set, worked
out from the steps' limits and the provider's context, so a 1.x setup carried over by from_1x runs as
it did.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..addresses import is_own_server
from ..presets import (
    CHAT,
    CRISSCROSS,
    GOOGLE,
    KEEP_ALWAYS,
    KEEP_MINUTES,
    OPENAI,
    ROUND_ROBIN,
    paced,
    preset_steps,
)
from .local import REPLY_SHARE, ROOMY_CONTEXT
from .profiles import Profile

if TYPE_CHECKING:
    from ..models import AIChatSettings, Step

log = logging.getLogger("ballsdex.packages.aichat")

# A request cap under this is a small model: Gemma's three rounds and short lookups. It is what a
# local context of ROOMY_CONTEXT leaves after the reply's share, so 1.x's local rule still holds.
ROOMY_REQUEST = ROOMY_CONTEXT - ROOMY_CONTEXT // REPLY_SHARE

# Small-context mode, when the settings leave it to the model: on for a context under this, so for a
# request cap under what it leaves after the reply's share.
SMALL_CONTEXT = 8_192
SMALL_REQUEST = SMALL_CONTEXT - SMALL_CONTEXT // REPLY_SHARE

# History sent with a turn, when the settings leave it to the model: a quarter of the largest request
# (an eighth where Google meters tokens a minute: every tool round re-sends it), at most this much.
HISTORY_CEILING = 8_000
HISTORY_FLOOR = 500

# A step with no pace of its own is still given a limiter; this one never makes anyone wait.
UNPACED_RPM = 10_000

# Whole-turn timeouts for a Google lane: a small model waits for its token window, so it gets longer.
GOOGLE_JOB_TIMEOUT = (180.0, 300.0)


def resolve_secret(value: str) -> str:
    """A key as stored: the value itself, or env:NAME (an environment variable), or file:/path."""
    value = (value or "").strip()
    try:
        if value.startswith("env:"):
            return os.environ.get(value[4:].strip(), "").strip()
        if value.startswith("file:"):
            return Path(value[5:].strip()).read_text(encoding="utf-8").strip()
    except OSError as e:
        log.warning(f"Couldn't read the key from {value[:5]}…: {e}")
        return ""
    return value


@dataclass(frozen=True)
class ProviderInfo:
    """A provider as one turn sees it: a plain copy, with its key resolved."""

    pk: int
    name: str
    kind: str
    base_url: str = ""
    api_key: str = ""
    headers: dict = field(default_factory=dict, compare=False)
    timeout: float = 60.0
    max_concurrent: int = 1
    context_tokens: int = 4096
    warm_up: bool = True
    keep_alive: str = "minutes"
    keep_alive_minutes: int = 30
    # Custom HTTP only (media.py).
    http_method: str = "POST"
    body_template: str = ""
    result_path: str = ""
    result_kind: str = "base64"

    @property
    def google(self) -> bool:
        return self.kind == GOOGLE

    @property
    def keep_alive_value(self) -> str | int | None:
        """
        What a request asks the server to keep the model loaded for (Ollama's keep_alive): only on
        this machine or network, where the owner runs the server; a hosted gateway gets nothing.
        """
        if not self.own_server:
            return None
        if self.keep_alive == KEEP_MINUTES:
            return f"{max(self.keep_alive_minutes, 1)}m"
        if self.keep_alive == KEEP_ALWAYS:
            return -1
        return None

    @property
    def own_server(self) -> bool:
        return not self.google and is_own_server(self.base_url)

    @classmethod
    def of(cls, provider) -> "ProviderInfo":
        return cls(
            pk=provider.pk,
            name=provider.name,
            kind=provider.kind,
            base_url=provider.base_url,
            api_key=resolve_secret(provider.api_key),
            headers={k: resolve_secret(str(v)) for k, v in (provider.headers or {}).items()},
            timeout=float(provider.timeout_seconds),
            max_concurrent=max(provider.max_concurrent, 1),
            context_tokens=provider.context_tokens,
            warm_up=provider.warm_up,
            keep_alive=provider.keep_alive,
            keep_alive_minutes=provider.keep_alive_minutes,
            http_method=provider.http_method,
            body_template=provider.body_template,
            result_path=provider.result_path,
            result_kind=provider.result_kind,
        )


@dataclass
class Lane:
    provider: ProviderInfo
    profile: Profile
    # Each model's step settings, by Daily usage key.
    step_settings: dict[str, dict] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def models(self) -> list[str]:
        return list(self.profile.models)

    @property
    def paced(self) -> bool:
        """An OpenAI-compatible lane is only paced when one of its steps sets a limit."""
        return self.provider.google or any(rpm < UNPACED_RPM or tpm for rpm, tpm in self.profile.rates.values())


@dataclass
class ChatRoute:
    pattern: str
    lanes: list[Lane]
    # The then-preset's lanes: tried after every lane above has failed.
    then: list[Lane] = field(default_factory=list)
    fail_message: str = ""

    @property
    def has_google(self) -> bool:
        return any(lane.provider.google for lane in self.lanes)


def _history_tokens(provider: ProviderInfo, max_request: int | None, metered: bool) -> int | None:
    if max_request is None:
        return None
    if provider.google:
        return min(max_request // (8 if metered else 4), HISTORY_CEILING)
    return max(max_request // 4, HISTORY_FLOOR)


def lane_profile(provider: ProviderInfo, steps: list["Step"], config: "AIChatSettings") -> Profile:
    """
    The caps a lane's turns run under, from its steps, its provider and the settings.

    - Google: each step's limits are Google's own; the lane keeps to the headroom below the per-minute
      ones and stops at the daily-stop share of the daily one. A step may cap its requests
      (request_token_cap, as Gemma's do) and set its own request timeout.
    - OpenAI-compatible: the provider's context, less the reply's share, caps each request (1.8's
      rule), and the steps' limits are kept as given.
    - A small lane (its largest request under ROOMY_REQUEST) gets three rounds and short lookups,
      unless the settings say otherwise.
    """
    keys = [step.usage_key for step in steps]
    rates: dict[str, tuple[int, int | None]] = {}
    stops: dict[str, int | None] = {}
    if provider.google:
        for key, step in zip(keys, steps):
            rates[key] = (
                paced(step.requests_per_minute, config.headroom_percent) or UNPACED_RPM,
                paced(step.tokens_per_minute, config.headroom_percent) or None,
            )
            stops[key] = paced(step.requests_per_day, config.daily_stop_percent) or None
        caps = [int(s.settings["request_token_cap"]) for s in steps if (s.settings or {}).get("request_token_cap")]
        cap = min(caps) if caps else None
        timeouts = [float((s.settings or {}).get("request_timeout") or provider.timeout) for s in steps]
        request_timeout = max(timeouts) if timeouts else provider.timeout
    else:
        for key, step in zip(keys, steps):
            rates[key] = (step.requests_per_minute or UNPACED_RPM, step.tokens_per_minute or None)
            stops[key] = step.requests_per_day or None
        context = provider.context_tokens
        cap = context - context // REPLY_SHARE
        request_timeout = provider.timeout

    tpms = [tpm for _, tpm in rates.values() if tpm]
    tpm = min(tpms) if tpms else None
    rpm = min(r for r, _ in rates.values()) if rates else UNPACED_RPM
    limits = [c for c in (cap, tpm) if c]
    max_request = min(limits) if limits else None
    small = max_request is not None and max_request < ROOMY_REQUEST
    if config.small_context == "auto":
        small_context = max_request is not None and max_request < SMALL_REQUEST
    else:
        small_context = config.small_context == "on"

    rounds = config.tool_rounds or (3 if small else 5)
    rows_max = config.rows_max or (30 if small else 100)
    rows_default = min(config.rows_default or (10 if small else 25), rows_max)
    if provider.google:
        job_timeout = GOOGLE_JOB_TIMEOUT[small]
    else:
        # Every round may take the whole request timeout; the turn gets that, and a little more.
        job_timeout = request_timeout * rounds + 30.0
    return Profile(
        key=provider.name,
        models=tuple(keys),
        requests_per_minute=rpm,
        tokens_per_minute=tpm,
        request_token_cap=cap,
        daily_stop=None,
        history_tokens=config.history_tokens or _history_tokens(provider, max_request, bool(tpm)),
        tool_rounds=max(rounds, 1),
        rows_default=max(rows_default, 1),
        rows_max=max(rows_max, 1),
        request_timeout=request_timeout,
        job_timeout=job_timeout,
        rates=rates,
        daily_stops=stops,
        small_context=small_context,
    )


def group_lanes(steps: list["Step"], config: "AIChatSettings") -> list[Lane]:
    """Steps next to each other on one provider become one lane."""
    runs: list[list["Step"]] = []
    for step in steps:
        if runs and runs[-1][0].provider_id == step.provider_id:
            runs[-1].append(step)
        else:
            runs.append([step])
    lanes = []
    for run in runs:
        provider = ProviderInfo.of(run[0].provider)
        lanes.append(
            Lane(
                provider=provider,
                profile=lane_profile(provider, run, config),
                step_settings={s.usage_key: dict(s.settings or {}) for s in run},
            )
        )
    return lanes


def rotate(steps: list, turn_number: int) -> list:
    """Round-robin: the steps starting one further along each turn."""
    if not steps:
        return steps
    start = turn_number % len(steps)
    return steps[start:] + steps[:start]


def _then_steps(preset: str, google) -> list["Step"]:
    """A then-preset's steps (Gemini or Gemma) on the given Google provider."""
    from ..models import Step

    return [
        Step(
            provider=google,
            model=spec.model,
            requests_per_minute=spec.requests_per_minute,
            tokens_per_minute=spec.tokens_per_minute,
            requests_per_day=spec.requests_per_day,
            settings=spec.settings,
        )
        for spec in preset_steps(preset, google=google.name)
    ]


async def load_chat_route(config: "AIChatSettings", turn_number: int = 0) -> ChatRoute | None:
    """The chat route with its enabled steps, or None when it has none that can chat."""
    from ..models import Provider, Route

    route = await Route.objects.filter(capability=CHAT).afirst()
    if route is None:
        return None
    steps = [
        step
        async for step in route.steps.filter(enabled=True, provider__kind__in=(GOOGLE, OPENAI))
        .select_related("provider")
        .order_by("position", "pk")
    ]
    if not steps:
        return None
    if route.pattern == ROUND_ROBIN:
        steps = rotate(steps, turn_number)
    then: list[Lane] = []
    if route.then_preset:
        google = await Provider.objects.filter(kind=GOOGLE).order_by("pk").afirst()
        if google is not None:
            # A model already in the route has had its chance this turn.
            used = {(s.provider_id, s.model) for s in steps}
            extra = [s for s in _then_steps(route.then_preset, google) if (google.pk, s.model) not in used]
            then = group_lanes(extra, config)
    return ChatRoute(
        pattern=route.pattern,
        lanes=group_lanes(steps, config),
        then=then,
        fail_message=route.fail_message.strip(),
    )


def order_lanes(route: ChatRoute, wait_of, full_of) -> list[Lane]:
    """
    The lanes in the order this turn tries them. `full_of(lane)`: a turn sent there now would have to
    wait past the waiting-list door, or for a local slot. `wait_of(lane)`: about how many seconds it
    would wait before it starts.

    Priority (and Round-robin, already rotated): full lanes go behind the ones with room, in order.
    Crisscross: the ones with room first, soonest first.
    """
    lanes = list(route.lanes)
    if route.pattern == CRISSCROSS:
        return sorted(lanes, key=lambda lane: (full_of(lane), wait_of(lane)))
    return sorted(lanes, key=full_of)
