"""
Presets: ready-made steps for a route, and the 1.x settings mapped onto providers and steps (2.0.0).

A route (one per capability: chat, image, song, speech) is an ordered list of steps, each a provider
and a model with its own limits. A preset is only a way to fill that list: Gemini, Gemma, Local only
or Cloud first. Editing the steps makes the route Custom, and Reset to preset fills it again.

Plain data, no models imported: migration 0019 maps a 1.x settings row with from_1x(), and the tests
build their 1.x-style setups with it too, so both land on exactly the same steps.

Limits on a Google step are Google's own published free-tier numbers. aichat keeps a headroom below
them (Limits: 90% of the per-minute ones) and stops at a share of the daily one (95%). Limits on any
other provider are used as given: there is no published number to stay under, only the owner's.
"""

import math
from dataclasses import dataclass, field

from .addresses import is_own_server

# Capabilities: one route each.
CHAT = "chat"
IMAGE = "image"
SONG = "song"
SPEECH = "speech"
CAPABILITIES = (CHAT, IMAGE, SONG, SPEECH)

# Presets.
GEMINI = "gemini"
GEMMA = "gemma"
LOCAL_ONLY = "local_only"
CLOUD_FIRST = "cloud_first"
CUSTOM = "custom"

# Patterns: how a turn picks among the steps.
PRIORITY = "priority"
CRISSCROSS = "crisscross"
ROUND_ROBIN = "round_robin"

# Provider kinds.
GOOGLE = "google"
OPENAI = "openai"
COMFYUI = "comfyui"
CUSTOM_HTTP = "custom_http"

# What each kind can do. Chat needs tool calls, which only these two speak.
KIND_CAPABILITIES = {
    GOOGLE: (CHAT, IMAGE, SONG, SPEECH),
    OPENAI: (CHAT, IMAGE, SPEECH),
    COMFYUI: (IMAGE, SONG, SPEECH),
    CUSTOM_HTTP: (IMAGE, SONG, SPEECH),
}

# Keep-alive choices for a model on this machine or network.
KEEP_SERVER = "server"
KEEP_MINUTES = "minutes"
KEEP_ALWAYS = "always"

# The providers a 1.x row becomes. Daily usage counts a non-Google step as "<provider>:<model>", so
# the local provider keeps the name 1.x counted it under ("local:gemma4:e4b").
GOOGLE_PROVIDER = "google"
LOCAL_PROVIDER = "local"

# Limits (whole bot): headroom below Google's per-minute limits, and the daily stop.
HEADROOM_PERCENT = 90
DAILY_STOP_PERCENT = 95

# Google's free tier per model: requests a minute, input tokens a minute, requests a day.
GOOGLE_FREE_TIER: dict[str, tuple[int, int, int]] = {
    "gemini-3.5-flash-lite": (15, 250_000, 500),
    "gemini-3.1-flash-lite": (15, 250_000, 500),
    "gemma-4-26b-a4b-it": (30, 16_000, 14_400),
    "gemma-4-31b-it": (30, 16_000, 14_400),
}
GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
GEMMA_MODELS = ("gemma-4-26b-a4b-it", "gemma-4-31b-it")

# Gemma 4 on the free tier: each request kept to 12K tokens (the per-minute window is 16K, and every
# tool round re-sends the conversation), and 45 seconds, since the service sometimes hangs.
GEMMA_STEP_SETTINGS = {"request_token_cap": 12_000, "request_timeout": 45}

# Guards on each media route: per person a day, whole bot a day, cooldown per person (seconds),
# longest wait in line (seconds).
MEDIA_GUARDS = {
    IMAGE: dict(per_person_daily=5, bot_daily=100, cooldown_seconds=60, max_wait_seconds=120),
    SONG: dict(per_person_daily=2, bot_daily=20, cooldown_seconds=300, max_wait_seconds=300),
    SPEECH: dict(per_person_daily=20, bot_daily=300, cooldown_seconds=30, max_wait_seconds=60),
}


@dataclass
class StepSpec:
    provider: str
    model: str
    requests_per_minute: int = 0
    tokens_per_minute: int = 0
    requests_per_day: int = 0
    settings: dict = field(default_factory=dict)


@dataclass
class ProviderSpec:
    name: str
    kind: str
    base_url: str = ""
    api_key: str = ""
    timeout_seconds: int = 60
    max_concurrent: int = 1
    context_tokens: int = 4096
    warm_up: bool = True
    keep_alive: str = KEEP_MINUTES
    keep_alive_minutes: int = 30


@dataclass
class Setup:
    """What a 1.x row becomes: its providers, and the chat route's preset, pattern and steps."""

    providers: list[ProviderSpec]
    preset: str
    pattern: str
    steps: list[StepSpec]
    facts: list[dict]


def paced(limit: int, percent: int) -> int:
    """A Google limit with the headroom taken off: what aichat actually keeps to. 0 stays 0 (none)."""
    return max(1, limit * percent // 100) if limit else 0


def unpaced(kept: int, percent: int) -> int:
    """The smallest limit that paced() turns back into `kept`, for 1.x numbers that were already kept."""
    return math.ceil(kept * 100 / percent) if kept else 0


def google_step(model: str, provider: str = GOOGLE_PROVIDER) -> StepSpec:
    rpm, tpm, rpd = GOOGLE_FREE_TIER.get(model, (0, 0, 0))
    settings = dict(GEMMA_STEP_SETTINGS) if model in GEMMA_MODELS else {}
    return StepSpec(provider, model, rpm, tpm, rpd, settings)


def preset_steps(
    preset: str, *, google: str | None = GOOGLE_PROVIDER, local: str | None = None, local_model: str = ""
) -> list[StepSpec]:
    """The steps a preset fills a chat route with, from the providers there are. Custom has none."""
    gemini = [google_step(m, google) for m in GEMINI_MODELS] if google else []
    gemma = [google_step(m, google) for m in GEMMA_MODELS] if google else []
    own = [StepSpec(local, local_model)] if local and local_model else []
    return {GEMINI: gemini, GEMMA: gemma, LOCAL_ONLY: own, CLOUD_FIRST: gemini + own}.get(preset, [])


def from_1x(values: dict, headroom: int = HEADROOM_PERCENT) -> Setup:
    """
    A 1.x settings row (its field values, by name) as 2.0 providers and chat steps.

    - The API key becomes a Google provider; the local_* fields an OpenAI-compatible one.
    - The profile gives the Google steps: Gemini's or Gemma's two models at their published limits,
      or Custom's own chain at its own pace (turned back into a limit, so the pace stays the same).
    - The local mode places the local step: Fallback → Cloud first (Google, then local); First →
      local, then Google, in Priority, as it ran; Off → no local step. With no key, a local model
      answers everything whatever its mode, so → Local only.
    - The facts become one Always fact.
    """
    providers: list[ProviderSpec] = []
    key = (values.get("api_key") or "").strip()
    if key:
        providers.append(ProviderSpec(GOOGLE_PROVIDER, GOOGLE, api_key=key))

    base_url = (values.get("local_base_url") or "").strip()
    local_model = (values.get("local_model") or "").strip()
    local_on = (values.get("local_mode") or "off") != "off" and bool(base_url) and bool(local_model)
    if local_on:
        own = is_own_server(base_url)
        providers.append(
            ProviderSpec(
                LOCAL_PROVIDER,
                OPENAI,
                base_url=base_url,
                api_key=(values.get("local_api_key") or "").strip(),
                timeout_seconds=values.get("local_timeout_seconds") or 120,
                max_concurrent=values.get("local_max_concurrent") or 1,
                context_tokens=values.get("local_context_tokens") or 8192,
                warm_up=own,
                keep_alive=KEEP_MINUTES if own else KEEP_SERVER,
            )
        )

    profile = values.get("profile") or GEMINI
    google_steps: list[StepSpec] = []
    if key:
        if profile in (GEMINI, GEMMA):
            google_steps = preset_steps(profile)
        else:
            rpm = unpaced(max(values.get("requests_per_minute") or 0, 1), headroom)
            chain: list[str] = []
            fallbacks = (values.get("fallback_models") or "").replace(",", ";").split(";")
            for model in [values.get("model") or ""] + fallbacks:
                model = model.strip()
                if model and model not in chain:
                    chain.append(model)
            google_steps = [StepSpec(GOOGLE_PROVIDER, m, requests_per_minute=rpm) for m in chain]

    local_steps: list[StepSpec] = []
    if local_on:
        local_steps = [
            StepSpec(
                LOCAL_PROVIDER,
                local_model,
                requests_per_minute=values.get("local_requests_per_minute") or 0,
                requests_per_day=values.get("local_daily_limit") or 0,
            )
        ]

    mode = values.get("local_mode") or "off"
    if not key:
        preset, steps = (LOCAL_ONLY, local_steps) if local_steps else (CUSTOM, [])
    elif not local_steps:
        preset, steps = (profile if profile in (GEMINI, GEMMA) else CUSTOM), google_steps
    elif mode == "first":
        preset, steps = CUSTOM, local_steps + google_steps
    else:
        preset, steps = (CLOUD_FIRST if profile == GEMINI else CUSTOM), google_steps + local_steps

    facts_text = (values.get("facts") or "").strip()
    facts = [dict(title="Facts", text=facts_text, mode="always", position=0)] if facts_text else []
    return Setup(providers=providers, preset=preset, pattern=PRIORITY, steps=steps, facts=facts)


def write_setup(setup: Setup, *, Provider, Route, Step, Fact):
    """
    Write a Setup: the four routes (made if missing, media ones off with their guards), its providers,
    and the chat route's steps and the facts unless there are some already. The model classes are
    passed in, so migration 0019 can give its own historical ones.
    """
    routes = {}
    for capability in CAPABILITIES:
        guards = MEDIA_GUARDS.get(capability, {})
        routes[capability], _ = Route.objects.get_or_create(capability=capability, defaults=guards)

    providers = {}
    for spec in setup.providers:
        providers[spec.name], _ = Provider.objects.get_or_create(
            name=spec.name,
            defaults=dict(
                kind=spec.kind,
                base_url=spec.base_url,
                api_key=spec.api_key,
                timeout_seconds=spec.timeout_seconds,
                max_concurrent=spec.max_concurrent,
                context_tokens=spec.context_tokens,
                warm_up=spec.warm_up,
                keep_alive=spec.keep_alive,
                keep_alive_minutes=spec.keep_alive_minutes,
            ),
        )

    chat = routes[CHAT]
    if not chat.steps.exists():
        chat.preset = setup.preset
        chat.pattern = setup.pattern
        chat.save(update_fields=("preset", "pattern"))
        Step.objects.bulk_create(
            Step(
                route=chat,
                position=position,
                provider=providers[spec.provider],
                model=spec.model,
                requests_per_minute=spec.requests_per_minute,
                tokens_per_minute=spec.tokens_per_minute,
                requests_per_day=spec.requests_per_day,
                settings=spec.settings,
            )
            for position, spec in enumerate(setup.steps)
        )

    if not Fact.objects.exists():
        Fact.objects.bulk_create(Fact(**fact) for fact in setup.facts)


# The 1.x fields from_1x reads.
LEGACY_FIELDS = (
    "api_key",
    "profile",
    "model",
    "fallback_models",
    "requests_per_minute",
    "facts",
    "local_mode",
    "local_base_url",
    "local_model",
    "local_api_key",
    "local_context_tokens",
    "local_max_concurrent",
    "local_requests_per_minute",
    "local_daily_limit",
    "local_timeout_seconds",
)
