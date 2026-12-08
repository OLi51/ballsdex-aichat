"""
Model profiles: which models a turn may use, and every cap that keeps it inside their free tier.

Google meters the free tier per project and per model, so each model on a key is its own bucket of
requests per minute, input tokens per minute and requests per day. A profile names a family of
models that share the work (each turn goes to whichever has room: see ModelLimiters.order) and sets
aichat's own caps a little below Google's, so a limit is planned for instead of hit.

The two built-in profiles differ in what runs out first:
- Gemini (Flash-Lite): few requests a day (500 per model), plenty of tokens (250K a minute). The
  daily stop is the cap that matters; the token window only bites on the very largest turns.
- Gemma 4: many requests a day (14,400 per model) but only 16K input tokens a minute per model,
  and every tool round re-sends the whole conversation. Here the token caps do all the work: a
  per-request cap, a token budget for history, fewer rows per lookup, fewer tool rounds, and a longer
  turn so it can wait for the token window instead of failing. Each request still gets only 45
  seconds: the Gemma service sometimes hangs, and a hung request should cost one model, not the
  turn.

2.0.0: a turn's profile is made from the steps that run it (routing.lane_profile). These two are
what 1.x's built-in profiles were, kept for reference and for the tests that check a lane against them.
"""

from dataclasses import dataclass, field

GEMINI = "gemini"
GEMMA = "gemma"
CUSTOM = "custom"


@dataclass(frozen=True)
class Profile:
    key: str
    models: tuple[str, ...]
    # Paced requests per minute, per model.
    requests_per_minute: int
    # Paced input tokens per minute, per model. None: not metered.
    tokens_per_minute: int | None = None
    # Largest single request, in estimated input tokens. None: no cap of its own.
    request_token_cap: int | None = None
    # Requests per model per Pacific day before aichat stops sending to it. None: no stop.
    daily_stop: int | None = None
    # Token budget for the stored history sent with a turn. None: max_history alone decides.
    history_tokens: int | None = None
    # API requests one turn may make, the last of which must answer without tools.
    tool_rounds: int = 5
    # Rows a lookup returns when the model doesn't say, and the most it may ask for.
    rows_default: int = 25
    rows_max: int = 100
    # Seconds one API request may take, and one whole turn (waiting for the limiters included).
    request_timeout: float = 60.0
    job_timeout: float = 180.0
    # 2.0.0: each model's own pace (requests, tokens a minute) and daily stop, where its step sets them.
    # A model not named here gets requests_per_minute, tokens_per_minute and daily_stop above.
    rates: dict[str, tuple[int, int | None]] = field(default_factory=dict, compare=False)
    daily_stops: dict[str, int | None] = field(default_factory=dict, compare=False)
    # 2.0.0, small-context mode: short tool declarations, only those the message seems to want.
    small_context: bool = field(default=False, compare=False)

    def stop_for(self, model: str) -> int | None:
        return self.daily_stops.get(model, self.daily_stop)

    @property
    def max_request_tokens(self) -> int | None:
        """
        The largest request that can ever be sent: the profile's own cap, or the token window.

        A request bigger than a model's per-minute token pace can never get through the window, so
        the window is a cap too, even where the profile sets none of its own.
        """
        caps = [c for c in (self.request_token_cap, self.tokens_per_minute) if c]
        return min(caps) if caps else None


# Google's free tier: 15 RPM, 250K input TPM and 500 RPD per Flash-Lite model.
GEMINI_PROFILE = Profile(
    key=GEMINI,
    models=("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
    requests_per_minute=12,
    tokens_per_minute=200_000,
    daily_stop=475,
    history_tokens=8_000,
    tool_rounds=5,
    rows_default=25,
    rows_max=100,
    request_timeout=60.0,
    job_timeout=180.0,
)

# Google's free tier: 30 RPM, 16K input TPM and 14,400 RPD per Gemma 4 model.
GEMMA_PROFILE = Profile(
    key=GEMMA,
    models=("gemma-4-26b-a4b-it", "gemma-4-31b-it"),
    requests_per_minute=27,
    tokens_per_minute=14_000,
    request_token_cap=12_000,
    daily_stop=13_680,
    history_tokens=1_500,
    tool_rounds=3,
    rows_default=10,
    rows_max=30,
    # A slow free-tier Gemma 4 answer has taken 33 seconds; a hung request never answers at all.
    request_timeout=45.0,
    job_timeout=300.0,
)

BUILT_IN = {GEMINI: GEMINI_PROFILE, GEMMA: GEMMA_PROFILE}
