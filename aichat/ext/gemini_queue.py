import asyncio
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable

if TYPE_CHECKING:
    from .profiles import Profile

log = logging.getLogger("ballsdex.packages.aichat")


class QueueFullError(Exception):
    """Raised when a job is submitted while the queue is already at capacity."""


class RequestTooLargeError(Exception):
    """A request needs more input tokens than the model's per-minute window can ever hold."""


# Google's per-minute quotas count over a minute; so does the token window.
WINDOW_SECONDS = 60.0


@dataclass
class _Job:
    coro_factory: Callable[[], Awaitable[Any]]
    future: "asyncio.Future[Any]"


class RateLimiter:
    """
    Gate around individual API requests to one model: requests per minute, and optionally input
    tokens per minute.

    This deliberately sits at the API call site rather than around a whole chat turn. One turn
    issues one request per tool round, plus a fresh set for every model in the chain that gets
    tried — so pacing per turn under-counts actual API usage by however many tools the model decides
    to call, which is exactly the number we don't know in advance. Gating here makes
    `requests_per_minute` mean requests per minute.

    Requests are paced to a minimum interval. Tokens are counted in a rolling 60-second window: a
    request waits until the window has room for its estimated input tokens, and the estimate is
    replaced by the API's own count once the response says it (settle). Every tool round re-sends the
    whole conversation, so on a small token quota (Gemma's 16K a minute) the window binds long before
    the request rate does.
    """

    def __init__(self, requests_per_minute: int = 12, tokens_per_minute: int | None = None):
        self._lock = asyncio.Lock()
        self._last_call = float("-inf")
        self._blocked_until = float("-inf")
        self._aside_until = float("-inf")
        # Server-side failures in a row, for how long the next set_aside lasts (the Limits tab's back-off).
        self.strikes = 0
        # [timestamp, tokens] per request still inside the window; lists, so settle() can fix one.
        self._window: deque[list[float]] = deque()
        self.set_rate(requests_per_minute, tokens_per_minute)

    def set_rate(self, requests_per_minute: int, tokens_per_minute: int | None = None):
        self.min_interval = 60.0 / max(requests_per_minute, 1)
        self.tokens_per_minute = tokens_per_minute or None

    def _prune(self, now: float):
        while self._window and self._window[0][0] <= now - WINDOW_SECONDS:
            self._window.popleft()

    def tokens_in_window(self) -> int:
        self._prune(time.monotonic())
        return int(sum(tokens for _, tokens in self._window))

    def wait_time(self, tokens: int = 0) -> float:
        """
        Seconds until this bucket would let a request of `tokens` input tokens through, without
        taking the slot. math.inf when the request is bigger than the whole window.

        A peek, so the caller can compare buckets and pick the one with room soonest before
        committing to a model. Never blocks and never reserves anything.
        """
        now = time.monotonic()
        wait = max(0.0, self.min_interval - (now - self._last_call), self._blocked_until - now)
        limit = self.tokens_per_minute
        if limit and tokens:
            if tokens > limit:
                return math.inf
            self._prune(now)
            excess = sum(t for _, t in self._window) + tokens - limit
            # Room appears as the oldest requests age out of the window.
            for stamp, spent in self._window:
                if excess <= 0:
                    break
                excess -= spent
                wait = max(wait, stamp + WINDOW_SECONDS - now)
        return wait

    async def acquire(self, tokens: int = 0) -> list[float]:
        """
        Block until it's safe to issue the next API request, and take the slot.

        Returns the window entry for this request, so the caller can settle() it with the real
        count. Raises RequestTooLargeError for a request no wait would let through.
        """
        async with self._lock:
            while True:
                wait = self.wait_time(tokens)
                if wait == math.inf:
                    raise RequestTooLargeError(
                        f"{tokens} input tokens is more than the {self.tokens_per_minute} a minute this model allows"
                    )
                if wait <= 0:
                    break
                await asyncio.sleep(wait)
            now = time.monotonic()
            self._last_call = now
            entry = [now, float(tokens)]
            if self.tokens_per_minute:
                self._prune(now)
                self._window.append(entry)
            return entry

    @staticmethod
    def settle(entry: list[float], tokens: int | None):
        """Replace a request's estimated tokens with the count the API reported."""
        if tokens:
            entry[1] = float(tokens)

    def penalize(self, seconds: float):
        """
        Keep requests off this model for a while: it answered with a per-minute 429.

        The pacing is set below Google's limits, so a per-minute 429 means something else is using
        the same quota (another bot or feature on the key) or the estimate was low. Retrying the
        same model at once would only collect another 429.
        """
        self._blocked_until = max(self._blocked_until, time.monotonic() + seconds)

    def set_aside(self, seconds: float):
        """
        Try other models first for a while: this one just failed on Google's side (a 5xx, or no
        answer before the timeout).

        Unlike penalize(), nothing waits for it. A model that is down tends to stay down for
        minutes, so leading every turn with it costs each one a failure, or a whole timeout, before
        the other model gets a go. But when every model is set aside, waiting would only delay the
        same failures, so they are all still tried at once, in the usual order.
        """
        self._aside_until = max(self._aside_until, time.monotonic() + seconds)

    def recovered(self):
        """It answered: back in the usual order, and the next failure counts from the first step."""
        self.strikes = 0
        self._aside_until = float("-inf")

    @property
    def is_aside(self) -> bool:
        return time.monotonic() < self._aside_until


class ModelLimiters:
    """
    One RateLimiter per model ID, plus congestion-aware ordering of the fallback chain.

    The free tier meters requests per *model*, not per key — a 429 names its quota
    `GenerateRequestsPerMinutePerProjectPerModel-FreeTier` and carries the model in
    `quotaDimensions`. So two models in the chain are two independent 15/min buckets, and pacing
    them through one shared gate threw away half the available throughput.

    `order()` exploits that: when the primary's bucket is busy, a fallback whose bucket is idle
    answers immediately instead of the turn stalling. Daily totals don't change (each model
    already had its own daily pool) — the gain is entirely in requests per minute.
    """

    # Buckets are compared at whole-second resolution so that a trivially-sooner fallback never
    # displaces the primary. Models are only reordered when the primary is congested enough that
    # waiting for it would be visible to the user — below that, chain order (i.e. quality) wins.
    ORDER_GRANULARITY = 1.0

    def __init__(self, requests_per_minute: int = 12, tokens_per_minute: int | None = None):
        self._rpm = max(requests_per_minute, 1)
        self._tpm = tokens_per_minute or None
        # 2.0.0: each step's own pace, by model. Models not named here get the shared one.
        self._rates: dict[str, tuple[int, int | None]] = {}
        self._limiters: dict[str, RateLimiter] = {}

    def _rate(self, model: str) -> tuple[int, int | None]:
        rpm, tpm = self._rates.get(model, (self._rpm, self._tpm))
        return max(rpm, 1), tpm or None

    def set_rate(self, requests_per_minute: int, tokens_per_minute: int | None = None, rates: dict | None = None):
        self._rpm = max(requests_per_minute, 1)
        self._tpm = tokens_per_minute or None
        self._rates = dict(rates or {})
        for model, limiter in self._limiters.items():
            limiter.set_rate(*self._rate(model))

    def get(self, model: str) -> RateLimiter:
        limiter = self._limiters.get(model)
        if limiter is None:
            limiter = RateLimiter(*self._rate(model))
            self._limiters[model] = limiter
        return limiter

    def held_back(self) -> dict[str, float]:
        """The models set aside or held back after a 429 right now, with until when (time.monotonic())."""
        now = time.monotonic()
        return {
            model: until
            for model, limiter in self._limiters.items()
            if (until := max(limiter._aside_until, limiter._blocked_until)) > now
        }

    def order(self, models: list[str], exhausted: set[str] | None = None, tokens: int = 0) -> list[str]:
        """
        The chain re-sorted to the model with room soonest first, ties keeping their original
        (quality) order. `tokens` is the estimated size of the turn's first request, so a model
        whose token window is full yields to one whose window has room.

        `sorted` is stable, so equal buckets — the normal case on a quiet instance — leave the
        list exactly as the owner configured it.

        A model recently set aside (see RateLimiter.set_aside) sorts behind the ones that weren't.

        `exhausted` names models that have already reported their *daily* quota spent; they sort
        behind everything else regardless of congestion. They are demoted rather than dropped,
        because that belief comes from a single API response and could be wrong (a reset we
        haven't seen, a transient mislabelled upstream) — last place costs one wasted request in
        the rare case it's stale, while removing them outright could leave the chain empty and the
        bot mute.
        """
        exhausted = exhausted or set()

        def soonest(model: str) -> float:
            wait = self.get(model).wait_time(tokens)
            return wait if wait == math.inf else float(int(wait / self.ORDER_GRANULARITY))

        return sorted(models, key=lambda m: (m in exhausted, self.get(m).is_aside, soonest(m)))


class GeminiQueue:
    """
    Serializes every chat turn behind a single worker, so a shared API key (potentially reused
    across several bots/servers) is never hit with concurrent requests. Callers
    `await queue.submit(...)` and transparently wait their turn.

    The cog runs the *whole* turn as the job — budget check, reading history, the API requests and
    saving the exchange — so a turn always sees every turn that finished before it, in order.

    The queue provides ordering, concurrency of one, backpressure and a timeout. Per-minute
    pacing is NOT done here — it belongs to `self.limiters`, which the chat client acquires from
    before each individual API request (see RateLimiter and ModelLimiters for why).
    """

    def __init__(self, requests_per_minute: int = 12, max_queue_size: int = 30, job_timeout: float = 180.0):
        self.limiters = ModelLimiters(requests_per_minute)
        self.max_queue_size = max_queue_size
        # Generous, because a turn's duration includes the limiters waiting out the interval and
        # the token window before each of its requests: at 12/minute a five-round turn can
        # legitimately spend most of a minute just holding the rate down, and on Gemma a turn may
        # wait for the token window to empty. A ceiling for a wedged request, not a target.
        self.job_timeout = job_timeout
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._running = 0

    def set_rate(self, requests_per_minute: int, tokens_per_minute: int | None = None):
        self.limiters.set_rate(requests_per_minute, tokens_per_minute)

    def configure(self, profile: "Profile"):
        """Pacing and the job timeout for the profile the next turn runs under."""
        self.limiters.set_rate(profile.requests_per_minute, profile.tokens_per_minute, profile.rates)
        self.job_timeout = profile.job_timeout

    def start(self):
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.get_running_loop().create_task(self._worker())

    def stop(self):
        if self._worker_task is not None:
            self._worker_task.cancel()
            self._worker_task = None
        # Cancelling the worker only settles whichever job it was actively processing (see
        # _worker's CancelledError handler). Anything still sitting in the queue was never
        # touched, so without this its future would never resolve and the caller waiting on
        # `submit()` would hang forever (e.g. on cog reload with more than one request queued).
        while not self._queue.empty():
            try:
                job = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not job.future.done():
                job.future.cancel()
            self._queue.task_done()

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    @property
    def turns_ahead(self) -> int:
        """Turns a newcomer would wait behind: everything queued, plus the one being answered."""
        return self._queue.qsize() + self._running

    async def submit(self, coro_factory: Callable[[], Awaitable[Any]]) -> Any:
        """Queue a job and wait for its result, respecting the configured request rate."""
        if self._queue.qsize() >= self.max_queue_size:
            raise QueueFullError("Too many people are waiting on the AI right now, try again in a bit.")

        future: "asyncio.Future[Any]" = asyncio.get_running_loop().create_future()
        await self._queue.put(_Job(coro_factory, future))
        return await future

    async def _worker(self):
        while True:
            job = await self._queue.get()
            self._running = 1
            try:
                result = await asyncio.wait_for(job.coro_factory(), timeout=self.job_timeout)
                if not job.future.done():
                    job.future.set_result(result)
            except asyncio.CancelledError:
                if not job.future.done():
                    job.future.cancel()
                raise
            except Exception as e:
                # Handed to the submitter, which decides what it means: a spent budget is raised
                # from inside the job on purpose and is not an error, and real failures are logged
                # where there's context to log them with. Logging here as well doubled every line.
                log.debug(f"Queued job raised {e!r}")
                if not job.future.done():
                    job.future.set_exception(e)
            finally:
                self._running = 0
                self._queue.task_done()


class TurnStats:
    """
    Running averages of what one turn costs, for the waiting-list door.

    The queue makes everyone wait their turn, which is fine for a few people and awful for twenty:
    the last one waits minutes for "what's my best attack card?". The door refuses a new message up
    front when its estimated wait is too long, instead of letting it sit in line. The estimate is
    turns ahead times the time one turn takes, which is the slowest of: how long turns actually
    take, how long the request pacing makes them, and how long the token window makes them.
    """

    WEIGHT = 0.2

    def __init__(self, seconds: float = 4.0, requests: float = 1.5, tokens: float = 3_000.0):
        # Priors for a fresh start; real turns replace them within a few dozen.
        self.seconds = seconds
        self.requests = requests
        self.tokens = tokens

    def observe(self, seconds: float, requests: int, tokens: int):
        w = self.WEIGHT
        self.seconds += w * (seconds - self.seconds)
        self.requests += w * (requests - self.requests)
        self.tokens += w * (tokens - self.tokens)

    def seconds_per_turn(self, profile: "Profile") -> float:
        models = max(len(profile.models), 1)
        by_requests = self.requests * 60.0 / (profile.requests_per_minute * models)
        by_tokens = self.tokens * 60.0 / (profile.tokens_per_minute * models) if profile.tokens_per_minute else 0.0
        return max(self.seconds, by_requests, by_tokens)

    def estimated_wait(self, turns_ahead: int, profile: "Profile") -> float:
        return turns_ahead * self.seconds_per_turn(profile)
