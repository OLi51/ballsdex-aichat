"""The 1.6.0 caps on their own: profiles, token estimates, the token window, and the waiting-list estimate."""

import math

import pytest

from aichat.ext.gemini_queue import ModelLimiters, RateLimiter, RequestTooLargeError, TurnStats
from aichat.ext.profiles import GEMINI_PROFILE, GEMMA_PROFILE
from aichat.ext.tokens import TokenEstimator, text_tokens
from aichat.models import AIChatSettings
from fakes import lane_profile_of


def _same_caps(profile, built_in):
    """Everything 1.x's built-in profile set, but the per-minute pace (now the headroom's)."""
    assert profile.models == built_in.models
    assert all(profile.stop_for(m) == built_in.daily_stop for m in profile.models)
    for name in ("request_token_cap", "history_tokens", "tool_rounds", "rows_default", "rows_max",
                 "request_timeout", "job_timeout"):
        assert getattr(profile, name) == getattr(built_in, name), name


def test_the_gemini_preset_runs_as_the_1x_gemini_profile():
    profile = lane_profile_of(api_key="k", profile="gemini")
    _same_caps(profile, GEMINI_PROFILE)
    assert (profile.requests_per_minute, profile.tokens_per_minute) == (13, 225_000)


def test_the_gemma_preset_runs_as_the_1x_gemma_profile():
    profile = lane_profile_of(api_key="k", profile="gemma")
    _same_caps(profile, GEMMA_PROFILE)
    assert (profile.requests_per_minute, profile.tokens_per_minute) == (27, 14_400)
    assert profile.max_request_tokens == 12_000


def test_a_1x_custom_profile_is_the_admins_chain_and_rate():
    profile = lane_profile_of(api_key="k", profile="custom", model="a", fallback_models="b;c", requests_per_minute=0)
    assert (profile.models, profile.requests_per_minute) == (("a", "b", "c"), 1)
    # 1.5.1's behaviour: nothing metered but requests.
    assert (profile.tokens_per_minute, profile.max_request_tokens, profile.history_tokens) == (None, None, None)
    assert all(profile.stop_for(m) is None for m in profile.models)
    assert (profile.tool_rounds, profile.rows_default, profile.rows_max) == (5, 25, 100)


def test_every_cap_stays_under_googles_limits():
    # Google's free tier per model: Flash-Lite 15 RPM / 250K TPM / 500 RPD, Gemma 4 30 / 16K / 14,400.
    for name, (rpm, tpm, rpd) in (("gemini", (15, 250_000, 500)), ("gemma", (30, 16_000, 14_400))):
        profile = lane_profile_of(api_key="k", profile=name)
        assert profile.requests_per_minute < rpm
        assert profile.tokens_per_minute < tpm
        assert all(profile.stop_for(m) < rpd for m in profile.models)
        assert profile.max_request_tokens <= profile.tokens_per_minute
    # Gemma's history budget leaves most of a request for the system prompt, tools and results.
    gemma = lane_profile_of(api_key="k", profile="gemma")
    assert gemma.history_tokens * 4 < gemma.max_request_tokens


def test_the_settings_override_what_the_lane_works_out():
    config = AIChatSettings(tool_rounds=2, rows_default=50, rows_max=40, history_tokens=900, headroom_percent=50,
                            daily_stop_percent=80)
    profile = lane_profile_of(config, api_key="k", profile="gemini")
    assert (profile.tool_rounds, profile.rows_default, profile.rows_max, profile.history_tokens) == (2, 40, 40, 900)
    assert (profile.requests_per_minute, profile.tokens_per_minute) == (7, 125_000)
    assert profile.stop_for("gemini-3.5-flash-lite") == 400


def test_digits_are_counted_one_by_one():
    # Gemma's tokenizer splits every digit: a full timestamp is mostly digits.
    assert text_tokens("2026-12-07") == 8 + 1
    assert text_tokens("2026-12-07T22:47:12.123456+00:00") == 24 + math.ceil(8 / 4)
    assert text_tokens("abcdefgh") == 2
    assert text_tokens("") == 0


def test_the_estimate_follows_reported_counts_within_bounds():
    estimator = TokenEstimator()
    assert estimator.scale("m", 1000) == 1000
    estimator.observe("m", 1000, 1500)
    assert estimator.factor("m") == pytest.approx(1.15)
    for _ in range(50):
        estimator.observe("m", 100, 100_000)  # absurd report
    assert estimator.factor("m") <= 1.6
    estimator.observe("m", 1000, None)  # no report: no change
    assert estimator.factor("other") == 1.0


async def test_the_token_window_holds_requests_until_it_has_room():
    limiter = RateLimiter(60_000, 1_000)
    entry = await limiter.acquire(600)
    assert limiter.wait_time(400) < 0.01  # fits next to it
    assert 59 < limiter.wait_time(600) <= 60  # waits for the first to age out
    assert limiter.wait_time(1_001) == math.inf
    # The API said it was only 100 tokens: the window frees up accordingly.
    limiter.settle(entry, 100)
    assert limiter.tokens_in_window() == 100 and limiter.wait_time(600) < 0.01


async def test_a_request_bigger_than_the_window_is_refused_not_waited_for():
    limiter = RateLimiter(60_000, 1_000)
    try:
        await limiter.acquire(1_001)
    except RequestTooLargeError:
        pass
    else:
        raise AssertionError("expected RequestTooLargeError")


async def test_a_penalized_model_waits_and_sorts_last():
    limiters = ModelLimiters(60_000)
    limiters.get("a").penalize(30)
    assert 29 < limiters.get("a").wait_time() <= 30
    assert limiters.order(["a", "b"]) == ["b", "a"]


async def test_a_full_token_window_yields_to_the_other_model():
    limiters = ModelLimiters(60_000, 1_000)
    await limiters.get("a").acquire(900)
    assert limiters.order(["a", "b"], tokens=500) == ["b", "a"]
    # A small request still fits on the first choice: quality order holds.
    assert limiters.order(["a", "b"], tokens=50) == ["a", "b"]


def test_the_wait_estimate_takes_the_slowest_of_time_requests_and_tokens():
    stats = TurnStats(seconds=1.0, requests=2.0, tokens=7_000.0)
    # Gemma: 7K tokens a turn over two models' 14K-a-minute windows is 15 seconds a turn.
    assert stats.seconds_per_turn(GEMMA_PROFILE) == 15.0
    # Flash-Lite: 2 requests a turn over two models at 12 a minute is 5 seconds a turn.
    assert stats.seconds_per_turn(GEMINI_PROFILE) == 5.0
    assert stats.estimated_wait(0, GEMMA_PROFILE) == 0
    assert stats.estimated_wait(4, GEMMA_PROFILE) == 60.0
    stats.observe(seconds=11.0, requests=2, tokens=7_000)
    assert stats.seconds == 3.0
