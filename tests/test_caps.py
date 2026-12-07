"""The 1.6.0 caps on their own: profiles, token estimates, the token window, and the waiting-list estimate."""

import importlib
import math

import pytest

from django.apps import apps as django_apps

from aichat.ext.gemini_queue import ModelLimiters, RateLimiter, RequestTooLargeError, TurnStats
from aichat.ext.profiles import CUSTOM, GEMINI_PROFILE, GEMMA_PROFILE, resolve
from aichat.ext.tokens import TokenEstimator, text_tokens
from aichat.models import AIChatSettings


def test_built_in_profiles_ignore_the_custom_fields():
    row = AIChatSettings(profile="gemma", model="something-else", fallback_models="", requests_per_minute=999)
    assert resolve(row) is GEMMA_PROFILE
    assert resolve(AIChatSettings(profile="gemini")) is GEMINI_PROFILE


def test_custom_profile_is_the_admins_chain_and_rate():
    row = AIChatSettings(profile="custom", model="a", fallback_models="b;c", requests_per_minute=0)
    profile = resolve(row)
    assert (profile.key, profile.models, profile.requests_per_minute) == (CUSTOM, ("a", "b", "c"), 1)
    # 1.5.1's behaviour: nothing metered but requests.
    assert (profile.tokens_per_minute, profile.max_request_tokens, profile.daily_stop, profile.history_tokens) == (
        None,
        None,
        None,
        None,
    )


def test_every_cap_stays_under_googles_limits():
    # Google's free tier per model: Flash-Lite 15 RPM / 250K TPM / 500 RPD, Gemma 4 30 / 16K / 14,400.
    for profile, (rpm, tpm, rpd) in ((GEMINI_PROFILE, (15, 250_000, 500)), (GEMMA_PROFILE, (30, 16_000, 14_400))):
        assert profile.requests_per_minute < rpm
        assert profile.tokens_per_minute < tpm
        assert profile.daily_stop < rpd
        assert profile.max_request_tokens <= profile.tokens_per_minute
    # Gemma's history budget leaves most of a request for the system prompt, tools and results.
    assert GEMMA_PROFILE.history_tokens * 4 < GEMMA_PROFILE.max_request_tokens


def test_migration_puts_untouched_rows_on_the_gemini_profile():
    migration = importlib.import_module("aichat.migrations.0014_model_profiles")
    AIChatSettings.objects.all().delete()
    untouched = AIChatSettings.objects.create(
        model="gemini-3.5-flash-lite", fallback_models="gemini-3.1-flash-lite", requests_per_minute=12, profile="custom"
    )
    changed = AIChatSettings.objects.create(
        model="gemini-2.5-flash", fallback_models="gemini-3.1-flash-lite", requests_per_minute=12, profile="gemini"
    )
    migration.pick_profile(django_apps, None)
    untouched.refresh_from_db()
    changed.refresh_from_db()
    assert (untouched.profile, changed.profile) == ("gemini", "custom")
    AIChatSettings.objects.all().delete()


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
