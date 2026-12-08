"""2.0.0: every 1.x setup becomes the same chain, as providers and steps (presets.from_1x, migration 0019)."""

import importlib

import pytest
from django.apps import apps
from django.db import connection
from django.db.migrations.executor import MigrationExecutor

from aichat import presets
from aichat.models import AIChatSettings, Fact, Provider, Route, Step

forwards = importlib.import_module("aichat.migrations.0019_from_1x").forwards

LOCAL = dict(local_base_url="http://host.docker.internal:11434/v1", local_model="gemma4:e4b")


def _chain(setup):
    return [(s.provider, s.model) for s in setup.steps]


def _paced(step, percent=presets.HEADROOM_PERCENT):
    return presets.paced(step.requests_per_minute, percent)


def test_gemini_becomes_the_gemini_preset_at_googles_published_limits():
    setup = presets.from_1x(dict(api_key="k", profile="gemini"))
    assert setup.preset == presets.GEMINI and setup.pattern == presets.PRIORITY
    assert _chain(setup) == [("google", "gemini-3.5-flash-lite"), ("google", "gemini-3.1-flash-lite")]
    first = setup.steps[0]
    assert (first.requests_per_minute, first.tokens_per_minute, first.requests_per_day) == (15, 250_000, 500)
    # What aichat keeps to: the 1.x daily stop exactly, and a pace still under Google's.
    assert presets.paced(first.requests_per_day, presets.DAILY_STOP_PERCENT) == 475
    assert _paced(first) == 13
    assert [p.name for p in setup.providers] == ["google"]
    assert setup.providers[0].api_key == "k"


def test_gemma_keeps_its_request_cap_and_short_timeout():
    setup = presets.from_1x(dict(api_key="k", profile="gemma"))
    assert setup.preset == presets.GEMMA
    assert _chain(setup) == [("google", "gemma-4-26b-a4b-it"), ("google", "gemma-4-31b-it")]
    assert all(s.settings == {"request_token_cap": 12_000, "request_timeout": 45} for s in setup.steps)
    assert presets.paced(setup.steps[0].requests_per_day, presets.DAILY_STOP_PERCENT) == 13_680
    assert _paced(setup.steps[0]) == 27


def test_custom_keeps_its_own_chain_and_pace():
    setup = presets.from_1x(
        dict(api_key="k", profile="custom", model="a", fallback_models="b; a ;c,d", requests_per_minute=12)
    )
    assert setup.preset == presets.CUSTOM
    assert _chain(setup) == [("google", m) for m in "abcd"]
    assert all(_paced(s) == 12 and not s.tokens_per_minute and not s.requests_per_day for s in setup.steps)


def test_custom_at_no_pace_still_sends_one_a_minute_as_before():
    setup = presets.from_1x(dict(api_key="k", profile="custom", model="a", fallback_models="", requests_per_minute=0))
    assert _paced(setup.steps[0]) == 1


@pytest.mark.parametrize("kept", [1, 2, 7, 12, 15, 20, 27, 50, 475, 13_680, 60_000])
def test_a_kept_pace_survives_the_round_trip(kept):
    for percent in (90, 95, 80, 50):
        assert presets.paced(presets.unpaced(kept, percent), percent) == kept


def test_fallback_on_gemini_becomes_cloud_first():
    setup = presets.from_1x(dict(api_key="k", profile="gemini", local_mode="fallback", **LOCAL))
    assert setup.preset == presets.CLOUD_FIRST
    assert _chain(setup)[-1] == ("local", "gemma4:e4b")
    assert _chain(setup)[:2] == [("google", "gemini-3.5-flash-lite"), ("google", "gemini-3.1-flash-lite")]
    assert setup.steps == presets.preset_steps(presets.CLOUD_FIRST, local="local", local_model="gemma4:e4b")


def test_fallback_on_gemma_keeps_gemma_then_local_as_custom():
    setup = presets.from_1x(dict(api_key="k", profile="gemma", local_mode="fallback", **LOCAL))
    assert setup.preset == presets.CUSTOM
    assert [m for _, m in _chain(setup)] == ["gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemma4:e4b"]


@pytest.mark.parametrize("profile", ["gemini", "gemma", "custom"])
def test_first_puts_the_local_step_first_in_priority(profile):
    setup = presets.from_1x(dict(api_key="k", profile=profile, model="a", local_mode="first", **LOCAL))
    assert setup.preset == presets.CUSTOM and setup.pattern == presets.PRIORITY
    assert _chain(setup)[0] == ("local", "gemma4:e4b")
    assert all(p == "google" for p, _ in _chain(setup)[1:]) and len(setup.steps) > 1


@pytest.mark.parametrize("mode", ["fallback", "first"])
def test_no_key_with_a_local_model_is_local_only(mode):
    setup = presets.from_1x(dict(api_key="", profile="gemini", local_mode=mode, **LOCAL))
    assert setup.preset == presets.LOCAL_ONLY
    assert _chain(setup) == [("local", "gemma4:e4b")]
    assert [p.name for p in setup.providers] == ["local"]


def test_no_key_and_no_local_model_has_no_steps():
    setup = presets.from_1x(dict(api_key="", profile="gemini", local_mode="off", **LOCAL))
    assert setup.steps == [] and setup.providers == [] and setup.preset == presets.CUSTOM


def test_local_off_leaves_its_fields_behind():
    setup = presets.from_1x(dict(api_key="k", profile="gemini", local_mode="off", **LOCAL))
    assert [p.name for p in setup.providers] == ["google"]
    assert all(p == "google" for p, _ in _chain(setup))


def test_the_local_provider_keeps_every_local_setting():
    setup = presets.from_1x(
        dict(
            api_key="",
            local_mode="first",
            local_api_key=" sk ",
            local_context_tokens=16_384,
            local_max_concurrent=2,
            local_timeout_seconds=90,
            local_requests_per_minute=20,
            local_daily_limit=50,
            **LOCAL,
        )
    )
    local = setup.providers[0]
    assert (local.kind, local.base_url, local.api_key) == (presets.OPENAI, LOCAL["local_base_url"], "sk")
    assert (local.context_tokens, local.max_concurrent, local.timeout_seconds) == (16_384, 2, 90)
    # A server of its own: loaded at start, and kept loaded.
    assert local.warm_up and local.keep_alive == presets.KEEP_MINUTES
    step = setup.steps[0]
    # Limits on anything but Google are kept as given.
    assert (step.requests_per_minute, step.requests_per_day, step.tokens_per_minute) == (20, 50, 0)


def test_a_hosted_gateway_is_neither_warmed_up_nor_kept_alive():
    setup = presets.from_1x(
        dict(api_key="", local_mode="fallback", local_base_url="https://openrouter.ai/api/v1", local_model="x")
    )
    assert not setup.providers[0].warm_up
    assert setup.providers[0].keep_alive == presets.KEEP_SERVER


def test_facts_become_one_always_fact():
    assert presets.from_1x(dict(api_key="k", facts="  ")).facts == []
    [fact] = presets.from_1x(dict(api_key="k", facts="Coins come from /daily.")).facts
    assert fact == dict(title="Facts", text="Coins come from /daily.", mode="always", position=0)


def _clear():
    for model in (Step, Route, Provider, Fact, AIChatSettings):
        model.objects.all().delete()


BEFORE = [("aichat", "0018_providers_routes_steps")]
AFTER = [("aichat", "0019_from_1x")]


def _migrate(targets):
    executor = MigrationExecutor(connection)
    executor.migrate(targets)
    return executor.loader.project_state(targets).apps


def test_the_migration_turns_a_1x_row_into_providers_steps_and_a_fact():
    _clear()
    old = _migrate(BEFORE)
    try:
        old.get_model("aichat", "AIChatSettings").objects.create(
            api_key="k", profile="gemini", local_mode="fallback", facts="Be nice.", **LOCAL
        )
        new = _migrate(AFTER)
        forwards(new, None)  # run again: nothing doubles

        Route_, Step_ = new.get_model("aichat", "Route"), new.get_model("aichat", "Step")
        assert sorted(Route_.objects.values_list("capability", flat=True)) == sorted(presets.CAPABILITIES)
        chat = Route_.objects.get(capability=presets.CHAT)
        assert chat.preset == presets.CLOUD_FIRST and chat.pattern == presets.PRIORITY
        steps = Step_.objects.filter(route=chat).order_by("position")
        assert [(s.provider.name, s.model) for s in steps] == [
            ("google", "gemini-3.5-flash-lite"),
            ("google", "gemini-3.1-flash-lite"),
            ("local", "gemma4:e4b"),
        ]
        local = new.get_model("aichat", "Provider").objects.get(name="local")
        assert (local.kind, local.base_url) == (presets.OPENAI, LOCAL["local_base_url"])
        Fact_ = new.get_model("aichat", "Fact")
        assert list(Fact_.objects.values_list("text", "mode")) == [("Be nice.", "always")]

        image = Route_.objects.get(capability=presets.IMAGE)
        assert not image.enabled and not Step_.objects.filter(route=image).exists()
        assert (image.per_person_daily, image.bot_daily, image.cooldown_seconds) == (5, 100, 60)
        song = Route_.objects.get(capability=presets.SONG)
        assert (song.per_person_daily, song.bot_daily, song.max_wait_seconds) == (2, 20, 300)
    finally:
        _migrate(MigrationExecutor(connection).loader.graph.leaf_nodes("aichat"))
        _clear()


def test_the_usage_key_is_the_one_1x_counted_under():
    google = Provider(name="google", kind=presets.GOOGLE)
    local = Provider(name="local", kind=presets.OPENAI)
    assert Step(provider=google, model="gemini-3.5-flash-lite").usage_key == "gemini-3.5-flash-lite"
    assert Step(provider=local, model="gemma4:e4b").usage_key == "local:gemma4:e4b"


def test_the_migration_without_a_settings_row_only_makes_the_routes():
    _clear()
    try:
        forwards(apps, None)
        assert Route.objects.count() == 4
        assert not Provider.objects.exists() and not Step.objects.exists()
    finally:
        _clear()
