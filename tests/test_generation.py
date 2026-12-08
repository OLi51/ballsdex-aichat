"""2.0.0: each step's generation settings, the reply length, and keeping a local model loaded."""

import logging

import pytest
from fakes import FakeResponse, FakeUser, JsonServer, completion, install_gemini, make_cog, say
from google.genai import types

import aichat.ext.local as local_mod
from aichat import overrides
from aichat.ext.routing import ProviderInfo
from aichat.models import AIChatSettings, Provider, Step

ALICE = FakeUser(1, "alice")
MODEL = "gemma4:e4b"


@pytest.fixture
def server():
    started = []

    def start(script):
        s = JsonServer(script)
        started.append(s)
        return s

    yield start
    for s in started:
        s.close()


@pytest.fixture(autouse=True)
def no_refusals_remembered(monkeypatch):
    monkeypatch.setattr(local_mod, "_KEEP_ALIVE_REFUSED", set())


async def local_cog(url, **settings):
    return await make_cog(api_key="", local_mode="first", local_base_url=f"{url}/v1", local_model=MODEL, **settings)


# ---------------- keep-alive ----------------


async def test_a_local_model_is_kept_loaded_for_30_minutes_by_default(server):
    local = server(lambda n, body: completion("hi"))
    cog = await local_cog(local.url)
    await say(cog, ALICE, "hello")
    assert local.bodies[0]["keep_alive"] == "30m"
    cog.cog_unload()


@pytest.mark.parametrize("keep, minutes, sent", [("minutes", 5, "5m"), ("always", 30, -1), ("server", 30, None)])
async def test_keep_alive_follows_the_provider(server, keep, minutes, sent):
    local = server(lambda n, body: completion("hi"))
    cog = await local_cog(local.url)
    await Provider.objects.filter(name="local").aupdate(keep_alive=keep, keep_alive_minutes=minutes)
    await say(cog, ALICE, "hello")
    assert local.bodies[0].get("keep_alive") == sent
    cog.cog_unload()


def test_a_hosted_gateway_is_never_sent_keep_alive():
    gateway = Provider(name="gw", kind="openai", base_url="https://openrouter.ai/api/v1", keep_alive="always")
    assert ProviderInfo.of(gateway).keep_alive_value is None
    own = Provider(name="own", kind="openai", base_url="http://192.168.1.20:11434/v1", keep_alive="always")
    assert ProviderInfo.of(own).keep_alive_value == -1


async def test_a_server_that_refuses_keep_alive_is_asked_again_without_it(server, caplog):
    def script(n, body):
        if "keep_alive" in body:
            return 400, {"error": {"message": "Unrecognized request argument supplied: keep_alive"}}
        return completion("hi")

    local = server(script)
    cog = await local_cog(local.url)
    with caplog.at_level(logging.WARNING, logger="ballsdex.packages.aichat"):
        await say(cog, ALICE, "hello")
        await say(cog, FakeUser(2, "bob"), "hello again")
    assert ["keep_alive" in b for b in local.bodies] == [True, False, False]
    assert sum("refused keep_alive" in r.getMessage() for r in caplog.records) == 1
    cog.cog_unload()


# ---------------- generation settings, local ----------------


async def test_a_local_steps_settings_go_in_the_request(server):
    local = server(lambda n, body: completion("hi"))
    cog = await local_cog(local.url, local_context_tokens=32768)
    settings = {
        "temperature": 0.3, "top_p": 0.9, "max_output_tokens": 600, "stop": ["\nUser:"], "thinking": "high",
        "extra": {"repeat_penalty": 1.1},
    }
    await Step.objects.filter(model=MODEL).aupdate(settings=settings)
    await say(cog, ALICE, "hello")
    body = local.bodies[0]
    assert (body["temperature"], body["top_p"], body["max_tokens"], body["stop"]) == (0.3, 0.9, 600, ["\nUser:"])
    assert (body["reasoning_effort"], body["repeat_penalty"]) == ("high", 1.1)
    cog.cog_unload()


async def test_the_reply_length_caps_a_reply_inside_the_context(server):
    local = server(lambda n, body: completion("hi"))
    cog = await local_cog(local.url, local_context_tokens=32768, reply_length="short")
    await say(cog, ALICE, "hello")
    assert local.bodies[0]["max_tokens"] == 512
    # A 4K context leaves less than the long length's cap after the request: the cap is cut to fit.
    cog = await local_cog(local.url, local_context_tokens=4096, reply_length="long")
    await say(cog, ALICE, "hello")
    assert 1024 <= local.bodies[1]["max_tokens"] < 4096
    cog.cog_unload()


async def test_a_reply_cut_at_its_cap_is_logged(server, caplog):
    def script(n, body):
        out = completion("a very long")
        out["choices"][0]["finish_reason"] = "length"
        return out

    local = server(script)
    cog = await local_cog(local.url)
    with caplog.at_level(logging.INFO, logger="ballsdex.packages.aichat"):
        await say(cog, ALICE, "tell me everything")
    assert any("stopped at its output cap" in r.getMessage() for r in caplog.records)
    cog.cog_unload()


# ---------------- generation settings, Google ----------------


async def test_a_google_steps_settings_go_in_the_config():
    cog = await make_cog(reply_length="short")
    await Step.objects.filter(model="primary").aupdate(
        settings={"temperature": 1.2, "thinking": "low", "safety": "block_only_high", "extra": {"labels": {"a": "b"}}}
    )
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    config = gemini.requests[0][2]
    assert (config.temperature, config.max_output_tokens) == (1.2, 512)
    assert config.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert {s.threshold for s in config.safety_settings} == {types.HarmBlockThreshold.BLOCK_ONLY_HIGH}
    assert len(config.safety_settings) == 4
    assert config.http_options.extra_body == {"labels": {"a": "b"}}
    cog.cog_unload()


async def test_unreadable_settings_are_left_out():
    cog = await make_cog()
    await Step.objects.filter(model="primary").aupdate(settings={"temperature": "warm", "safety": "whatever"})
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    config = gemini.requests[0][2]
    assert config.temperature is None and config.safety_settings is None
    assert config.max_output_tokens == 2048
    cog.cog_unload()


def test_overrides_fall_back_to_the_default_when_unreadable():
    config = AIChatSettings(overrides={"turn_days": "seven", "reply_tokens_long": "4000"}, reply_length="long")
    assert overrides.get(config, "turn_days") == 30
    assert overrides.reply_tokens(config) == 4000
    assert overrides.reply_tokens(AIChatSettings()) == 2048
