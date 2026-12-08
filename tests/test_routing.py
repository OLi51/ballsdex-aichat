"""2.0.0: the chat route's steps, as lanes, in the route's pattern (routing.py, AIChat._answer)."""

import asyncio
import time

import pytest
from fakes import FakeChannel, FakeResponse, FakeUser, JsonServer, api_error, completion, install_gemini, make_cog, say

from aichat import presets
from aichat.ext.routing import ChatRoute, group_lanes, load_chat_route, resolve_secret, rotate
from aichat.models import AIChatSettings, Provider, Route, Step

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")
MODEL = "gemma4:e4b"


@pytest.fixture
def local():
    started = []

    def start(script):
        server = JsonServer(script if callable(script) else lambda n, body: script)
        started.append(server)
        return server

    yield start
    for server in started:
        server.close()


def _local(server, mode="fallback", **extra):
    return dict(local_mode=mode, local_base_url=f"{server.url}/v1", local_model=MODEL, **extra)


async def _route(**changes) -> None:
    await Route.objects.filter(capability=presets.CHAT).aupdate(**changes)


async def _wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        await asyncio.sleep(0.01)


# ---------------- lanes ----------------


async def test_steps_next_to_each_other_on_one_provider_are_one_lane():
    await make_cog(local_mode="fallback", local_base_url="http://ollama:11434/v1", local_model=MODEL)
    config = await AIChatSettings.objects.afirst()
    route = await load_chat_route(config)
    assert [(lane.name, lane.models) for lane in route.lanes] == [
        ("google", ["primary", "fallback"]),
        ("local", [f"local:{MODEL}"]),
    ]
    # Google, then local, then Google again: three lanes, the last sharing the first one's queue.
    chat = await Route.objects.aget(capability=presets.CHAT)
    google = await Provider.objects.aget(name="google")
    await Step.objects.acreate(route=chat, position=9, provider=google, model="third")
    route = await load_chat_route(config)
    assert [lane.name for lane in route.lanes] == ["google", "local", "google"]


async def test_a_switched_off_step_is_left_out_and_no_step_means_no_chat():
    cog = await make_cog()
    await Step.objects.filter(model="primary").aupdate(enabled=False)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    assert gemini.models == ["fallback"]

    await Step.objects.all().aupdate(enabled=False)
    message = await say(cog, BOB, "hi")
    assert message.channel.texts == [] and gemini.models == ["fallback"]
    cog.cog_unload()


def test_round_robin_starts_one_step_further_each_turn():
    assert [rotate([1, 2, 3], n) for n in range(4)] == [[1, 2, 3], [2, 3, 1], [3, 1, 2], [1, 2, 3]]
    assert rotate([], 5) == []


async def test_round_robin_shares_the_turns_between_the_steps():
    cog = await make_cog()
    await _route(pattern=presets.ROUND_ROBIN)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    for user in (ALICE, BOB, ALICE, BOB):
        await say(cog, user, "hi")
    assert sorted(gemini.models[:2]) == ["fallback", "primary"]
    assert gemini.models[:2] == gemini.models[2:]
    cog.cog_unload()


async def test_priority_keeps_the_order_while_every_lane_has_room(local):
    server = local(completion("from home"))
    cog = await make_cog(max_wait_seconds=0, **_local(server))
    install_gemini(lambda *a: FakeResponse(text="from google"))
    cog.stats("google").seconds = 100  # slow turns, but the door is off: Google isn't full
    message = await say(cog, ALICE, "hi")
    assert message.channel.texts == ["from google"] and server.requests == []
    cog.cog_unload()


async def test_crisscross_goes_where_the_turn_starts_soonest(local):
    server = local(completion("from home"))
    cog = await make_cog(max_wait_seconds=0, **_local(server))
    await _route(pattern=presets.CRISSCROSS)
    gate = asyncio.Event()

    async def slow(model, contents, config, n):
        if n == 1:
            await gate.wait()
        return FakeResponse(text="from google")

    install_gemini(slow)
    cog.stats("google").seconds = 100
    first = asyncio.create_task(say(cog, ALICE, "hi", FakeChannel()))
    await _wait_until(lambda: cog.queue("google").turns_ahead == 1)
    # Google has one turn ahead (about 100 s); the local line has a free slot.
    message = await say(cog, BOB, "me too")
    assert message.channel.texts == ["from home"]
    gate.set()
    await first
    cog.cog_unload()


# ---------------- providers ----------------


async def test_each_google_provider_uses_its_own_key_and_the_next_answers_when_one_fails():
    cog = await make_cog(fallback_models="")
    chat = await Route.objects.aget(capability=presets.CHAT)
    second = await Provider.objects.acreate(name="paid", kind=presets.GOOGLE, api_key="paid-key")
    await Step.objects.acreate(route=chat, position=5, provider=second, model="paid-model")
    gemini = install_gemini(lambda model, *a: api_error(503) if model == "primary" else FakeResponse(text="ok"))
    message = await say(cog, ALICE, "hi")
    assert message.channel.texts == ["ok"]
    assert gemini.models == ["primary", "paid-model"]
    assert gemini.keys == ["k", "paid-key"]
    cog.cog_unload()


def test_a_key_may_be_read_from_the_environment_or_a_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AICHAT_TEST_KEY", " from-env ")
    secret = tmp_path / "key"
    secret.write_text("from-file\n", encoding="utf-8")
    assert resolve_secret("env:AICHAT_TEST_KEY") == "from-env"
    assert resolve_secret(f"file:{secret}") == "from-file"
    assert resolve_secret(" plain ") == "plain"
    assert resolve_secret("env:AICHAT_NOT_SET") == ""
    assert resolve_secret(f"file:{tmp_path / 'missing'}") == ""


async def test_the_key_reference_is_resolved_for_the_request(monkeypatch):
    monkeypatch.setenv("AICHAT_TEST_KEY", "secret-from-env")
    cog = await make_cog()
    await Provider.objects.filter(name="google").aupdate(api_key="env:AICHAT_TEST_KEY")
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    assert gemini.keys == ["secret-from-env"]
    cog.cog_unload()


# ---------------- when every step fails ----------------


async def test_the_then_preset_gets_the_turn_when_every_step_fails():
    cog = await make_cog(fallback_models="")
    await _route(then_preset=presets.GEMMA)
    gemini = install_gemini(lambda model, *a: api_error(503) if model == "primary" else FakeResponse(text="gemma here"))
    message = await say(cog, ALICE, "hi")
    assert message.channel.texts == ["gemma here"]
    assert gemini.models[0] == "primary" and gemini.models[1] in presets.GEMMA_MODELS
    cog.cog_unload()


async def test_the_then_preset_skips_models_already_tried():
    await make_cog(profile="gemini")
    await _route(then_preset=presets.GEMINI)
    config = await AIChatSettings.objects.afirst()
    route = await load_chat_route(config)
    assert route.then == []


async def test_the_routes_own_fail_message_replaces_the_generic_one():
    cog = await make_cog(fallback_models="")
    await _route(fail_message="The oracle is resting.")
    install_gemini(lambda *a: api_error(500))
    message = await say(cog, ALICE, "hi")
    assert message.channel.texts == ["The oracle is resting."]
    cog.cog_unload()


def test_lanes_need_steps():
    assert group_lanes([], AIChatSettings()) == []
    assert ChatRoute(pattern=presets.PRIORITY, lanes=[]).has_google is False
