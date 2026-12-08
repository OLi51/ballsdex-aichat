"""Turns under the 1.6.0 profiles: daily stops, token caps, the waiting-list door, and usage accounting."""

import asyncio
import dataclasses

from fakes import (
    FakeChannel,
    FakeInteraction,
    FakeResponse,
    FakeUser,
    call,
    api_error,
    err429,
    install_gemini,
    make_cog,
    replies,
    say,
)
from google.genai import types

import aichat.ext.client as client_mod
import aichat.ext.routing as routing
from aichat.ext.client import ChainFailedError, run_chat
from aichat.ext.cog import BUDGET_SPENT_REPLY, COOLDOWN_REACTION, TOO_BUSY_REPLY, _fit_history
from aichat.ext.gemini_queue import ModelLimiters
from aichat.ext.profiles import GEMMA_PROFILE, Profile
from aichat.ext.quota import quota_day
from aichat.ext.tokens import contents_tokens, request_tokens
from aichat.ext.tools import build_tools
from aichat.models import ChatMessage, DailyUsage

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")
CAROL = FakeUser(3, "carol")
FLASH_LITE = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")


def _hi():
    return [types.UserContent(parts=[types.Part.from_text(text="alice: hi")])]


async def _wait_until(condition):
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


# ---------------- daily stop ----------------


async def test_a_model_past_its_daily_stop_is_left_alone():
    cog = await make_cog(profile="gemini")
    await DailyUsage.objects.acreate(date=quota_day(), model=FLASH_LITE[0], requests=475)
    gemini = replies("hi")
    await say(cog, ALICE, "hello")
    assert gemini.models == [FLASH_LITE[1]]
    cog.cog_unload()


async def test_every_model_past_its_daily_stop_means_back_tomorrow_without_a_request():
    cog = await make_cog(profile="gemini")
    for model in FLASH_LITE:
        await DailyUsage.objects.acreate(date=quota_day(), model=model, requests=475)
    gemini = replies("hi")
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert gemini.requests == []
    assert channel.texts == [BUDGET_SPENT_REPLY]
    cog.cog_unload()


# ---------------- token caps ----------------


async def test_tool_results_are_cut_to_fit_the_request_cap(monkeypatch):
    # One "list everything" on Gemma used to build a request bigger than its whole minute.
    rows = [{"id": f"{i:X}", "name": f"Card {i}", "attack": 1000 + i, "health": 2000 + i} for i in range(500)]

    async def big(name, args, ctx):
        return {"matched": 500, "results": rows}

    monkeypatch.setattr(client_mod, "dispatch", big)
    profile = Profile(key="t", models=("m",), requests_per_minute=60_000, request_token_cap=3_000, tool_rounds=3)
    gemini = install_gemini(
        lambda model, contents, config, n: FakeResponse(calls=[call("get_my_instances")]) if n == 1 else FakeResponse(text="done")
    )
    reply, _ = await run_chat(
        api_key="k", models=["m"], system_prompt="be nice", history=_hi(), discord_id=1, profile=profile
    )
    assert reply == "done"
    _, contents, config = gemini.requests[1]
    sent = contents[-1].parts[0].function_response.response
    assert 0 < len(sent["results"]) < 500
    assert sent["truncated"] == 500 - len(sent["results"]) and sent["matched"] == 500
    decls, _ = build_tools(False, False, False, profile.rows_default, profile.rows_max)
    assert request_tokens("be nice", decls, contents) <= 3_000


async def test_a_conversation_too_big_for_tools_is_answered_without_them():
    profile = Profile(key="t", models=("m",), requests_per_minute=60_000, request_token_cap=1_000)
    long = [types.UserContent(parts=[types.Part.from_text(text="alice: " + "word " * 600)])]
    gemini = replies("short answer")
    reply, _ = await run_chat(api_key="k", models=["m"], system_prompt="", history=long, discord_id=1, profile=profile)
    assert reply == "short answer"
    assert gemini.requests[0][2].tools is None


async def test_a_request_over_the_cap_even_without_tools_is_never_sent():
    profile = Profile(key="t", models=("m",), requests_per_minute=60_000, request_token_cap=500)
    huge = [types.UserContent(parts=[types.Part.from_text(text="alice: " + "word " * 2_000)])]
    gemini = replies("never")
    try:
        await run_chat(api_key="k", models=["m"], system_prompt="", history=huge, discord_id=1, profile=profile)
    except ChainFailedError as e:
        assert "request cap" in str(e)
    else:
        raise AssertionError("expected ChainFailedError")
    assert gemini.requests == []


async def test_gemma_answers_on_its_third_request_with_short_lists(monkeypatch):
    # Gemma's real pacing (27 a minute: 2.2 s between a turn's requests) is the limiter's business;
    # this is about rounds and list sizes.
    real = routing.lane_profile
    monkeypatch.setattr(
        routing, "lane_profile", lambda *a: dataclasses.replace(real(*a), requests_per_minute=60_000, rates={})
    )
    cog = await make_cog(profile="gemma")
    gemini = install_gemini(lambda model, contents, config, n: FakeResponse(calls=[call("get_my_collection", limit=100)]))
    await say(cog, ALICE, "list all my cards")
    assert len(gemini.requests) == GEMMA_PROFILE.tool_rounds == 3
    configs = [config for _, _, config in gemini.requests]
    assert configs[0].tools and configs[-1].tools is None
    collection = configs[0].tools[0].function_declarations[0]
    assert "1-30, default 10" in collection.parameters_json_schema["properties"]["limit"]["description"]
    cog.cog_unload()


async def test_thinking_text_is_not_sent_back():
    gemini = install_gemini(
        lambda model, contents, config, n: FakeResponse(calls=[call("get_my_balance")], thoughts=["hmm " * 300])
        if n == 1
        else FakeResponse(text="done")
    )
    await run_chat(api_key="k", models=["m"], system_prompt="", history=_hi(), discord_id=1)
    model_turn = gemini.requests[1][1][-2]
    assert [p.function_call.name for p in model_turn.parts] == ["get_my_balance"]
    assert not any(p.thought for p in model_turn.parts)


def test_history_is_cut_to_its_token_budget_from_the_oldest_end():
    def msg(role, words):
        return types.Content(role=role, parts=[types.Part.from_text(text="word " * words)])

    history = [msg("user", 100), msg("model", 100), msg("user", 100), msg("model", 100), msg("user", 10)]
    kept = _fit_history(history, contents_tokens(history[-3:]))
    assert kept == history[-3:]
    # A window that would open on a reply drops it.
    kept = _fit_history(history, contents_tokens(history[-2:]))
    assert kept == history[-1:]
    assert _fit_history(history, 0) == []


async def test_gemma_sends_only_as_much_history_as_its_budget():
    cog = await make_cog(profile="gemma", max_history=60)
    for i in range(20):
        await ChatMessage.objects.acreate(channel_id=FakeChannel().id, role="user", content=f"u{i}: " + "blah " * 80)
        await ChatMessage.objects.acreate(channel_id=FakeChannel().id, role="assistant", content="sure " * 80)
    gemini = replies()
    await say(cog, ALICE, "and now?")
    sent = gemini.requests[0][1]
    assert sent[-1].parts[0].text == "alice: and now?"
    assert 2 < len(sent) < 40
    assert contents_tokens(sent) <= GEMMA_PROFILE.history_tokens
    assert sent[0].role == "user"
    cog.cog_unload()


# ---------------- waiting-list door ----------------


async def test_the_door_turns_people_away_when_the_wait_is_too_long():
    cog = await make_cog(user_cooldown_seconds=10, max_wait_seconds=60)
    gate = asyncio.Event()

    async def slow(model, contents, config, n):
        if n == 1:
            await gate.wait()
        return FakeResponse(text="ok")

    install_gemini(slow)
    cog.stats("google").seconds = 100  # turns are taking 100 s each
    first = asyncio.create_task(say(cog, ALICE, "hi"))
    await _wait_until(lambda: cog.queue("google").turns_ahead == 1)

    bob = await say(cog, BOB, "me too")
    assert bob.reactions == [COOLDOWN_REACTION]
    interaction = FakeInteraction(CAROL)
    await cog.chat.callback(cog, interaction, "and me")
    assert interaction.log == [("response", {"content": TOO_BUSY_REPLY, "ephemeral": True})]
    # Turned away, not throttled: they may try again as soon as the line is shorter.
    assert cog.cooldown.retry_after(BOB.id) == 0 and cog.cooldown.retry_after(CAROL.id) == 0

    gate.set()
    await first
    cog.cog_unload()


async def test_the_door_can_be_turned_off():
    cog = await make_cog(max_wait_seconds=0)
    gate = asyncio.Event()

    async def slow(model, contents, config, n):
        if n == 1:
            await gate.wait()
        return FakeResponse(text="ok")

    gemini = install_gemini(slow)
    cog.stats("google").seconds = 1_000
    first = asyncio.create_task(say(cog, ALICE, "hi"))
    await _wait_until(lambda: cog.queue("google").turns_ahead == 1)
    second = asyncio.create_task(say(cog, BOB, "me too"))
    await _wait_until(lambda: cog.queue("google").turns_ahead == 2)
    gate.set()
    await asyncio.gather(first, second)
    assert len(gemini.requests) == 2
    cog.cog_unload()


async def test_turns_teach_the_door_how_long_they_take():
    cog = await make_cog()
    replies()
    before = cog.stats("google").requests
    await say(cog, ALICE, "hi")
    assert cog.stats("google").requests != before  # one request, against a prior of 1.5
    cog.cog_unload()


# ---------------- usage ----------------


async def test_reported_tokens_are_recorded_and_correct_the_estimate():
    cog = await make_cog()
    install_gemini(lambda *a: FakeResponse(text="hi", usage=(1_234, 56)))
    await say(cog, ALICE, "hello")
    row = await DailyUsage.objects.aget(date=quota_day(), model="primary")
    assert (row.requests, row.input_tokens, row.output_tokens) == (1, 1_234, 56)
    assert cog.estimator.factor("primary") != 1.0
    cog.cog_unload()


async def test_a_per_minute_429_benches_the_model_for_a_while():
    cog = await make_cog()
    gemini = install_gemini(lambda model, *a: err429(per_day=False) if model == "primary" else FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    assert gemini.models == ["primary", "fallback"]
    assert cog.queue("google").limiters.get("primary").wait_time() > 5
    # The next turn starts on the fallback instead of collecting another 429.
    await say(cog, BOB, "hi")
    assert gemini.models[2:] == ["fallback"]
    cog.cog_unload()


# ---------------- 1.6.1: set-aside after server errors, Gemma's minimal thinking ----------------


async def test_a_server_error_sets_the_model_aside_without_making_anyone_wait():
    cog = await make_cog()
    gemini = install_gemini(lambda model, *a: api_error(503) if model == "primary" else FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    assert gemini.models == ["primary", "fallback"]
    primary = cog.queue("google").limiters.get("primary")
    assert primary.is_aside and primary.wait_time() == 0
    # The next turn starts on the fallback instead of waiting on a model that is having a bad minute.
    await say(cog, BOB, "hi")
    assert gemini.models[2:] == ["fallback"]
    cog.cog_unload()


async def test_a_timeout_sets_the_model_aside():
    cog = await make_cog()
    gemini = install_gemini(lambda model, *a: asyncio.TimeoutError() if model == "primary" else FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    assert gemini.models == ["primary", "fallback"]
    assert cog.queue("google").limiters.get("primary").is_aside
    await say(cog, BOB, "hi")
    assert gemini.models[2:] == ["fallback"]
    cog.cog_unload()


async def test_a_model_set_aside_is_still_tried_when_it_is_the_only_one_left():
    cog = await make_cog(fallback_models="")
    gemini = install_gemini(lambda model, contents, config, n: api_error(503) if n == 1 else FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    message = await say(cog, BOB, "hi again")
    assert gemini.models == ["primary", "primary"]
    assert "ok" in message.channel.texts[-1]
    cog.cog_unload()


def test_the_set_aside_wears_off():
    limiters = ModelLimiters(60_000)
    limiters.get("a").set_aside(-1)
    assert not limiters.get("a").is_aside
    limiters.get("a").set_aside(60)
    assert limiters.order(["a", "b"]) == ["b", "a"]


async def test_gemma_requests_think_at_the_minimal_level_and_others_do_not():
    two_rounds = dataclasses.replace(GEMMA_PROFILE, tool_rounds=2)
    gemini = install_gemini(
        lambda model, contents, config, n: FakeResponse(calls=[call("get_my_balance")])
        if n == 1
        else FakeResponse(text="done")
    )
    gemma = "gemma-4-31b-it"
    await run_chat(api_key="k", models=[gemma], system_prompt="", history=_hi(), discord_id=1, profile=two_rounds)
    configs = [config for _, _, config in gemini.requests]
    assert len(configs) == 2 and configs[-1].tools is None
    # Every request, the last one without tools included.
    assert all(c.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL for c in configs)

    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await run_chat(api_key="k", models=[FLASH_LITE[0]], system_prompt="", history=_hi(), discord_id=1)
    assert gemini.requests[0][2].thinking_config is None


async def test_a_model_that_refuses_the_thinking_level_is_asked_again_without_it(monkeypatch):
    monkeypatch.setattr(client_mod, "_THINKING_REFUSED", set())
    gemini = install_gemini(
        lambda model, contents, config, n: api_error(400, "Thinking level is not supported for this model.")
        if config.thinking_config is not None
        else FakeResponse(text="ok")
    )
    gemma = "gemma-4-26b-a4b-it"
    reply, _ = await run_chat(api_key="k", models=[gemma], system_prompt="", history=_hi(), discord_id=1)
    assert reply == "ok"
    assert gemini.models == [gemma, gemma]
    assert gemini.requests[1][2].thinking_config is None
    # Remembered: the next turn doesn't spend a request finding out again.
    await run_chat(api_key="k", models=[gemma], system_prompt="", history=_hi(), discord_id=1)
    assert len(gemini.requests) == 3 and gemini.requests[2][2].thinking_config is None


def test_gemma_gives_each_request_forty_five_seconds():
    assert GEMMA_PROFILE.request_timeout == 45
    assert GEMMA_PROFILE.job_timeout == 300
