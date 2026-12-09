"""2.0.0: Advanced's room to fiddle. Every built-in number and text can be changed, and counts from the next turn."""

import re
import time
from types import SimpleNamespace

import pytest
from fakes import FakeChannel, FakeResponse, FakeUser, api_error, call, install_gemini, lane_profile_of, make_cog, say
from google.genai import types

from aichat import overrides
from aichat.ext.client import ChainFailedError, run_chat, thinking_config
from aichat.ext.gemini_queue import ModelLimiters
from aichat.ext.tools import build_tools, outside_url
from aichat.models import AIChatSettings

ALICE = FakeUser(1, "alice")


def _hi():
    return [types.Content(role="user", parts=[types.Part.from_text(text="hi")])]


async def _set(**changed):
    await AIChatSettings.objects.aupdate(overrides=changed)


# ---------------- reading the owner's values ----------------


def test_a_value_that_cant_be_read_gives_the_default():
    config = SimpleNamespace(overrides={"fit_margin": "lots", "turn_days": 0, "history_percent": "30"})
    assert overrides.get(config, "fit_margin") == 200
    assert overrides.get(config, "turn_days") == 30  # under its minimum
    assert overrides.get(config, "history_percent") == 30.0
    assert overrides.get(SimpleNamespace(overrides={"empty_reply_retry": "off"}), "empty_reply_retry") is False


def test_every_item_reads_its_own_default():
    for name, knob in overrides.KNOBS.items():
        assert overrides.read(name, knob.default) == knob.default, name
        assert knob.group in overrides.GROUPS, name


def test_outside_lookups_keep_their_host_and_name_what_they_fill():
    good = {"name": "weather", "description": "Weather.", "url": "https://x.test/w?c={city}", "params": {"city": "C"}}
    assert overrides.read("outside_lookups", [good]) == [good]
    for bad, why in (
        ({**good, "url": "https://{city}.test/w"}, "host is fixed"),
        ({**good, "url": "https://x.test/{town}"}, "town"),
        ({**good, "name": "get_my_balance"}, "taken"),
        ({**good, "url": "ftp://x.test/"}, "http"),
        ({**good, "description": " "}, "description"),
        ({**good, "keep": 5}, "keep"),
    ):
        with pytest.raises(overrides.Invalid, match=why):
            overrides.read("outside_lookups", [bad])
    with pytest.raises(overrides.Invalid, match="taken"):
        overrides.read("outside_lookups", [good, good])


def test_a_parameter_is_encoded_so_it_stays_one_parameter():
    url = outside_url("https://x.test/w/{city}?d={day}", {"city": "../admin?x=1", "day": "a&b"}, {"city": "", "day": ""})
    assert url == "https://x.test/w/..%2Fadmin%3Fx%3D1?d=a%26b"


# ---------------- the instructions ----------------


async def test_a_changed_block_reaches_the_prompt_and_an_empty_one_is_left_out():
    cog = await make_cog()
    await _set(**{"prompt.join_in": "", "prompt.identity": "I am {bot_name}'s pal.", "prompt.order": "this_turn; identity"})
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    prompt = gemini.requests[0][2].system_instruction
    assert prompt.startswith("--- This turn ---\nYou are replying to alice")
    assert prompt.endswith("'s pal.") and "{bot_name}" not in prompt
    assert "Join in" not in prompt and "personality" not in prompt
    cog.cog_unload()


async def test_the_default_prompt_is_unchanged_in_order():
    cog = await make_cog()
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    prompt = gemini.requests[0][2].system_instruction
    starts = [prompt.index(text) for text in ("You are the companion AI", "Join in with games", "--- Your personality",
                                              "--- This turn ---")]
    assert starts == sorted(starts)
    cog.cog_unload()


# ---------------- the tools ----------------


def test_a_tools_description_can_be_changed_and_an_empty_one_keeps_the_default():
    overrides.use(SimpleNamespace(overrides={"tool.get_my_collection": "Mine.", "tool.get_my_instances": " "}))
    decls, _ = build_tools(False, False)
    described = {d.name: d.description for d in decls}
    assert described["get_my_collection"] == "Mine."
    assert described["get_my_instances"] == overrides.TOOL_DESCRIPTIONS["get_my_instances"]

    overrides.use(SimpleNamespace(overrides={"tool_short.get_my_collection": "Short."}))
    decls, _ = build_tools(False, False, small=True, question="my collection")
    assert {d.name: d.description for d in decls}["get_my_collection"] == "Short."


def test_the_facts_lookup_fills_in_its_titles():
    overrides.use(SimpleNamespace(overrides={"tool.look_up_facts": "Notes: {titles}."}))
    decls, _ = build_tools(False, False, fact_titles=("Rules", "Coins"))
    assert {d.name: d.description for d in decls}["look_up_facts"] == "Notes: Rules; Coins."


# ---------------- requests, back-off and thinking ----------------


async def test_the_limits_tabs_back_off_sets_a_failing_model_aside():
    overrides.use(SimpleNamespace(backoff_minutes="2;3", overrides={}))
    limiters = ModelLimiters(60_000)
    limiter = limiters.get("a")
    install_gemini(lambda *a: api_error(503))
    for expected in (120, 180, 180):
        with pytest.raises(ChainFailedError):
            await run_chat(api_key="k", models=["a"], system_prompt="", history=_hi(), discord_id=1, limiters=limiters)
        left = limiter._aside_until - time.monotonic()
        assert expected - 5 < left <= expected


async def test_no_second_ask_after_an_empty_reply_when_switched_off():
    overrides.use(SimpleNamespace(overrides={"empty_reply_retry": False}))
    gemini = install_gemini(lambda *a: FakeResponse(text=""))
    await run_chat(api_key="k", models=["a"], system_prompt="", history=_hi(), discord_id=1)
    assert len(gemini.requests) == 1


def test_the_reply_share_sets_a_local_requests_cap():
    local = dict(api_key="", local_mode="first", local_base_url="http://localhost:11434/v1", local_model="m",
                 local_context_tokens=8192)
    assert lane_profile_of(**local).request_token_cap == 8192 - 8192 // 4
    overrides.use(SimpleNamespace(overrides={"reply_share_percent": 50}))
    assert lane_profile_of(**local).request_token_cap == 4096


def test_thinking_levels_by_model():
    assert thinking_config("gemma-4-26b-a4b-it").thinking_level == types.ThinkingLevel.MINIMAL
    overrides.use(SimpleNamespace(overrides={"thinking_levels": {"^qwen": "high"}}))
    assert thinking_config("ollama:qwen3:8b").thinking_level == types.ThinkingLevel.HIGH
    assert thinking_config("gemma-4-26b-a4b-it") is None


# ---------------- outside lookups ----------------


async def test_an_outside_lookup_is_read_with_the_models_value(servers):
    server = servers(lambda method, path, query, *rest: {"city": query.get("city"), "temp": 21})
    cog = await make_cog()
    lookup = {"name": "weather", "description": "Today's weather in a city.", "url": server.url + "/w?city={city}",
              "params": {"city": "The city."}, "keep": 100}
    await _set(outside_lookups=[lookup])

    def script(model, contents, config, n):
        if n == 1:
            return FakeResponse(calls=[call("weather", city="Új Pest&x=1")])
        return FakeResponse(text="It's 21 degrees.")

    gemini = install_gemini(script)
    await say(cog, ALICE, "what's the weather?")
    names = [d.name for d in gemini.requests[0][2].tools[0].function_declarations]
    assert "weather" in names
    assert server.requests[0][:3] == ("GET", "/w", {"city": "Új Pest&x=1"})
    response = gemini.requests[1][1][-1].parts[0].function_response.response
    assert response == {"answer": '{"city":"Új Pest&x=1","temp":21}'}
    cog.cog_unload()


async def test_an_outside_lookups_answer_is_cut_and_a_redirect_is_not_followed(servers):
    server = servers(lambda method, path, *rest: b"x" * 500 if path == "/long" else (302, b""))
    from aichat.ext.tools import look_up_outside

    item = {"name": "long", "url": server.url + "/long", "params": {}, "timeout": 5, "keep": 100}
    assert await look_up_outside(item, {}) == {"answer": "x" * 100, "cut": True}
    moved = {**item, "name": "moved", "url": server.url + "/moved"}
    assert await look_up_outside(moved, {}) == {"error": "moved answered 302."}


# ---------------- the debug footer ----------------


async def test_the_debug_footer_says_who_answered_in_listed_channels_only():
    cog = await make_cog()
    install_gemini(lambda *a: FakeResponse(text="hello"))
    await _set(debug_footer_channels="5; 6")
    elsewhere = FakeChannel()
    await say(cog, ALICE, "hi", channel=elsewhere)
    assert elsewhere.sent[0][0] == "hello"

    await _set(debug_footer_channels=f"5; {FakeChannel().id}")
    listed = FakeChannel()
    await say(cog, FakeUser(2, "bob"), "hi", channel=listed)
    assert re.fullmatch(r"hello\n-# primary · \d+\.\d s", listed.sent[0][0])
    cog.cog_unload()
