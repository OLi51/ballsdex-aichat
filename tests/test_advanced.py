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
from aichat.ext.tools import build_tools, look_up_outside, outside_body, outside_url
from aichat.models import AIChatSettings, DailyUsage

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


def test_a_post_lookup_reads_only_from_a_fixed_url_with_a_daily_cap():
    good = {"name": "stock", "description": "Stock.", "url": "https://x.test/q", "method": "POST", "reads_only": True,
            "params": {"item": "The item."}, "body": {"query": {"item": "{item}"}}}
    assert overrides.read("outside_lookups", [good]) == [good]
    for bad, why in (
        ({k: v for k, v in good.items() if k != "reads_only"}, "reads_only"),
        ({**good, "reads_only": "yes"}, "reads_only"),
        ({**good, "url": "https://x.test/q/{item}"}, "fixed"),
        ({**good, "body": {"q": "{other}"}}, "body uses other"),
        ({**good, "body": "item={item}"}, "object or list"),
        ({**good, "method": "DELETE"}, "PATCH"),
        ({**good, "method": "GET", "body": None}, "no body"),
        ({**good, "method": "GET", "body": None, "reads_only": False} | {"body": None}, "no body"),
        ({**good, "who": "admins"}, "who should be"),
        ({**good, "per_person": -1}, "per_person"),
        ({**good, "per_day": 0}, "per_day"),
        ({**good, "headers": {"X-Key": "a\nb"}}, "headers"),
        ({**good, "perday": 5}, "perday isn't"),
        ({k: v for k, v in good.items() if k not in ("method", "reads_only")}, "no body"),
        ({k: v for k, v in good.items() if k not in ("method", "body")} | {"reads_only": False}, "not GET"),
    ):
        with pytest.raises(overrides.Invalid, match=why):
            overrides.read("outside_lookups", [bad])
    assert overrides.outside_per_day(good) == 100
    assert overrides.outside_per_day({**good, "method": "GET"}) == 0
    edit = {**good, "method": "PUT", "reads_only": False}
    assert overrides.read("outside_lookups", [edit]) == [edit]
    assert (overrides.outside_per_day(edit), overrides.outside_per_person(edit), overrides.outside_who(edit)) == (
        20, 5, "managers")
    assert (overrides.outside_per_person(good), overrides.outside_who(good)) == (0, "everyone")


async def test_an_edit_endpoint_is_offered_only_while_its_danger_switch_is_on():
    lookup = {"name": "rename", "description": "Renames their team.", "url": "https://x.test/team",
              "method": "PATCH", "reads_only": False, "params": {"name": "The new name."}}
    read = {"name": "stock", "description": "Stock.", "url": "https://y.test/q", "method": "POST",
            "reads_only": True, "params": {"item": "The item."}}
    assert overrides.KNOBS["edit_endpoints"].danger and overrides.KNOBS["outside_lookups"].danger
    overrides.use(SimpleNamespace(overrides={"outside_lookups": [lookup, read]}))
    assert [item["name"] for item in overrides.outside_lookups()] == ["stock"]
    overrides.use(SimpleNamespace(overrides={"outside_lookups": [lookup, read], "edit_endpoints": True}))
    names = lambda can_manage: {d.name for d in build_tools(False, False, can_manage=can_manage)[0]}  # noqa: E731
    assert "rename" in names(True) and "rename" not in names(False) and "stock" in names(False)
    described = {d.name: d.description for d in build_tools(False, False, can_manage=True)[0]}
    assert described["rename"] == "This changes something; it isn't a lookup. Use it only when the person asks " \
        "for exactly this, and say what was done. Renames their team."
    assert described["stock"] == "Stock."


def test_a_post_bodys_values_stay_strings():
    body = outside_body({"q": {"item": "{item}", "note": "about {item}"}, "n": 3}, {"item": '"}, "admin": true'},
                        {"item": ""})
    assert body == {"q": {"item": '"}, "admin": true', "note": 'about "}, "admin": true'}, "n": 3}
    assert outside_body(None, {"item": 5, "other": "x"}, {"item": ""}) == {"item": "5"}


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
        assert expected - 5 < left <= expected + 1e-6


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


async def test_a_post_lookup_sends_its_body_and_headers_logs_each_call_and_stops_at_its_cap(
    servers, monkeypatch, caplog
):
    server = servers(lambda method, path, query, body, headers: {"method": method, "got": body,
                                                                 "key": headers.get("x-key")})
    monkeypatch.setenv("STOCK_KEY", "s3cret")
    item = {"name": "stock", "url": server.url + "/q", "method": "POST", "reads_only": True, "per_day": 2,
            "params": {"item": "The item."}, "body": {"query": {"item": "{item}"}},
            "headers": {"X-Key": "env:STOCK_KEY"}, "timeout": 5, "keep": 500}
    caplog.set_level("INFO", logger="ballsdex.packages.aichat")
    first = await look_up_outside(item, {"item": "rope"})
    assert first == {"answer": '{"method":"POST","got":{"query":{"item":"rope"}},"key":"s3cret"}'}
    assert server.requests[0][:2] == ("POST", "/q")
    assert any("Outside lookup stock: POST 127.0.0.1" in r.getMessage() and "item='rope'" in r.getMessage()
               for r in caplog.records)
    assert not any("s3cret" in r.getMessage() for r in caplog.records)
    await look_up_outside(item, {"item": "nail"})
    used_up = await look_up_outside(item, {"item": "glue"})
    assert used_up == {"error": "stock has been used 2 times today, as many as it may be."}
    assert len(server.requests) == 2
    assert await DailyUsage.objects.filter(model="outside:stock").values_list("requests", flat=True).aget() == 2


async def test_an_edit_endpoint_counts_each_person_and_is_logged_as_a_warning(servers, caplog):
    server = servers(lambda method, path, query, body, *rest: {"renamed": body["name"]})
    item = {"name": "rename", "description": "Renames.", "url": server.url + "/team", "method": "PATCH",
            "reads_only": False,
            "params": {"name": "The new name."}}
    overrides.use(SimpleNamespace(overrides={"outside_lookups": [item], "edit_endpoints": True}))
    (ready,) = overrides.outside_lookups()
    caplog.set_level("INFO", logger="ballsdex.packages.aichat")
    for n in range(5):
        assert await look_up_outside(ready, {"name": f"t{n}"}, 1) == {"answer": f'{{"renamed":"t{n}"}}'}
    assert await look_up_outside(ready, {"name": "t5"}, 1) == {
        "error": "They have used rename 5 times today, as many as one person may."}
    assert await look_up_outside(ready, {"name": "b"}, 2) == {"answer": '{"renamed":"b"}'}
    assert len(server.requests) == 6 and server.requests[0][:2] == ("PATCH", "/team")
    warned = [r for r in caplog.records if r.levelname == "WARNING" and "Edit endpoint rename: PATCH" in r.getMessage()]
    assert len(warned) == 6 and "asked by <@1>" in warned[0].getMessage()


async def test_a_post_lookup_reaches_the_model_through_the_advanced_tab(servers):
    server = servers(lambda method, path, query, body, *rest: {"in_stock": body["item"] == "rope"})
    cog = await make_cog()
    lookup = {"name": "stock", "description": "Whether the shop has an item.", "url": server.url + "/q",
              "method": "POST", "reads_only": True, "params": {"item": "The item."}}
    await _set(outside_lookups=[lookup])

    def script(model, contents, config, n):
        if n == 1:
            return FakeResponse(calls=[call("stock", item="rope")])
        return FakeResponse(text="Yes, rope is in stock.")

    install_gemini(script)
    await say(cog, ALICE, "do you have rope?")
    assert server.requests[0][:4] == ("POST", "/q", {}, {"item": "rope"})
    cog.cog_unload()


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
