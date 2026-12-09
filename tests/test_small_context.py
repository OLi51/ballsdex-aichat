"""2.0.0, small-context mode: short declarations, only those the message seems to want."""

import pytest
from fakes import FakeUser, JsonServer, completion, lane_profile_of, make_cog, say

import aichat.ext.cog as cog_mod
from aichat.ext.tools import build_tools, choose_tools
from aichat.overrides import SHORT_DESCRIPTIONS
from aichat.models import AIChatSettings

ALICE = FakeUser(1, "alice")
ALL = [
    "get_my_collection",
    "get_my_instances",
    "list_bot_commands",
    "list_special_events",
    "get_ball_info",
    "search_collectibles",
    "get_ball_image",
]


@pytest.mark.parametrize(
    "question, wanted",
    [
        ("what's my rarest one?", {"get_my_collection", "get_my_instances", "get_ball_info", "search_collectibles"}),
        ("how do I trade?", {"list_bot_commands"}),
        ("is there an event on?", {"list_special_events"}),
        ("show me a picture of it", {"get_ball_image"}),
    ],
)
def test_the_lookups_follow_the_words_in_the_message(question, wanted):
    assert choose_tools(question, ALL) == wanted


def test_a_message_that_names_none_gets_them_all():
    assert choose_tools("hello there!", ALL) == set(ALL)
    assert choose_tools("szia, mi újság?", ALL) == set(ALL)


def test_the_owners_facts_always_go():
    assert choose_tools("how do I trade?", ALL + ["look_up_facts"]) == {"list_bot_commands", "look_up_facts"}


def test_small_declarations_are_short_and_dispatch_still_allows_all():
    full, allowed_full = build_tools(True, True, True, 10, 30, commands=True)
    small, allowed_small = build_tools(True, True, True, 10, 30, commands=True, small=True, question="how do I trade?")
    assert allowed_small == allowed_full
    [decl] = small
    assert decl.name == "list_bot_commands" and decl.description == SHORT_DESCRIPTIONS["list_bot_commands"]
    assert "description" not in decl.parameters_json_schema["properties"]["search"]
    everything, _ = build_tools(True, True, True, 10, 30, small=True, question="hi")
    assert len(everything) == len(full) - 1  # no commands here
    assert all(d.description == SHORT_DESCRIPTIONS[d.name] for d in everything)
    sort = next(d for d in everything if d.name == "get_my_collection").parameters_json_schema["properties"]["sort_by"]
    assert "enum" in sort and "description" not in sort


@pytest.mark.parametrize(
    "context, setting, small",
    [(4096, "auto", True), (8192, "auto", False), (4096, "off", False), (32768, "on", True)],
)
def test_auto_is_on_under_an_8k_context(context, setting, small):
    config = AIChatSettings(small_context=setting)
    profile = lane_profile_of(
        config, local_mode="first", local_base_url="http://localhost:11434/v1", local_model="m",
        local_context_tokens=context,
    )
    assert profile.small_context is small


def test_google_lanes_are_roomy_unless_switched_on():
    assert lane_profile_of(AIChatSettings(), profile="gemma", api_key="k").small_context is False
    assert lane_profile_of(AIChatSettings(), profile="gemini", api_key="k").small_context is False
    assert lane_profile_of(AIChatSettings(small_context="on"), profile="gemini", api_key="k").small_context is True


async def test_a_small_local_model_is_sent_the_short_list(monkeypatch):
    async def rows(bot):
        return [{"command": "/trade begin", "description": "Start a trade."}]

    monkeypatch.setattr(cog_mod, "_command_rows", rows)
    server = JsonServer(lambda n, body: completion("you can /trade"))
    try:
        cog = await make_cog(
            api_key="", local_mode="first", local_base_url=f"{server.url}/v1", local_model="gemma4:e4b",
            local_context_tokens=4096,
        )
        await say(cog, ALICE, "how do I trade?")
        [body] = server.bodies
        names = [t["function"]["name"] for t in body.get("tools", [])]
        assert names == ["list_bot_commands"]
        assert body["tools"][0]["function"]["description"] == SHORT_DESCRIPTIONS["list_bot_commands"]
        cog.cog_unload()
    finally:
        server.close()
