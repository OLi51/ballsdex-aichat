"""
1.9.0, from the first tests on a live bot: say which model answered, back off a model that keeps
failing, stop a local model's hidden reasoning, and give the model the facts it was making up.
"""

import logging
import time

import discord
import pytest
from discord import app_commands
from fakes import (
    DecisionServer,
    FakeChannel,
    FakeResponse,
    FakeUser,
    JsonServer,
    api_error,
    call,
    completion,
    decision,
    install_gemini,
    make_cog,
    say,
)
from google.genai import types

import aichat.ext.client as client_mod
import aichat.ext.decide as decide_mod
from aichat.ext.client import ChainFailedError, TurnUsage, run_chat
from aichat.overrides import BACKOFF_SECONDS as SET_ASIDE_STEPS
from aichat.ext.cog import _command_rows
from aichat.ext.gemini_queue import ModelLimiters
from aichat.ext.local import is_own_server
from aichat.ext.tools import ToolContext, list_bot_commands
from aichat.models import ChatMessage

ALICE = FakeUser(1, "alice")
LOGGER = "ballsdex.packages.aichat"


def _hi():
    return [types.UserContent(parts=[types.Part.from_text(text="alice: hi")])]


def _turn_lines(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("Turn for ")]


@pytest.fixture
def servers():
    started = []

    def start(script):
        server = JsonServer(script if callable(script) else lambda n, body: script)
        started.append(server)
        return server

    yield start
    for server in started:
        server.close()


@pytest.fixture
def fake_lookups(monkeypatch):
    async def fake_dispatch(name, args, ctx):
        return {"total": 1, "results": [{"name": "France", "count": 1}]}

    monkeypatch.setattr(client_mod, "dispatch", fake_dispatch)


# ---------------- the turn's log line, and the model on its reply ----------------


async def test_a_turn_logs_who_answered_who_failed_and_what_it_cost(caplog, fake_lookups):
    cog = await make_cog()

    def script(model, contents, config, n):
        if model == "primary":
            return api_error(503)
        if n == 2:
            return FakeResponse(calls=[call("get_my_collection")], usage=(100, 7))
        return FakeResponse(text="You have France.", usage=(150, 9))

    install_gemini(script)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await say(cog, ALICE, "what do I have?")

    [line] = _turn_lines(caplog)
    text = line.getMessage()
    assert line.levelno == logging.INFO
    assert text.startswith("Turn for alice (google) done in ")
    assert (
        "answered by fallback (after primary 503); 3 requests, lookups get_my_collection, 250 in / 16 out tokens"
        in text
    )
    reply = await ChatMessage.objects.aget(role=ChatMessage.Role.ASSISTANT)
    question = await ChatMessage.objects.aget(role=ChatMessage.Role.USER)
    assert (reply.model, question.model) == ("fallback", "")
    cog.cog_unload()


async def test_a_turn_nobody_answers_is_logged_with_every_failure(caplog):
    cog = await make_cog()
    install_gemini(lambda *a: api_error(503))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await say(cog, ALICE, "hello?")
    [line] = _turn_lines(caplog)
    assert line.levelno == logging.WARNING
    assert "failed (ChainFailedError)" in line.getMessage()
    assert "not answered (primary 503, fallback 503); 2 requests, lookups none" in line.getMessage()
    cog.cog_unload()


async def test_a_search_attempt_is_named_as_one():
    install_gemini(
        lambda model, contents, config, n: api_error(400, "search is not available")
        if any(t.google_search is not None for t in config.tools or [])
        else FakeResponse(text="ok")
    )
    usage = TurnUsage()
    model = "gemini-2.5-flash"
    await run_chat(
        api_key="k", models=[model], system_prompt="", history=_hi(), discord_id=1, allow_web_search=True, usage=usage
    )
    assert usage.failed == [(f"{model} +search", "400")]
    assert usage.answered_by == model


async def test_an_empty_reply_is_asked_again_once(caplog):
    cog = await make_cog()
    replies = iter([FakeResponse(text=None), FakeResponse(text="You have 0 carrots.")])
    gemini = install_gemini(lambda *a: next(replies))
    channel = FakeChannel()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await say(cog, ALICE, "i mean currency", channel)
    assert channel.texts == ["You have 0 carrots."]
    assert len(gemini.requests) == 2
    [line] = _turn_lines(caplog)
    assert "done in" in line.getMessage()
    assert "2 requests (1 came back empty)" in line.getMessage()
    cog.cog_unload()


async def test_a_model_that_keeps_replying_empty_is_asked_again_only_once():
    gemini = install_gemini(lambda *a: FakeResponse(text=None))
    usage = TurnUsage()
    reply = await run_chat(api_key="k", models=["primary"], system_prompt="", history=_hi(), discord_id=1, usage=usage)
    assert reply[0] == client_mod.FALLBACK_REPLY
    assert len(gemini.requests) == 2
    assert usage.empty == 2


async def test_automatic_function_calling_is_off():
    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await run_chat(api_key="k", models=["primary"], system_prompt="", history=_hi(), discord_id=1)
    assert gemini.requests[0][2].automatic_function_calling.disable is True


# ---------------- a model that keeps failing is set aside for longer ----------------


async def test_each_failure_in_a_row_sets_the_model_aside_for_longer_until_it_answers():
    limiters = ModelLimiters(60_000)
    limiter = limiters.get("a")
    install_gemini(lambda *a: api_error(503))
    for expected in (*SET_ASIDE_STEPS, SET_ASIDE_STEPS[-1]):
        with pytest.raises(ChainFailedError):
            await run_chat(api_key="k", models=["a"], system_prompt="", history=_hi(), discord_id=1, limiters=limiters)
        left = limiter._aside_until - time.monotonic()
        assert expected - 5 < left <= expected + 1e-6  # monotonic() differences round either way

    install_gemini(lambda *a: FakeResponse(text="back"))
    await run_chat(api_key="k", models=["a"], system_prompt="", history=_hi(), discord_id=1, limiters=limiters)
    assert limiter.strikes == 0

    install_gemini(lambda *a: api_error(503))
    with pytest.raises(ChainFailedError):
        await run_chat(api_key="k", models=["a"], system_prompt="", history=_hi(), discord_id=1, limiters=limiters)
    assert limiter._aside_until - time.monotonic() <= SET_ASIDE_STEPS[0]


# ---------------- the local model: no hidden reasoning, loaded at start ----------------


def _local(server, model="gemma4:e4b", **extra):
    return dict(local_mode="first", local_base_url=f"{server.url}/v1", local_model=model, **extra)


async def test_a_local_gemma_4_is_asked_not_to_reason_and_others_are_left_alone(servers):
    server = servers(completion("hi"))
    cog = await make_cog(api_key="", **_local(server))
    await say(cog, ALICE, "hello")
    assert server.bodies[0]["reasoning_effort"] == "none"
    cog.cog_unload()

    server = servers(completion("hi"))
    cog = await make_cog(api_key="", **_local(server, model="qwen3:8b"))
    await say(cog, ALICE, "hello")
    assert "reasoning_effort" not in server.bodies[0]
    cog.cog_unload()


async def test_a_server_that_refuses_reasoning_effort_is_asked_without_it(servers, monkeypatch):
    monkeypatch.setattr(client_mod, "_THINKING_REFUSED", set())
    server = servers(
        lambda n, body: (400, {"error": {"message": "unknown parameter: reasoning_effort"}})
        if "reasoning_effort" in body
        else completion("hi")
    )
    cog = await make_cog(api_key="", **_local(server))
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    await say(cog, ALICE, "again", channel)
    assert channel.texts == ["hi", "hi"]
    # Asked once with it, then never again.
    assert ["reasoning_effort" in body for body in server.bodies] == [True, False, False]
    cog.cog_unload()


def test_only_a_server_on_this_machine_or_network_counts_as_ones_own():
    for url in (
        "http://localhost:11434/v1",
        "http://127.0.0.1:1234/v1",
        "http://host.docker.internal:11434/v1",
        "http://ollama:11434",
        "http://192.168.1.20:11434/v1",
        "http://gpu-box.local:8000/v1",
    ):
        assert is_own_server(url), url
    for url in ("https://openrouter.ai/api/v1", "https://zenmux.ai/api/v1", "http://8.8.8.8/v1", ""):
        assert not is_own_server(url), url


async def test_a_local_model_on_this_machine_is_loaded_when_the_cog_loads(servers, caplog):
    server = servers(completion("H"))
    cog = await make_cog(api_key="", **_local(server))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await cog.cog_load()
        await cog._warm_task
    [body] = server.bodies
    assert body["max_tokens"] == 1 and body["model"] == "gemma4:e4b"
    assert any("is loaded and ready" in r.getMessage() for r in caplog.records)
    cog.cog_unload()


async def test_no_warm_up_for_a_hosted_gateway_or_when_local_is_off():
    cog = await make_cog(local_mode="first", local_base_url="https://openrouter.ai/api/v1", local_model="x")
    await cog.cog_load()
    assert cog._warm_task is None
    cog.cog_unload()
    cog = await make_cog(local_mode="off", local_base_url="http://localhost:1/v1", local_model="x")
    await cog.cog_load()
    assert cog._warm_task is None
    cog.cog_unload()


async def test_a_failed_warm_up_is_only_noted(servers, caplog):
    server = servers((500, {"error": {"message": "model not found"}}))
    cog = await make_cog(api_key="", **_local(server))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await cog.cog_load()
        await cog._warm_task
    notes = [r for r in caplog.records if "Couldn't warm up" in r.getMessage()]
    assert notes and notes[0].levelno == logging.INFO
    cog.cog_unload()


# ---------------- what the model is told ----------------


async def test_the_owners_facts_go_in_the_system_prompt():
    cog = await make_cog(facts="Coins come from /daily. Catching pays nothing.")
    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await say(cog, ALICE, "how do I get coins?")
    prompt = gemini.requests[0][2].system_instruction
    assert "Facts about this bot and server" in prompt
    assert prompt.index("Coins come from /daily. Catching pays nothing.") < prompt.index("--- This turn ---")
    assert "Never make up how TestDex works" in prompt
    assert "Go by the owner's facts below and your lookups" in prompt
    assert "Join in with games" in prompt
    assert "use it now instead of saying you will" in prompt
    # The model answers in the chat's own language; nothing tells it which.
    assert "in the language" not in prompt
    cog.cog_unload()

    cog = await make_cog()
    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await say(cog, ALICE, "hello")
    prompt = gemini.requests[0][2].system_instruction
    assert "Facts about this bot" not in prompt
    assert "Go by your lookups;" in prompt
    cog.cog_unload()


# ---------------- the bot's own commands ----------------


async def _callback(interaction: discord.Interaction):
    pass


def _command(name, description):
    return app_commands.Command(name=name, description=description, callback=_callback)


class FakeTree:
    def __init__(self, commands):
        self.commands = commands

    def get_commands(self, *, guild=None, type=None):
        return list(self.commands)


def _tree():
    melodies = app_commands.Group(name="melodies", description="Your melodies")
    melodies.add_command(_command("list", "List your melodies"))
    melodies.add_command(_command("give", "Give a melody to someone"))
    admin = app_commands.Group(
        name="admin", description="Staff tools", default_permissions=discord.Permissions(administrator=True)
    )
    admin.add_command(_command("spawn", "Spawn a melody"))
    hidden = _command("purge", "Delete everything")
    hidden.default_permissions = discord.Permissions(manage_guild=True)
    return FakeTree([melodies, admin, hidden, _command("daily", "Claim your daily coins")])


def _bot(tree):
    return type("Bot", (), {"tree": tree})()


async def test_the_command_list_leaves_out_staff_commands():
    assert await _command_rows(_bot(_tree())) == [
        {"command": "/daily", "description": "Claim your daily coins"},
        {"command": "/melodies give", "description": "Give a melody to someone"},
        {"command": "/melodies list", "description": "List your melodies"},
    ]
    assert await _command_rows(object()) == []


class Renamer(app_commands.Translator):
    """Ballsdex-style: renames the collectible wherever a member would see it."""

    async def translate(self, string, locale, context):
        return string.message.replace("countryball", "melody")


async def test_the_command_list_is_shown_as_members_see_it_first_sentence_only():
    tree = FakeTree([_command("info", "Show a countryball's stats. Rarity, attack and health too.")])
    tree.translator = Renamer()
    assert await _command_rows(_bot(tree)) == [{"command": "/info", "description": "Show a melody's stats."}]


async def test_a_long_command_list_comes_as_names_only():
    rows = [{"command": f"/c{i:02}", "description": "Does a thing"} for i in range(30)]
    ctx = ToolContext(discord_id=1, commands=rows)
    result = await list_bot_commands(ctx)
    assert result["results"][:2] == ["/c00", "/c01"] and result["count"] == 30
    assert "Search with a word" in result["note"]
    result = await list_bot_commands(ctx, search="c01")
    assert result == {"results": ["/c01: Does a thing"], "count": 1}


async def test_the_model_can_look_up_the_bots_commands():
    cog = await make_cog()
    cog.bot.tree = _tree()
    gemini = install_gemini(
        lambda model, contents, config, n: FakeResponse(calls=[call("list_bot_commands", search="coins")])
        if n == 1
        else FakeResponse(text="Use /daily.")
    )
    channel = FakeChannel()
    await say(cog, ALICE, "how do I earn coins?", channel)

    offered = {d.name for d in gemini.requests[0][2].tools[0].function_declarations}
    assert "list_bot_commands" in offered
    result = gemini.requests[1][1][-1].parts[0].function_response.response
    assert result == {"results": ["/daily: Claim your daily coins"], "count": 1}
    assert channel.texts == ["Use /daily."]
    cog.cog_unload()


async def test_a_search_that_finds_nothing_gets_the_whole_list():
    cog = await make_cog()
    cog.bot.tree = _tree()
    gemini = install_gemini(
        lambda model, contents, config, n: FakeResponse(calls=[call("list_bot_commands", search="quests")])
        if n == 1
        else FakeResponse(text="No quests here.")
    )
    await say(cog, ALICE, "where are the quests?")
    assert gemini.requests[1][1][-1].parts[0].function_response.response["count"] == 3
    cog.cog_unload()


async def test_decision_can_plan_the_command_list(monkeypatch, caplog):
    decisions = DecisionServer(lambda n, body: decision("commands"))
    monkeypatch.setattr(decide_mod, "BASE_URL", decisions.url)
    try:
        cog = await make_cog(decide_lookups=True)
        cog.bot.tree = _tree()
        gemini = install_gemini(lambda *a: FakeResponse(text="Use /daily."))
        with caplog.at_level(logging.INFO, logger=LOGGER):
            await say(cog, ALICE, "how do I get coins?")
        assert "commands" in decisions.bodies[0]["questions"]["lookup"]["criteria"]
        # Looked up before the first request, so that one request answers.
        assert len(gemini.requests) == 1
        note = gemini.requests[0][1][-1].parts[-1].text
        assert "/daily" in note
        [line] = _turn_lines(caplog)
        assert "lookups list_bot_commands (planned)" in line.getMessage()
        assert "plan: commands at 0.95" in line.getMessage()
        cog.cog_unload()
    finally:
        decisions.close()
