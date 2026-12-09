"""
1.7.0: Gemini Decision 1 picks the lookup before the chat model runs.

Decision requests go through the real google-genai client to a local server (fakes.DecisionServer),
so these tests see the request body the SDK actually sends and parse real JSON answers. The chat
model is the usual fake.
"""

import dataclasses

import pytest
from fakes import (
    DecisionServer,
    FakeResponse,
    FakeUser,
    decision,
    install_gemini,
    make_cog,
    quota_error,
    say,
)
from google.genai import types
from google.genai.decisions import ChoiceAnswer, NoulAnswer

import aichat.ext.client as client_mod
import aichat.ext.routing as routing
import aichat.ext.decide as decide_mod
from aichat.ext.decide import (
    CONFIDENT,
    DECISION_DAILY_STOP,
    DECISION_MODEL,
    conversation_text,
    read_plan,
)
from aichat.ext.profiles import GEMMA_PROFILE
from aichat.ext.quota import quota_day
from aichat.ext.tokens import LOOKUP_NOTE_PREFIX, request_tokens
from aichat.models import DailyUsage

ALICE_NAME = "alice"
ALICE = FakeUser(1, ALICE_NAME)
BOB = FakeUser(2, "bob")
ALL_QUESTIONS = {
    "lookup", "collection_order", "copies_order", "ordered", "named", "specials", "favorites", "everything"
}


@pytest.fixture
def server(monkeypatch):
    started = []

    def start(script):
        decisions = DecisionServer(script if callable(script) else lambda n, body: script)
        started.append(decisions)
        monkeypatch.setattr(decide_mod, "BASE_URL", decisions.url)
        return decisions

    yield start
    for decisions in started:
        decisions.close()


@pytest.fixture
def lookups(monkeypatch):
    """Records the lookups the client runs, and answers each with a small collection."""
    ran = []

    async def fake_dispatch(name, args, ctx):
        ran.append((name, args))
        return {"total": 3, "results": [{"name": "France", "count": 2}, {"name": "Chad", "count": 1}]}

    monkeypatch.setattr(client_mod, "dispatch", fake_dispatch)
    return ran


def _texts(content):
    return [p.text for p in content.parts]


# ---------------- what gets asked ----------------


async def test_decision_is_off_until_turned_on(server, lookups):
    decisions = server(decision("chat"))
    cog = await make_cog()
    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await say(cog, ALICE, "hello")
    assert decisions.requests == []
    assert gemini.requests[0][2].tools
    cog.cog_unload()


async def test_decision_reads_the_conversation_and_answers_every_question(server):
    decisions = server(decision("chat"))
    cog = await make_cog(decide_lookups=True)
    install_gemini(lambda *a: FakeResponse(text="hi there"))
    await say(cog, ALICE, "hello")
    await say(cog, ALICE, "what's my rarest?")

    path, headers, body = decisions.requests[-1]
    assert path == "/v1beta/decisions"
    assert headers.get("x-goog-api-key") == "k"
    assert body["model"] == DECISION_MODEL
    # The earlier exchange is there for context, the bot's line marked, and the last message is
    # named as the one being answered.
    assert f"{ALICE_NAME}: hello\nbot: hi there\n{ALICE_NAME}: what's my rarest?" in body["input"]
    assert body["input"].endswith(f"the one the bot is answering:\n{ALICE_NAME}: what's my rarest?")
    assert set(body["questions"]) == ALL_QUESTIONS
    assert body["questions"]["named"]["type"] == "noul"
    # Only the lookups this server allows: no stats, artwork, events or currency by default.
    assert list(body["questions"]["lookup"]["criteria"]) == ["chat", "collection", "copies", "other"]
    cog.cog_unload()


async def test_the_options_follow_the_servers_settings(server):
    decisions = server(decision("chat"))
    cog = await make_cog(decide_lookups=True, allow_stats_lookup=True, allow_special_events=True)
    install_gemini(lambda *a: FakeResponse(text="hi"))
    await say(cog, ALICE, "hello")
    options = list(decisions.bodies[0]["questions"]["lookup"]["criteria"])
    assert options == ["chat", "collection", "copies", "events", "collectible", "other"]
    cog.cog_unload()


def test_the_conversation_is_cut_from_the_oldest_end():
    history = [types.UserContent(parts=[types.Part.from_text(text=f"alice: message {i} " + "word " * 40)]) for i in range(60)]
    text = conversation_text(history, max_tokens=400)
    assert "message 59" in text and "message 58" in text
    assert "message 0 " not in text
    assert text.endswith(history[-1].parts[0].text.strip())


# ---------------- the three plans ----------------


async def test_nothing_to_look_up_means_no_tool_declarations(server, lookups):
    server(decision("chat"))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="hi!"))
    message = await say(cog, ALICE, "hello")
    assert len(gemini.requests) == 1 and gemini.requests[0][2].tools is None
    assert lookups == []
    assert "hi!" in message.channel.texts[-1]
    cog.cog_unload()


async def test_a_sure_lookup_runs_first_and_the_reply_takes_one_request(server, lookups):
    server(decision("collection", collection_order=("rarest", 0.93), ordered=0.96))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="Your rarest is Chad."))
    message = await say(cog, ALICE, "what's my rarest?")
    assert lookups == [("get_my_collection", {"sort_by": "rarest"})]
    assert len(gemini.requests) == 1
    _, contents, config = gemini.requests[0]
    question, note = _texts(contents[-1])
    assert question == f"{ALICE_NAME}: what's my rarest?"
    assert note.startswith(LOOKUP_NOTE_PREFIX) and "get_my_collection(sort_by=rarest)" in note and "Chad" in note
    # The tools still go along, for anything the lookup didn't cover.
    assert config.tools
    assert "Chad" in message.channel.texts[-1]
    cog.cog_unload()


async def test_the_lookup_note_is_not_stored_in_the_history(server, lookups):
    server(decision("collection"))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="You have 3."))
    await say(cog, ALICE, "how many do I have?")
    await say(cog, ALICE, "thanks")
    earlier_question = gemini.requests[1][1][0]
    assert _texts(earlier_question) == [f"{ALICE_NAME}: how many do I have?"]
    cog.cog_unload()


async def test_flags_and_a_full_list_become_arguments(server, lookups):
    server(decision("copies", copies_order=("strongest", 0.9), ordered=0.96, specials=0.97, everything=0.95))
    cog = await make_cog(decide_lookups=True)
    install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "list all my special copies by attack")
    assert lookups == [("get_my_instances", {"sort_by": "best_attack", "specials_only": True, "limit": 100})]
    cog.cog_unload()


async def test_anything_unsure_is_left_to_function_calling(server, lookups):
    server(decision("collection", named=0.5))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(
        lambda model, contents, config, n: FakeResponse(calls=[types.FunctionCall(name="get_my_collection", args={"name": "France"})])
        if n == 1
        else FakeResponse(text="Two Frances.")
    )
    await say(cog, ALICE, "how many france do i have")
    # Run by the model's own call, not ahead of it.
    assert lookups == [("get_my_collection", {"name": "France"})]
    assert len(gemini.requests) == 2 and gemini.requests[0][2].tools
    assert len(gemini.requests[0][1][-1].parts) == 1
    cog.cog_unload()


def _answers(lookup="collection", confidence=0.95, order=("count", 0.95), copies=("latest", 0.95), **flags):
    answers = {
        "lookup": ChoiceAnswer(choice=lookup, confidence=confidence, probabilities={lookup: confidence}),
        "collection_order": ChoiceAnswer(choice=order[0], confidence=order[1], probabilities={order[0]: order[1]}),
        "copies_order": ChoiceAnswer(choice=copies[0], confidence=copies[1], probabilities={copies[0]: copies[1]}),
    }
    for key in ("ordered", "named", "specials", "favorites", "everything"):
        p = flags.get(key, 0.03)
        answers[key] = NoulAnswer(noul=p, confidence=max(p, 1 - p))
    return answers


ALLOWED = {"get_my_collection", "get_my_instances", "get_my_balance", "get_ball_info", "search_collectibles"}


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (_answers("chat"), (False, None)),
        (_answers("chat", confidence=CONFIDENT - 0.01), (True, None)),
        (_answers("balance"), (True, "get_my_balance")),
        (_answers("collection"), (True, "get_my_collection")),
        (_answers("collection", confidence=0.6), (True, None)),
        (_answers("collection", ordered=0.95, order=("rarest", 0.5)), (True, None)),
        (_answers("collection", ordered=0.5), (True, None)),
        (_answers("copies", ordered=0.95, copies=("strongest", 0.6)), (True, None)),
        (_answers("copies", ordered=0.95, copies=("best_attack", 0.95)), (True, None)),
        (_answers("collection", named=0.97), (True, None)),
        (_answers("collection", named=0.4), (True, None)),
        (_answers("collection", favorites=0.5), (True, None)),
        (_answers("collection", everything=0.5), (True, None)),
        (_answers("collectible"), (True, None)),
        (_answers("other"), (True, None)),
        # An option this server doesn't allow, should Decision ever pick one.
        (_answers("events"), (True, None)),
        ({}, (True, None)),
    ],
)
def test_read_plan(answers, expected):
    plan = read_plan(answers, ALLOWED, 100)
    assert (plan.tools, plan.lookup) == expected


@pytest.mark.parametrize(
    ("answers", "args"),
    [
        # No order asked: the tool's own default, whatever order Decision would have picked.
        (_answers("collection", order=("rarest", 0.4)), {"sort_by": "count"}),
        (_answers("copies", copies=("strongest", 0.4)), {"sort_by": "recent"}),
        (_answers("collection", ordered=0.95, order=("rarest", 0.9)), {"sort_by": "rarest"}),
        # The copies' orders are offered under the collection's words and sent as the tool's keys.
        (_answers("copies", ordered=0.95, copies=("strongest", 0.9)), {"sort_by": "best_attack"}),
        (_answers("copies", ordered=0.95, copies=("frailest", 0.9), favorites=0.96), {
            "sort_by": "worst_health", "favorites_only": True
        }),
    ],
)
def test_read_plan_arguments(answers, args):
    assert read_plan(answers, ALLOWED, 100).args == args


def test_the_planning_threshold_is_the_owners():
    answers = _answers("chat", confidence=0.9)
    assert read_plan(answers, ALLOWED, 100).tools is False  # 0.9 clears the default 0.85
    stricter = read_plan(answers, ALLOWED, 100, 0.95)
    assert (stricter.tools, stricter.lookup) == (True, None)
    assert "not sure enough" in stricter.reason
    # Below 0.5, yes and no would overlap: it is kept at 0.5.
    assert read_plan(_answers("chat", confidence=0.4), ALLOWED, 100, 0.1).tools is True


async def test_a_blocked_input_is_left_to_function_calling(server, lookups):
    server({"promptFeedback": {"blockReason": "safety"}})
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    assert gemini.requests[0][2].tools and lookups == []
    cog.cog_unload()


async def test_the_planned_lookup_is_cut_to_fit_gemmas_request_cap(server, monkeypatch):
    real = routing.lane_profile
    monkeypatch.setattr(
        routing,
        "lane_profile",
        lambda *a: dataclasses.replace(real(*a), requests_per_minute=60_000, tokens_per_minute=None, rates={}),
    )
    rows = [{"name": f"Card {i}", "count": i, "rarity": 1.234, "attack": 1000 + i} for i in range(500)]

    async def big(name, args, ctx):
        return {"total": 500, "results": rows}

    monkeypatch.setattr(client_mod, "dispatch", big)
    server(decision("collection", everything=0.97))
    cog = await make_cog(profile="gemma", decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="Lots."))
    await say(cog, ALICE, "list all my cards")
    _, contents, config = gemini.requests[0]
    note = _texts(contents[-1])[-1]
    assert '"truncated":' in note
    decls = config.tools[0].function_declarations
    assert request_tokens(config.system_instruction, decls, contents) <= GEMMA_PROFILE.request_token_cap
    cog.cog_unload()


# ---------------- when Decision can't help ----------------


async def test_a_server_error_is_not_retried_and_sets_decision_aside(server, lookups):
    decisions = server((503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    assert len(decisions.requests) == 1  # the SDK's own retries are off
    assert gemini.requests[0][2].tools  # function calling, as without Decision
    await say(cog, BOB, "hello")
    assert len(decisions.requests) == 1  # set aside for a minute
    assert len(gemini.requests) == 2
    cog.cog_unload()


async def test_a_timeout_sets_decision_aside(server, monkeypatch):
    monkeypatch.setattr(decide_mod, "DECISION_TIMEOUT_SECONDS", 0.3)
    decisions = server(("hang", 1.5))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    message = await say(cog, ALICE, "hello")
    assert "ok" in message.channel.texts[-1]
    assert gemini.requests[0][2].tools
    await say(cog, BOB, "hello")
    assert len(decisions.requests) == 1
    cog.cog_unload()


async def test_a_per_minute_429_pauses_decision(server):
    decisions = server((429, quota_error(per_day=False)))
    cog = await make_cog(decide_lookups=True)
    install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    assert 5 < cog.decider.limiter.wait_time() <= 20
    await say(cog, BOB, "hello")
    assert len(decisions.requests) == 1
    cog.cog_unload()


async def test_a_per_day_429_stops_decision_for_the_day(server):
    decisions = server((429, quota_error(per_day=True)))
    cog = await make_cog(decide_lookups=True)
    install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    row = await DailyUsage.objects.aget(date=quota_day(), model=DECISION_MODEL)
    assert row.exhausted
    await say(cog, BOB, "hello")
    assert len(decisions.requests) == 1
    cog.cog_unload()


async def test_a_refused_request_turns_decision_off_until_restart(server):
    decisions = server((404, {"error": {"code": 404, "message": "models/gemini-decision-1 is not found"}}))
    cog = await make_cog(decide_lookups=True)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    assert cog.decider.off and "404" in cog.decider.off
    await say(cog, BOB, "hello")
    assert len(decisions.requests) == 1 and len(gemini.requests) == 2
    cog.cog_unload()


async def test_decision_stops_at_its_daily_stop(server):
    decisions = server(decision("chat"))
    cog = await make_cog(decide_lookups=True)
    await DailyUsage.objects.acreate(date=quota_day(), model=DECISION_MODEL, requests=DECISION_DAILY_STOP)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    assert decisions.requests == [] and gemini.requests[0][2].tools
    cog.cog_unload()


# ---------------- accounting ----------------


async def test_decision_requests_are_recorded_but_not_counted_against_the_daily_budget(server):
    server(decision("chat", input_tokens=400))
    cog = await make_cog(decide_lookups=True, daily_request_budget=2)
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    message = await say(cog, BOB, "hello")
    # Two chat requests: the budget of 2 isn't spent until the second turn has run.
    assert len(gemini.requests) == 2 and "ok" in message.channel.texts[-1]
    row = await DailyUsage.objects.aget(date=quota_day(), model=DECISION_MODEL)
    assert (row.requests, row.input_tokens, row.output_tokens) == (2, 800, 0)
    assert cog.budget.spent == 2
    cog.cog_unload()


async def test_decision_flagged_spent_today_is_not_asked(server):
    decisions = server(decision("chat"))
    cog = await make_cog(decide_lookups=True)
    await DailyUsage.objects.acreate(date=quota_day(), model=DECISION_MODEL, requests=1, exhausted=True)
    install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hello")
    assert decisions.requests == []
    cog.cog_unload()
