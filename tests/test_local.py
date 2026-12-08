"""
1.8.0: a model of the owner's own, through an OpenAI-compatible server.

The local model is reached through the real LocalClient and aiohttp, against a local server
(fakes.JsonServer), so these tests see the exact request body sent and parse real JSON answers.
Google is the usual fake.
"""

import asyncio
import json
import logging
import time

import pytest
from django.core.exceptions import ValidationError
from fakes import (
    FakeChannel,
    FakeInteraction,
    FakeResponse,
    FakeUser,
    JsonServer,
    api_error,
    completion,
    install_gemini,
    make_cog,
    replies,
    say,
    stored,
)
from google.genai import types

import aichat.ext.client as client_mod
import aichat.ext.local as local_mod
from aichat.ext.client import FALLBACK_REPLY
from aichat.ext.cog import BUDGET_SPENT_REPLY, COOLDOWN_REACTION, TOO_BUSY_REPLY
from aichat.ext.local import (
    LocalBusyError,
    LocalLine,
    chat_url,
    from_reply,
    strip_thinking,
    to_messages,
)
from aichat.ext.quota import quota_day
from aichat.models import DailyUsage, Provider
from fakes import lane_profile_of

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")
CAROL = FakeUser(3, "carol")
MODEL = "gemma4:e4b"
RECORDED = f"local:{MODEL}"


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


def settings(server, mode="fallback", **extra):
    return dict(local_mode=mode, local_base_url=f"{server.url}/v1", local_model=MODEL, **extra)


async def _wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        await asyncio.sleep(0.01)


# ---------------- the settings ----------------


def test_the_endpoint_comes_from_the_base_url():
    assert chat_url("http://localhost:11434/v1") == "http://localhost:11434/v1/chat/completions"
    assert chat_url(" http://localhost:11434/v1/ ") == "http://localhost:11434/v1/chat/completions"
    # No path at all is the usual mistake with Ollama: /v1 is added.
    assert chat_url("http://host.docker.internal:11434") == "http://host.docker.internal:11434/v1/chat/completions"
    # Any other path is taken as given, for gateways.
    assert chat_url("https://openrouter.ai/api/v1") == "https://openrouter.ai/api/v1/chat/completions"


def test_a_provider_other_than_google_needs_an_address():
    provider = Provider(name="ollama", kind=Provider.Kind.OPENAI)
    with pytest.raises(ValidationError) as caught:
        provider.clean()
    assert set(caught.value.message_dict) == {"base_url"}
    Provider(name="google", kind=Provider.Kind.GOOGLE).clean()

    # A Docker Compose service name is a valid address, and Django's URLValidator would refuse it.
    provider.base_url = "http://ollama:11434"
    provider.full_clean(validate_unique=False)
    provider.base_url = "ollama:11434"
    with pytest.raises(ValidationError):
        provider.full_clean(validate_unique=False)


def test_the_profile_follows_the_context_size():
    small = lane_profile_of(api_key="", local_mode="first", local_base_url="http://ollama:11434", local_model=MODEL,
                            local_context_tokens=8192, local_timeout_seconds=120)
    assert small.models == (RECORDED,)
    assert small.request_token_cap == 6144  # a quarter kept for the reply
    assert small.history_tokens == 1536
    assert (small.tool_rounds, small.rows_default, small.rows_max) == (3, 10, 30)
    assert small.stop_for(RECORDED) is None and small.tokens_per_minute is None
    assert small.request_timeout == 120 and small.job_timeout == 390

    big = lane_profile_of(api_key="", local_mode="first", local_base_url="http://ollama:11434", local_model=MODEL,
                          local_context_tokens=32768, local_daily_limit=45)
    assert big.request_token_cap == 24576
    assert (big.tool_rounds, big.rows_default, big.rows_max) == (5, 25, 100)
    assert big.stop_for(RECORDED) == 45


# ---------------- the format ----------------


def test_tool_results_are_matched_to_their_calls_by_position():
    contents = [
        types.UserContent(parts=[types.Part.from_text(text="alice: what have I got?")]),
        types.Content(
            role="model",
            parts=[
                types.Part(text="Let me look", thought=True),
                types.Part.from_function_call(name="get_my_balance", args={}),
                types.Part.from_function_call(name="get_my_collection", args={"sort_by": "count"}),
            ],
        ),
        types.Content(
            role="user",
            parts=[
                types.Part.from_function_response(name="get_my_balance", response={"balance": 5}),
                types.Part.from_function_response(name="get_my_collection", response={"total": 2}),
            ],
        ),
    ]
    messages = to_messages("be nice", contents)

    assert messages[0] == {"role": "system", "content": "be nice"}
    assert messages[1] == {"role": "user", "content": "alice: what have I got?"}
    assistant = messages[2]
    assert assistant["role"] == "assistant" and assistant["content"] == ""  # the thinking isn't sent
    ids = [c["id"] for c in assistant["tool_calls"]]
    assert len(set(ids)) == 2
    assert json.loads(assistant["tool_calls"][1]["function"]["arguments"]) == {"sort_by": "count"}
    assert messages[3:] == [
        {"role": "tool", "tool_call_id": ids[0], "content": '{"balance": 5}'},
        {"role": "tool", "tool_call_id": ids[1], "content": '{"total": 2}'},
    ]


def test_replies_are_read_whatever_shape_the_server_sends():
    calls = [("c1", "get_my_balance", "{}"), ("c2", "get_ball_info", '{"name": "Chad"}')]
    response = from_reply(completion(calls=calls))
    assert [(c.id, c.name, c.args) for c in response.function_calls] == [
        ("c1", "get_my_balance", {}),
        ("c2", "get_ball_info", {"name": "Chad"}),
    ]
    # Arguments as an object rather than a string, and no ID: some servers do both.
    data = completion()
    no_id = {"function": {"name": "get_ball_info", "arguments": {"name": "Peru"}}}
    data["choices"][0]["message"]["tool_calls"] = [no_id]
    (call,) = from_reply(data).function_calls
    assert call.args == {"name": "Peru"} and call.id

    assert from_reply(completion("<think>they want a greeting</think>\n\nHello!")).text == "Hello!"
    data = completion()
    data["choices"][0]["message"]["content"] = [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]
    assert from_reply(data).text == "Hi there"
    usage = from_reply(completion("ok", usage=(1200, 30))).usage_metadata
    assert (usage.prompt_token_count, usage.candidates_token_count) == (1200, 30)


def test_thinking_cut_off_before_it_ends_is_not_the_reply():
    assert strip_thinking("<think>first I should") == ""
    assert strip_thinking("Sure. <think>hmm</think> Here it is") == "Sure.  Here it is"


# ---------------- a turn ----------------


async def test_without_an_api_key_the_local_model_answers_everything(local):
    server = local(completion("hi from home", usage=(2000, 12)))
    cog = await make_cog(api_key="", **settings(server))
    gemini = replies("from google")
    channel = FakeChannel()

    await say(cog, ALICE, "hello", channel)

    assert channel.texts == ["hi from home"]
    assert gemini.requests == []
    path, headers, body = server.requests[0]
    assert path == "/v1/chat/completions"
    assert "authorization" not in {k.lower() for k in headers}
    assert body["model"] == MODEL and body["stream"] is False
    assert body["messages"][0]["role"] == "system" and "alice" in body["messages"][0]["content"]
    assert body["messages"][-1] == {"role": "user", "content": "alice: hello"}
    assert {t["function"]["name"] for t in body["tools"]} >= {"get_my_collection", "get_my_instances"}
    assert await stored() == [("user", "alice: hello"), ("assistant", "hi from home")]
    row = await DailyUsage.objects.aget(model=RECORDED)
    assert (row.requests, row.input_tokens, row.output_tokens) == (1, 2000, 12)
    cog.cog_unload()


async def test_without_an_api_key_or_a_local_model_nothing_answers(local):
    cog = await make_cog(api_key="")
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == []
    cog.cog_unload()


async def test_a_lookup_goes_round_through_the_tool_loop(local, monkeypatch):
    ran = []

    async def fake_dispatch(name, args, ctx):
        ran.append((name, args, ctx.discord_id))
        return {"balance": 5}

    monkeypatch.setattr(client_mod, "dispatch", fake_dispatch)
    lookup = completion(calls=[("call_7", "get_my_balance", "{}")])
    server = local(lambda n, body: lookup if n == 1 else completion("You have 5 coins"))
    cog = await make_cog(api_key="", **settings(server))
    channel = FakeChannel()

    await say(cog, ALICE, "how rich am I?", channel)

    assert channel.texts == ["You have 5 coins"]
    assert ran == [("get_my_balance", {}, ALICE.id)]
    second = server.bodies[1]["messages"]
    assert second[-2]["tool_calls"][0]["id"] == "call_7"
    assert second[-1] == {"role": "tool", "tool_call_id": "call_7", "content": '{"balance": 5}'}
    # An 8K context gets three rounds: the second may still look something up, only the third can't.
    assert "tools" in server.bodies[1]
    cog.cog_unload()


async def test_a_hosted_gateway_gets_its_key_and_its_pace(local):
    server = local(completion("hi"))
    cog = await make_cog(
        api_key="", **settings(server, local_api_key="gateway-key", local_requests_per_minute=20)
    )
    await say(cog, ALICE, "hello")
    headers = {k.lower(): v for k, v in server.requests[0][1].items()}
    assert headers["authorization"] == "Bearer gateway-key"
    assert cog.local_limiters("local").get(RECORDED).min_interval == 3.0
    cog.cog_unload()


async def test_a_refused_key_is_reported_as_one(local):
    server = local((401, {"error": {"message": "No auth credentials found", "code": 401}}))
    cog = await make_cog(api_key="", **settings(server))
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert "API key" in channel.texts[0]
    cog.cog_unload()


async def test_local_requests_do_not_count_against_the_daily_budget(local):
    server = local(completion("hi"))
    cog = await make_cog(api_key="", daily_request_budget=1, **settings(server))
    first, second = FakeChannel(), FakeChannel()
    await say(cog, ALICE, "one", first)
    await say(cog, BOB, "two", second)
    assert first.texts == ["hi"] and second.texts == ["hi"]
    assert await cog.budget.refresh() == 0
    cog.cog_unload()


async def test_the_daily_limit_stops_the_local_model(local):
    server = local(completion("hi"))
    cog = await make_cog(api_key="", local_daily_limit=1, **settings(server))
    first, second = FakeChannel(), FakeChannel()
    await say(cog, ALICE, "one", first)
    await say(cog, BOB, "two", second)
    assert first.texts == ["hi"] and second.texts == [BUDGET_SPENT_REPLY]
    assert len(server.requests) == 1
    cog.cog_unload()


# ---------------- fallback and first ----------------


async def test_fallback_answers_what_google_cannot(local):
    server = local(completion("from home"))
    cog = await make_cog(**settings(server, "fallback"))
    gemini = install_gemini(lambda *a: api_error(503, "overloaded"))
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == ["from home"]
    assert gemini.models == ["primary", "fallback"]  # Google first, all of it
    cog.cog_unload()


async def test_fallback_leaves_google_alone_while_it_answers(local):
    server = local(completion("from home"))
    cog = await make_cog(**settings(server, "fallback"))
    replies("from google")
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == ["from google"]
    assert server.requests == []
    cog.cog_unload()


async def test_fallback_takes_over_when_the_budget_is_spent(local):
    server = local(completion("from home"))
    cog = await make_cog(daily_request_budget=1, **settings(server, "fallback"))
    await DailyUsage.objects.acreate(date=quota_day(), model="primary", requests=1)
    gemini = replies("from google")
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == ["from home"]
    assert gemini.requests == []
    cog.cog_unload()


async def test_when_both_fail_google_says_why(local):
    server = local((500, {"error": "model failed to load"}))
    cog = await make_cog(daily_request_budget=1, **settings(server, "fallback"))
    await DailyUsage.objects.acreate(date=quota_day(), model="primary", requests=1)
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == [BUDGET_SPENT_REPLY]
    cog.cog_unload()


async def test_first_asks_the_local_model_first(local):
    server = local(completion("from home"))
    cog = await make_cog(**settings(server, "first"))
    gemini = replies("from google")
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == ["from home"]
    assert gemini.requests == []
    cog.cog_unload()


@pytest.mark.parametrize(
    "failure",
    [
        (500, {"error": {"message": "model 'gemma4:e4b' not found"}}),
        {"error": {"message": "Provider returned error", "code": 502}},  # a gateway's 200
        ("hang", 2.0),
        (200, "not json"),
    ],
    ids=["5xx", "error-in-200", "timeout", "not-json"],
)
async def test_first_hands_a_failed_turn_to_google(local, failure):
    server = local(failure)
    cog = await make_cog(local_timeout_seconds=1, **settings(server, "first"))
    replies("from google")
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == ["from google"]
    assert await stored() == [("user", "alice: hello"), ("assistant", "from google")]
    cog.cog_unload()


async def test_first_sends_the_overflow_to_google(local):
    def slow(n, body):
        if n == 1:
            time.sleep(0.5)
        return completion("from home")

    server = local(slow)
    cog = await make_cog(**settings(server, "first"))
    replies("from google")
    alice, bob = FakeChannel(), FakeChannel()
    first = asyncio.create_task(say(cog, ALICE, "one", alice))
    await _wait_until(lambda: len(server.requests) == 1)

    await say(cog, BOB, "two", bob)
    await first
    assert alice.texts == ["from home"] and bob.texts == ["from google"]
    cog.cog_unload()


async def test_the_door_sends_the_overflow_to_the_local_model(local):
    server = local(completion("from home"))
    cog = await make_cog(max_wait_seconds=60, **settings(server, "fallback"))
    gate = asyncio.Event()

    async def slow(model, contents, config, n):
        if n == 1:
            await gate.wait()
        return FakeResponse(text="from google")

    install_gemini(slow)
    cog.stats("google").seconds = 100  # turns are taking 100 s each
    alice, bob = FakeChannel(), FakeChannel()
    first = asyncio.create_task(say(cog, ALICE, "hi", alice))
    await _wait_until(lambda: cog.queue("google").turns_ahead == 1)

    message = await say(cog, BOB, "me too", bob)
    assert message.reactions == [] and bob.texts == ["from home"]

    gate.set()
    await first
    assert alice.texts == ["from google"]
    cog.cog_unload()


async def test_only_a_local_model_turns_people_away_when_its_line_is_full(local):

    def slow(n, body):
        time.sleep(0.3 if n > 1 else 0.6)
        return completion("from home")

    server = local(slow)
    cog = await make_cog(api_key="", **settings(server))
    alice, bob, carol = FakeChannel(), FakeChannel(), FakeChannel()
    # One running and two waiting fill a line with one slot.
    tasks = [asyncio.create_task(say(cog, user, "hi", channel)) for user, channel in ((ALICE, alice), (BOB, bob))]
    await _wait_until(lambda: len(server.requests) == 1)
    tasks.append(asyncio.create_task(say(cog, FakeUser(4, "dave"), "hi", FakeChannel())))
    await _wait_until(lambda: cog._lines["local"]._waiting == 2)

    message = await say(cog, CAROL, "me too", carol)
    assert message.reactions == [COOLDOWN_REACTION]
    interaction = FakeInteraction(FakeUser(5, "erin"))
    await cog.chat.callback(cog, interaction, "and me")
    assert interaction.log == [("response", {"content": TOO_BUSY_REPLY, "ephemeral": True})]

    await asyncio.gather(*tasks)
    assert alice.texts == ["from home"] and bob.texts == ["from home"]
    cog.cog_unload()


# ---------------- the line ----------------


async def test_the_line_runs_its_limit_at_once_and_holds_the_rest():
    line = LocalLine(limit=1)
    gates = [asyncio.Event() for _ in range(3)]
    order = []

    async def turn(i):
        order.append(("start", i))
        await gates[i].wait()
        return i

    tasks = [asyncio.create_task(line.run(lambda i=i: turn(i), timeout=5)) for i in range(3)]
    await _wait_until(lambda: line._waiting == 2)
    assert order == [("start", 0)]
    assert not line.has_room and not line.can_wait
    with pytest.raises(LocalBusyError):
        await line.run(lambda: turn(0), timeout=5)

    for gate in gates:
        gate.set()
    assert await asyncio.gather(*tasks) == [0, 1, 2]
    assert order == [("start", 0), ("start", 1), ("start", 2)]
    assert line.has_room


async def test_a_turn_that_runs_too_long_frees_its_slot():
    line = LocalLine(limit=1)
    with pytest.raises(asyncio.TimeoutError):
        await line.run(lambda: asyncio.sleep(5), timeout=0.05)
    assert line.has_room


# ---------------- a server cutting requests short ----------------


@pytest.fixture(autouse=True)
def fresh_truncation_state(monkeypatch):
    monkeypatch.setattr(local_mod, "_honest_ratio", {})
    monkeypatch.setattr(local_mod, "_last_truncation_warning", float("-inf"))


async def test_a_cut_request_is_reported_and_not_learned_from(local, caplog):
    server = local(completion("I forgot", usage=(300, 5)))
    cog = await make_cog(api_key="", personality="Be kind. " * 800, **settings(server))
    with caplog.at_level(logging.WARNING, logger="ballsdex.packages.aichat"):
        await say(cog, ALICE, "hello")
        await say(cog, BOB, "hello")

    warnings = [r.getMessage() for r in caplog.records if "OLLAMA_CONTEXT_LENGTH" in r.getMessage()]
    assert len(warnings) == 1  # once, not every turn
    assert "counted 300 input tokens" in warnings[0]
    assert cog.estimator.factor(RECORDED) == 1.0
    cog.cog_unload()


def test_a_cut_is_judged_against_what_honest_counts_look_like():
    client = local_mod.LocalClient(base_url="http://ollama:11434", timeout=10, context_tokens=8192)

    def counted(prompt, estimate):
        response = from_reply(completion("ok", usage=(prompt, 1)))
        client._check_truncation(RECORDED, response, estimate)
        return response.usage_metadata.prompt_token_count

    # Before anything small has been seen, only a count under half the estimate is a cut.
    assert counted(3_500, 6_000) == 3_500
    assert counted(2_900, 6_000) is None
    # This tokenizer counts 95% of the estimate on requests too small to cut, as Gemma's does...
    assert counted(950, 1_000) == 950
    # ...so a big request at 4,096 of about 6,000 (a 4K context) has been cut, and one at 4,600 hasn't:
    # the share counted varies with what a request holds, but not by a quarter.
    assert counted(4_096, 6_000) is None
    assert counted(4_600, 6_000) == 4_600


async def test_an_honest_count_still_teaches_the_estimator(local):
    server = local(completion("ok", usage=(1000, 5)))
    cog = await make_cog(api_key="", **settings(server))
    await say(cog, ALICE, "hello")
    assert cog.estimator.factor(RECORDED) != 1.0
    cog.cog_unload()


async def test_an_empty_reply_is_the_usual_apology(local):
    server = local(completion(""))
    cog = await make_cog(api_key="", **settings(server))
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel)
    assert channel.texts == [FALLBACK_REPLY]
    assert await stored() == []
    cog.cog_unload()
