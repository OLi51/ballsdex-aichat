"""The life of a chat turn: who may talk, what gets sent, what gets stored, what gets replied."""

import asyncio

from aichat import overrides
from fakes import (
    ALLOWED,
    OTHER,
    FakeChannel,
    FakeInteraction,
    FakeResponse,
    FakeUser,
    call,
    err429,
    install_gemini,
    make_cog,
    replies,
    say,
    stored,
    texts,
)

from aichat.ext.cog import BUDGET_SPENT_REPLY, COOLDOWN_REACTION
from aichat.models import DailyUsage

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")


async def test_whitelist_is_checked_before_the_cooldown():
    # 1.5.0: messages in a channel the bot ignores still got a ⏳ and used up the cooldown, so the
    # person's next message, in an allowed channel, was refused.
    cog = await make_cog(user_cooldown_seconds=10, allowed_channel_ids=str(ALLOWED))
    gemini = replies()
    ignored = await say(cog, ALICE, "hello?", FakeChannel(OTHER))
    ignored_again = await say(cog, ALICE, "hello??", FakeChannel(OTHER))
    allowed = await say(cog, ALICE, "ok, here then", FakeChannel(ALLOWED))

    assert ignored.reactions == [] and ignored_again.reactions == []
    assert allowed.reactions == []
    assert len(gemini.requests) == 1
    cog.cog_unload()


async def test_a_failed_turn_stores_nothing(monkeypatch):
    # 1.5.0: each failure left the question in history, untrimmed, replayed on every later turn.
    # Six turns of per-minute 429s in a row: no back-off, or each would wait out the last one's.
    monkeypatch.setitem(overrides.DEFAULTS, "minute_off_min", 0.0)
    monkeypatch.setitem(overrides.DEFAULTS, "minute_off_max", 0.0)
    cog = await make_cog(max_history=4)
    install_gemini(lambda *a: err429(per_day=False))
    for i in range(6):
        await say(cog, FakeUser(10 + i, f"u{i}"), f"question {i}")
    assert await stored() == []

    gemini = replies("answer")
    await say(cog, FakeUser(99, "zed"), "anyone home?")
    assert texts(gemini.requests[0][1]) == ["zed: anyone home?"]
    assert await stored() == [("user", "zed: anyone home?"), ("assistant", "answer")]
    cog.cog_unload()


async def test_concurrent_turns_in_one_channel_see_each_other_in_order():
    # 1.5.0: bob's turn was built before alice's answer existed — it saw her question unanswered —
    # and the rows were saved in whatever order the turns finished.
    cog = await make_cog()
    gate = asyncio.Event()

    async def slow_first(model, contents, config, n):
        if n == 1:
            await gate.wait()
        return FakeResponse(text=f"reply {n}")

    gemini = install_gemini(slow_first)
    channel = FakeChannel()
    a = asyncio.create_task(say(cog, ALICE, "what's 2+2?", channel))
    await asyncio.sleep(0.05)
    b = asyncio.create_task(say(cog, BOB, "and 3+3?", channel))
    await asyncio.sleep(0.05)
    gate.set()
    await asyncio.gather(a, b)

    assert texts(gemini.requests[1][1]) == ["alice: what's 2+2?", "reply 1", "bob: and 3+3?"]
    assert await stored() == [
        ("user", "alice: what's 2+2?"),
        ("assistant", "reply 1"),
        ("user", "bob: and 3+3?"),
        ("assistant", "reply 2"),
    ]
    cog.cog_unload()


async def test_budget_is_checked_when_the_turn_runs_not_when_it_arrives():
    # 1.5.0: all eight turns passed the check at arrival, then all ran: 16 requests on a budget of 3.
    cog = await make_cog(daily_request_budget=3)

    def lookup_then_answer(model, contents, config, n):
        last = contents[-1]
        if last.parts[0].function_response is None:
            return FakeResponse(calls=[call("get_my_collection")])
        return FakeResponse(text="done")

    gemini = install_gemini(lookup_then_answer)
    channel = FakeChannel()
    await asyncio.gather(*[say(cog, FakeUser(100 + i, f"p{i}"), "rarest?", channel) for i in range(8)])

    # Two turns fit (2 requests leaves 1 under the budget, so the second may start); the rest wait
    # in the queue, find the budget spent when their turn comes, and make no request.
    assert len(gemini.requests) == 4
    assert sum([row.requests async for row in DailyUsage.objects.all()]) == 4
    assert channel.texts.count(BUDGET_SPENT_REPLY) == 6
    cog.cog_unload()


async def test_a_fully_spent_chain_makes_no_requests():
    # 1.5.0: with every model flagged for the day, each turn still sent one request per model.
    cog = await make_cog(fallback_models="fallback;fallback2")
    gemini = install_gemini(lambda *a: err429(per_day=True))
    channel = FakeChannel()
    for i in range(3):
        await say(cog, FakeUser(200 + i, f"q{i}"), "hi", channel)

    flagged = {row.model async for row in DailyUsage.objects.filter(exhausted=True)}
    assert flagged == {"primary", "fallback", "fallback2"}
    assert len(gemini.requests) == 3  # the first turn, which found out
    assert channel.texts[1:] == [BUDGET_SPENT_REPLY, BUDGET_SPENT_REPLY]
    cog.cog_unload()


async def test_a_fully_spent_chain_is_probed_and_heals():
    cog = await make_cog()
    install_gemini(lambda *a: err429(per_day=True))
    channel = FakeChannel()
    await say(cog, ALICE, "hi", channel)
    assert channel.texts[-1] != BUDGET_SPENT_REPLY  # found out the hard way: the usage-limit line

    # Half an hour later, say the owner has raised the quota in the meantime.
    cog.budget._last_probe -= 31 * 60
    gemini = replies("back!")
    await say(cog, BOB, "hi again", channel)
    assert channel.texts[-1] == "back!"
    assert gemini.models == ["primary"]
    # The model that answered is back in its normal place; the one that wasn't tried stays flagged.
    assert {row.model async for row in DailyUsage.objects.filter(exhausted=True)} == {"fallback"}
    assert "primary" not in cog.budget.exhausted_models
    cog.cog_unload()


async def test_one_person_can_only_have_one_turn_waiting():
    # 1.5.0: the cooldown spaced out arrivals only, so with turns slower than the cooldown one
    # person could stack several turns in the queue.
    cog = await make_cog(user_cooldown_seconds=0)
    gate = asyncio.Event()

    async def slow(*a):
        await gate.wait()
        return FakeResponse(text="ok")

    gemini = install_gemini(slow)
    channel = FakeChannel()
    first = asyncio.create_task(say(cog, ALICE, "one", channel))
    await asyncio.sleep(0.05)
    second = await say(cog, ALICE, "two", channel)
    other = asyncio.create_task(say(cog, BOB, "mine", channel))
    await asyncio.sleep(0.05)
    gate.set()
    await asyncio.gather(first, other)

    assert second.reactions == [COOLDOWN_REACTION]
    assert len(gemini.requests) == 2
    third = await say(cog, ALICE, "three", channel)  # free again once the first was answered
    assert third.reactions == [] and len(gemini.requests) == 3
    cog.cog_unload()


async def test_max_history_zero_still_sends_the_message():
    cog = await make_cog(max_history=0)
    gemini = replies()
    for i in range(3):
        await say(cog, FakeUser(300 + i, "x"), f"hello {i}")
    assert [texts(contents) for _, contents, _ in gemini.requests] == [["x: hello 0"], ["x: hello 1"], ["x: hello 2"]]
    cog.cog_unload()


async def test_history_never_opens_on_a_reply():
    cog = await make_cog(max_history=4)
    gemini = replies("r")
    for i in range(3):
        await say(cog, ALICE, f"m{i}")
    # 3 stored rows fit beside the new message; the oldest of them is a reply, so it's dropped.
    assert texts(gemini.requests[-1][1]) == ["alice: m1", "r", "alice: m2"]
    cog.cog_unload()


async def test_the_speaker_is_named_in_the_system_prompt():
    cog = await make_cog()
    gemini = replies()
    await say(cog, ALICE, "what's my rarest?")
    assert "You are replying to alice" in gemini.requests[0][2].system_instruction
    cog.cog_unload()


# ---------------- /chat ----------------


async def test_chat_refusals_are_private_and_sent_before_deferring():
    # 1.5.0 deferred publicly first, so these "ephemeral" refusals were posted for everyone.
    cog = await make_cog(user_cooldown_seconds=10, allowed_channel_ids=str(ALLOWED))
    replies()

    wrong_channel = FakeInteraction(ALICE, OTHER)
    await cog.chat.callback(cog, wrong_channel, "hello")
    assert wrong_channel.log == [("response", {"content": "I can't chat in this channel.", "ephemeral": True})]

    await cog.chat.callback(cog, FakeInteraction(BOB), "hello")
    too_soon = FakeInteraction(BOB)
    await cog.chat.callback(cog, too_soon, "again")
    assert [kind for kind, _ in too_soon.log] == ["response"]
    assert too_soon.log[0][1]["ephemeral"] is True
    cog.cog_unload()


async def test_chat_answers_publicly_after_deferring():
    cog = await make_cog()
    replies("hi bob")
    interaction = FakeInteraction(BOB)
    await cog.chat.callback(cog, interaction, "hello")
    assert [kind for kind, _ in interaction.log] == ["defer", "followup"]
    assert interaction.log[1][1]["content"] == "hi bob"
    cog.cog_unload()


async def test_chat_in_a_server_without_the_bot_is_not_a_dm():
    # A user-installed command used in a server the bot isn't in has no `guild`, but has a
    # guild_id. 1.5.0 took the missing guild for a DM and skipped the channel whitelist.
    cog = await make_cog(allowed_channel_ids=str(ALLOWED))
    gemini = replies()
    interaction = FakeInteraction(ALICE, OTHER, guild_id=5, guild=None)
    await cog.chat.callback(cog, interaction, "hello")
    assert interaction.log[0][0] == "response" and gemini.requests == []

    dm = FakeInteraction(ALICE, OTHER, guild_id=None)
    await cog.chat.callback(cog, dm, "hello")
    assert len(gemini.requests) == 1
    cog.cog_unload()
