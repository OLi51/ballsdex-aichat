"""2.0.0: every admitted turn leaves one Turn record, what it did and never what anyone said."""

import logging
from datetime import timedelta

import pytest
from django.utils import timezone
from fakes import (
    FakeChannel,
    FakeInteraction,
    FakeResponse,
    FakeUser,
    JsonServer,
    api_error,
    call,
    completion,
    install_gemini,
    make_cog,
    replies,
    say,
)

from aichat.ext.client import FALLBACK_REPLY
from aichat.ext.cog import BUDGET_SPENT_REPLY
from aichat.models import AIChatSettings, Turn

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")


async def records():
    return [t async for t in Turn.objects.order_by("created_at", "pk")]


async def test_an_answered_mention_is_recorded():
    cog = await make_cog()
    replies("hi alice")
    await say(cog, ALICE, "hello")
    [turn] = await records()
    assert (turn.capability, turn.way_in, turn.guild_id, turn.author_id) == ("chat", "mention", 1, ALICE.id)
    assert (turn.outcome, turn.answered_by, turn.requests, turn.failures) == ("done", "primary", 1, [])
    assert turn.seconds >= 0
    cog.cog_unload()


async def test_the_way_in_is_recorded():
    cog = await make_cog()
    replies()
    await say(cog, ALICE, "in a dm", guild=False)
    await cog.chat.callback(cog, FakeInteraction(BOB), "by command")
    dm, command = await records()
    assert (dm.way_in, dm.guild_id) == ("dm", None)
    assert (command.way_in, command.guild_id, command.author_id) == ("command", 1, BOB.id)
    cog.cog_unload()


async def test_the_models_that_failed_and_the_lookups_are_recorded():
    cog = await make_cog()

    def script(model, contents, config, n):
        if model == "primary":
            return api_error(503, "overloaded")
        if n == 2:
            return FakeResponse(calls=[call("get_my_collection")])
        return FakeResponse(text="you have none")

    install_gemini(script)
    await say(cog, ALICE, "what do I have?")
    [turn] = await records()
    assert turn.failures == [["primary", "503"]]
    assert (turn.answered_by, turn.requests, turn.lookups) == ("fallback", 3, ["get_my_collection"])
    cog.cog_unload()


async def test_a_turn_that_gave_up_or_failed_is_recorded_as_such():
    cog = await make_cog(daily_request_budget=2)
    install_gemini(lambda *a: FakeResponse(text=""))
    channel = FakeChannel()
    await say(cog, ALICE, "say nothing", channel)
    await say(cog, BOB, "anyone?", channel)
    gave_up, failed = await records()
    assert channel.texts == [FALLBACK_REPLY, BUDGET_SPENT_REPLY]
    assert (gave_up.outcome, gave_up.empty) == ("gave_up", 2)
    assert (failed.outcome, failed.requests, failed.failures) == ("failed", 0, [["google", "budget spent"]])
    cog.cog_unload()


async def test_old_records_are_deleted():
    cog = await make_cog(overrides={"turn_days": 5})
    old = await Turn.objects.acreate(way_in="mention")
    recent = await Turn.objects.acreate(way_in="mention")
    await Turn.objects.filter(pk=old.pk).aupdate(created_at=timezone.now() - timedelta(days=6))
    await Turn.objects.filter(pk=recent.pk).aupdate(created_at=timezone.now() - timedelta(days=4))
    replies()
    await say(cog, ALICE, "hi")
    kept = [t.pk async for t in Turn.objects.all()]
    assert old.pk not in kept and recent.pk in kept and len(kept) == 2
    cog.cog_unload()


async def test_a_record_that_cannot_be_written_does_not_stop_the_reply(monkeypatch, caplog):
    cog = await make_cog()
    replies("still here")

    async def broken(**kwargs):
        raise RuntimeError("database gone")

    monkeypatch.setattr(Turn.objects, "acreate", broken)
    channel = FakeChannel()
    with caplog.at_level(logging.WARNING, logger="ballsdex.packages.aichat"):
        await say(cog, ALICE, "hi", channel)
    assert channel.texts == ["still here"]
    assert any("Couldn't record the turn" in r.getMessage() for r in caplog.records)
    cog.cog_unload()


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


async def test_a_lane_that_never_asked_its_models_is_recorded_too(server):
    # Cloud first with Google's budget spent: Google's lane is skipped, the local model answers.
    local = server(lambda n, body: completion("from the local model"))
    cog = await make_cog(
        daily_request_budget=1, local_mode="fallback", local_base_url=f"{local.url}/v1", local_model="gemma4:e4b"
    )
    replies("from google")
    await say(cog, ALICE, "first")
    await say(cog, BOB, "second")
    first, second = await records()
    assert first.answered_by == "primary"
    assert second.failures == [["google", "budget spent"]]
    assert (second.answered_by, second.outcome) == ("local:gemma4:e4b", "done")
    cog.cog_unload()


async def test_the_overrides_field_is_on_the_settings():
    # make_cog passes overrides through to the settings row, as the test above relies on.
    await make_cog(overrides={"turn_days": 5})
    config = await AIChatSettings.objects.afirst()
    assert config.overrides == {"turn_days": 5}
