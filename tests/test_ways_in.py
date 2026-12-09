"""2.0.0, the ways in: replies to the AI without a ping, mentions, DMs and their modes."""

import asyncio
from types import SimpleNamespace

import discord
import pytest
from fakes import BOT_USER, FakeChannel, FakeInteraction, FakeUser, make_cog, replies, say, sent_message, texts

import aichat.ext.cog as cog_mod
from aichat.models import Turn

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")


async def ways_in():
    return [t.way_in async for t in Turn.objects.order_by("created_at", "pk")]


# ---------------- replies ----------------


async def test_a_reply_to_the_ai_is_answered_without_a_ping():
    cog = await make_cog()
    gemini = replies("sure")
    channel = FakeChannel()
    await say(cog, ALICE, "hi", channel)
    await say(cog, ALICE, "and another thing", channel, mention_bot=False, reply_to=channel.messages[0])
    assert len(gemini.requests) == 2 and channel.texts == ["sure", "sure"]
    assert await ways_in() == ["mention", "reply"]
    cog.cog_unload()


async def test_a_reply_to_an_ai_message_from_before_a_restart_is_answered():
    cog = await make_cog()
    replies("Blue, because it's calm. I like it a lot.")
    channel = FakeChannel()
    await say(cog, ALICE, "favourite colour?", channel)
    replies("Sure")
    await say(cog, ALICE, "and yours?", channel)
    cog.cog_unload()
    old_long, old_short = channel.messages

    restarted = cog_mod.AIChat(cog.bot)  # remembers nothing it sent
    gemini = replies("Because it's calm.")
    await say(restarted, ALICE, "why?", channel, mention_bot=False, reply_to=old_long)
    await say(restarted, ALICE, "really?", channel, mention_bot=False, reply_to=old_short)
    assert len(gemini.requests) == 2 and await ways_in() == ["mention", "mention", "reply", "reply"]

    # A spawn's line that happens to sit inside an AI reply isn't one, nor is a cut part of one.
    for text in ("Blue", "Sure!"):
        await say(restarted, ALICE, "mine!", channel, mention_bot=False, reply_to=sent_message(text))
    assert len(gemini.requests) == 2
    restarted.cog_unload()


async def test_a_reply_to_the_bots_other_messages_is_not_a_chat():
    # A spawn or a catch message is the bot's too, and people reply to those among themselves.
    cog = await make_cog()
    gemini = replies()
    spawn = sent_message("A wild melody appeared!")
    await say(cog, ALICE, "mine!", mention_bot=False, reply_to=spawn)
    assert gemini.requests == []
    cog.cog_unload()


async def test_replies_and_mentions_can_each_be_switched_off():
    cog = await make_cog(answer_replies=False)
    gemini = replies()
    channel = FakeChannel()
    await say(cog, ALICE, "hi", channel)
    await say(cog, ALICE, "no ping", channel, mention_bot=False, reply_to=channel.messages[0])
    assert len(gemini.requests) == 1
    # With the ping, it's still a mention.
    await say(cog, ALICE, "with a ping", channel, reply_to=channel.messages[0])
    assert len(gemini.requests) == 2

    cog = await make_cog(answer_mentions=False)
    gemini = replies()
    await say(cog, ALICE, "hi")
    assert gemini.requests == []
    cog.cog_unload()


async def test_a_reply_to_an_older_ai_message_says_which():
    cog = await make_cog()
    gemini = replies("ok")
    channel = FakeChannel()
    await say(cog, ALICE, "first", channel)
    await say(cog, BOB, "second", channel)
    older, latest = channel.messages
    await say(cog, ALICE, "about the latest", channel, mention_bot=False, reply_to=latest)
    await say(cog, ALICE, "about the older one", channel, mention_bot=False, reply_to=older)
    assert texts(gemini.requests[2][1])[-1] == "alice: about the latest"
    assert texts(gemini.requests[3][1])[-1] == 'alice: (replying to your earlier message: "ok")\nabout the older one'
    cog.cog_unload()


async def test_a_mention_in_a_reply_to_someone_else_carries_their_message(monkeypatch):
    monkeypatch.setattr(cog_mod, "QUOTE_CHARS", 20)
    cog = await make_cog()
    gemini = replies()
    bobs = sent_message("I think the rarest one is the golden melody, by far", author=BOB)
    await say(cog, ALICE, "is that right?", reply_to=bobs)
    assert texts(gemini.requests[0][1])[-1] == 'alice: (replying to bob: "I think the rarest…")\nis that right?'
    cog.cog_unload()


async def test_a_reply_to_a_chat_command_answer_is_answered():
    cog = await make_cog()
    gemini = replies("hello")
    interaction = FakeInteraction(ALICE)
    await cog.chat.callback(cog, interaction, "hi")
    assert interaction.log[-1][1]["wait"] is True
    [answer] = list(cog._sent)
    reply_to = sent_message("hello")
    reply_to.id = answer
    await say(cog, ALICE, "thanks", mention_bot=False, reply_to=reply_to)
    assert len(gemini.requests) == 2
    cog.cog_unload()


# ---------------- DMs ----------------


@pytest.mark.parametrize("mode, answered", [("plain", True), ("command", False), ("off", False)])
async def test_plain_dms_follow_the_dm_mode(mode, answered):
    cog = await make_cog(dm_mode=mode)
    gemini = replies()
    await say(cog, ALICE, "hi in a dm", guild=False, mention_bot=False)
    assert bool(gemini.requests) is answered
    cog.cog_unload()


async def test_chat_in_dms_is_refused_when_dms_are_off():
    cog = await make_cog(dm_mode="off")
    gemini = replies()
    interaction = FakeInteraction(ALICE, guild_id=None)
    await cog.chat.callback(cog, interaction, "hi")
    assert interaction.log == [("response", {"content": "I don't chat in DMs, only on servers.", "ephemeral": True})]
    assert gemini.requests == []

    cog = await make_cog(dm_mode="command")
    interaction = FakeInteraction(ALICE, guild_id=None)
    await cog.chat.callback(cog, interaction, "hi")
    assert len(gemini.requests) == 1
    cog.cog_unload()


class FakeShard:
    def __init__(self, intents, log):
        self.intents = intents
        self.log = log

    async def reconnect(self):
        # What the fresh IDENTIFY would send.
        self.log.append(self.intents.value)


def gateway(bot, shards=1):
    intents = discord.Intents(guilds=True, guild_messages=True, emojis_and_stickers=True, message_content=True)
    log = []
    bot._connection = SimpleNamespace(_intents=intents)
    if shards:
        bot.shards = {i: FakeShard(intents, log) for i in range(shards)}
    return intents, log


async def test_plain_dms_reconnect_each_shard_once_with_the_dm_intent(monkeypatch):
    monkeypatch.setattr(cog_mod, "DM_RECONNECT_DELAY", 0)
    cog = await make_cog()
    intents, log = gateway(cog.bot, shards=2)
    replies()
    await cog.cog_load()
    await cog._dm_task
    dm = discord.Intents(dm_messages=True).value
    assert intents.dm_messages and len(log) == 2 and all(value & dm for value in log)
    assert cog.dm_status == cog_mod.DM_WAITING  # the intent alone proves nothing
    await say(cog, ALICE, "hi")
    assert cog.dm_status == cog_mod.DM_WAITING  # a server message isn't a DM
    await say(cog, ALICE, "hi in a dm", guild=False, mention_bot=False)
    assert cog.dm_status == cog_mod.DM_RECEIVED
    assert len(log) == 2  # not again
    cog.cog_unload()


async def test_no_reconnect_unless_plain_dms_are_wanted(monkeypatch):
    monkeypatch.setattr(cog_mod, "DM_RECONNECT_DELAY", 0)
    cog = await make_cog(dm_mode="command")
    intents, log = gateway(cog.bot)
    replies()
    await cog.cog_load()
    await say(cog, ALICE, "hi")
    assert cog._dm_task is None and not intents.dm_messages and log == []
    cog.cog_unload()


async def test_a_bot_that_cannot_reconnect_says_so(monkeypatch, caplog):
    monkeypatch.setattr(cog_mod, "DM_RECONNECT_DELAY", 0)
    cog = await make_cog()
    intents, _ = gateway(cog.bot, shards=0)
    await cog.cog_load()
    await cog._dm_task
    assert not intents.dm_messages and cog.dm_status.startswith("not received")
    assert any("DM messages intent" in r.getMessage() for r in caplog.records)
    cog.cog_unload()


async def test_a_bot_that_already_has_the_intent_is_left_alone():
    cog = await make_cog()
    intents, log = gateway(cog.bot)
    intents.dm_messages = True
    await cog.cog_load()
    await asyncio.sleep(0)
    assert cog._dm_task is None and cog.dm_status == cog_mod.DM_WAITING and log == []
    cog.cog_unload()


def test_the_fake_bot_is_the_bot_user():
    assert sent_message("x").author is BOT_USER
