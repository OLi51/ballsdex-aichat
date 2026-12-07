"""Nothing the bot sends may ping anyone, and stored messages say names, not mention codes."""

from types import SimpleNamespace

from fakes import BOT_USER, FakeChannel, FakeInteraction, FakeUser, err429, install_gemini, make_cog, replies, say, stored

ALICE = FakeUser(1, "alice")
BOB = FakeUser(123456789012345678, "bob")
MODS = SimpleNamespace(id=223456789012345678, name="Mods")
GENERAL = SimpleNamespace(id=323456789012345678, name="general")


def _assert_no_pings(kwargs):
    mentions = kwargs["allowed_mentions"]
    assert not mentions.everyone and not mentions.users and not mentions.roles and not mentions.replied_user


async def test_replies_never_ping():
    cog = await make_cog()
    replies(f"sure! <@{BOB.id}> <@&{MODS.id}> @everyone")
    channel = FakeChannel()
    await say(cog, ALICE, "ping bob for me", channel)
    content, kwargs = channel.sent[-1]
    _assert_no_pings(kwargs)
    assert "@\u200beveryone" in content  # pagify's escaping stays as a second layer
    cog.cog_unload()


async def test_every_kind_of_reply_is_sent_without_pings():
    # Error and budget lines too: one code path for everything that goes out.
    cog = await make_cog()
    install_gemini(lambda *a: err429(per_day=False))
    channel = FakeChannel()
    await say(cog, ALICE, "hi", channel)
    _assert_no_pings(channel.sent[-1][1])
    cog.cog_unload()


async def test_chat_followups_never_ping():
    cog = await make_cog()
    replies(f"<@{BOB.id}>")
    interaction = FakeInteraction(ALICE)
    await cog.chat.callback(cog, interaction, "hello")
    _assert_no_pings(interaction.log[-1][1])
    cog.cog_unload()


async def test_mentions_are_stored_as_names():
    cog = await make_cog()
    gemini = replies("ok")
    await say(
        cog,
        ALICE,
        f"tell <@{BOB.id}> and <@&{MODS.id}> about <#{GENERAL.id}>, and <@!{BOT_USER.id}> too, <@987654321098765432>",
        mentions=[BOB],
        roles=[MODS],
        channels=[GENERAL],
    )
    expected = "alice: tell @bob and @Mods about #general, and  too, @someone"
    assert gemini.requests[0][1][-1].parts[0].text == expected
    assert (await stored())[0] == ("user", expected)
    cog.cog_unload()


async def test_a_bare_mention_is_ignored():
    cog = await make_cog()
    gemini = replies()
    await say(cog, ALICE, "")
    assert gemini.requests == []
    cog.cog_unload()
