"""2.0.0: Advanced's Messages and touches. The bot's texts, its reactions, and small things about how it answers."""

import asyncio
import base64

from fakes import FakeChannel, FakeInteraction, FakeMessage, FakeResponse, FakeUser, call, install_gemini, make_cog, say

from aichat import overrides
from aichat.models import AIChatSettings, Provider, Route, Step
from aichat.presets import IMAGE, OPENAI

ALICE = FakeUser(1, "alice")
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


async def _set(**changed):
    await AIChatSettings.objects.aupdate(overrides=changed)


async def test_every_text_is_an_item_and_an_emptied_one_is_the_default():
    for name, (_, default, _) in overrides.MESSAGES.items():
        assert overrides.KNOBS[f"text.{name}"].default == default
    overrides.use(None)
    assert overrides.message("cooldown", seconds=3) == "Give me a moment to catch up — try again in 3s."
    overrides.use(AIChatSettings(overrides={"text.cooldown": "Slow down, {seconds} s to go.", "text.forgotten": " "}))
    assert overrides.message("cooldown", seconds=3) == "Slow down, 3 s to go."
    assert overrides.message("forgotten") == "Alright, clean slate!"


async def test_a_changed_text_is_what_chat_says():
    cog = await make_cog()
    await _set(**{"text.say_something": "Go on, say it.", "text.forgotten": "Gone."})
    interaction = FakeInteraction(ALICE)
    await cog.chat.callback(cog, interaction, "   ")
    await cog.forget.callback(cog, FakeInteraction(ALICE))
    assert interaction.log == [("response", {"content": "Go on, say it.", "ephemeral": True})]
    cog.cog_unload()


async def test_the_cooldown_reaction_is_the_owners_or_none():
    cog = await make_cog(user_cooldown_seconds=60)
    install_gemini(lambda *a: FakeResponse(text="hi"))
    await _set(cooldown_reaction="🐢")
    await say(cog, ALICE, "one")
    second = await say(cog, ALICE, "two")
    assert second.reactions == ["🐢"]
    await _set(cooldown_reaction="")
    third = await say(cog, ALICE, "three")
    assert third.reactions == []
    cog.cog_unload()


async def test_the_working_reaction_is_put_on_and_taken_off():
    cog = await make_cog()
    seen = []
    message = None

    def script(*a):
        seen.append(list(message.reactions))
        return FakeResponse(text="hi")

    install_gemini(script)
    await _set(working_reaction="💭")
    channel = FakeChannel()
    message = FakeMessage(ALICE, channel, "hello")
    await cog.on_message(message)
    assert seen == [["💭"]] and message.reactions == [] and channel.texts == ["hi"]
    cog.cog_unload()


async def test_typing_can_be_switched_off():
    cog = await make_cog()
    install_gemini(lambda *a: FakeResponse(text="hi"))
    channel = FakeChannel()
    typed = []
    original = channel.typing
    channel.typing = lambda: typed.append(1) or original()
    await say(cog, ALICE, "hello", channel=channel)
    await _set(typing=False)
    await say(cog, FakeUser(2, "bob"), "hello", channel=channel)
    assert typed == [1] and channel.texts == ["hi", "hi"]
    cog.cog_unload()


async def test_an_answer_can_be_a_reply_to_the_message():
    cog = await make_cog()
    install_gemini(lambda *a: FakeResponse(text="hi"))
    channel = FakeChannel()
    plain = await say(cog, ALICE, "hello", channel=channel)
    await _set(reply_as_reply=True)
    asked = await say(cog, FakeUser(2, "bob"), "hello", channel=channel)
    assert "reference" not in channel.sent[0][1]
    reference = channel.sent[1][1]["reference"]
    assert reference.message is asked and reference.fail_if_not_exists is False and plain is not asked
    assert channel.sent[1][1]["allowed_mentions"].replied_user is False  # no ping
    cog.cog_unload()


async def test_a_server_can_be_left_alone():
    cog = await make_cog()
    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await _set(servers_off="1; 2")  # the fake messages' server is 1
    channel = FakeChannel()
    await say(cog, ALICE, "hello", channel=channel)
    interaction = FakeInteraction(ALICE, guild_id=1)
    await cog.chat.callback(cog, interaction, "hello")
    assert channel.sent == [] and gemini.requests == []
    assert interaction.log == [("response", {"content": "I don't chat on this server.", "ephemeral": True})]
    await say(cog, ALICE, "hello in a dm", channel=channel, guild=False, mention_bot=False)
    assert channel.texts == ["hi"]  # DMs aren't a server's
    cog.cog_unload()


async def test_a_server_can_have_its_own_personality():
    cog = await make_cog(personality="Be calm.")
    gemini = install_gemini(lambda *a: FakeResponse(text="hi"))
    await _set(personality_by_server={"1": "Speak like a pirate."})
    await say(cog, ALICE, "hello")
    await say(cog, FakeUser(2, "bob"), "hello in a dm", guild=False, mention_bot=False)
    there, dm = (request[2].system_instruction for request in gemini.requests)
    assert "Speak like a pirate." in there and "Be calm." not in there
    assert "Be calm." in dm and "pirate" not in dm
    assert overrides.read("personality_by_server", {"1": "x"}) == {"1": "x"}
    for bad in ({"general": "x"}, {"1": 5}):
        try:
            overrides.read("personality_by_server", bad)
        except overrides.Invalid:
            continue
        raise AssertionError(bad)
    cog.cog_unload()


async def test_a_picture_can_be_posted_as_a_spoiler(servers):
    server = servers(lambda *a: {"data": [{"b64_json": base64.b64encode(PNG).decode()}]})
    cog = await make_cog()
    provider = await Provider.objects.acreate(name="art", kind=OPENAI, base_url=server.url + "/v1")
    route = await Route.objects.aget(capability=IMAGE)
    route.enabled = True
    route.working_message = False
    await route.asave()
    await Step.objects.acreate(route=route, provider=provider, model="sd", settings={})
    await _set(media_spoiler=True)

    def script(model, contents, config, n):
        if n == 1:
            return FakeResponse(calls=[call("make_image", prompt="a cat")])
        return FakeResponse(text="Here it comes!")

    install_gemini(script)
    channel = FakeChannel()
    await say(cog, ALICE, "draw me a cat", channel=channel)
    await asyncio.gather(*list(cog.media.tasks))
    assert channel.sent[1][1]["file"].filename == "SPOILER_image.png"
    cog.cog_unload()
