"""2.0.0: the owner's facts as items, sent always, looked up when asked, or off."""

from types import SimpleNamespace

from fakes import FakeResponse, FakeUser, call, install_gemini, make_cog, say

from aichat.ext.decide import questions, read_plan
from aichat.ext.tools import ToolContext, build_tools, dispatch
from aichat.models import Fact

ALICE = FakeUser(1, "alice")
FACTS = [
    {"title": "Earning coins", "text": "Coins come from /daily, 50 a day."},
    {"title": "Server rules", "text": "No spam in #general."},
]


def ctx():
    return ToolContext(discord_id=1, allowed={"look_up_facts"}, facts=FACTS)


async def test_a_fact_is_found_by_its_title():
    assert await dispatch("look_up_facts", {"title": "Earning coins"}, ctx()) == {"results": [FACTS[0]]}
    assert await dispatch("look_up_facts", {"title": "server RULES"}, ctx()) == {"results": [FACTS[1]]}


async def test_a_title_close_enough_still_finds_it():
    assert (await dispatch("look_up_facts", {"title": "rules"}, ctx()))["results"] == [FACTS[1]]
    assert (await dispatch("look_up_facts", {"title": "coins please"}, ctx()))["results"] == [FACTS[0]]


async def test_an_unknown_title_gets_the_list_of_titles():
    result = await dispatch("look_up_facts", {"title": "weather"}, ctx())
    assert result["titles"] == ["Earning coins", "Server rules"] and "results" not in result
    assert (await dispatch("look_up_facts", {}, ctx()))["titles"] == ["Earning coins", "Server rules"]


def test_the_titles_are_in_the_declaration_and_the_texts_are_not():
    decls, allowed = build_tools(False, False, fact_titles=("Earning coins", "Server rules"))
    [decl] = [d for d in decls if d.name == "look_up_facts"]
    assert "Earning coins; Server rules" in decl.description and "/daily" not in decl.description
    assert decl.parameters_json_schema["properties"]["title"]["enum"] == ["Earning coins", "Server rules"]
    assert "look_up_facts" in allowed
    assert "look_up_facts" not in build_tools(False, False)[1]


async def test_always_facts_go_in_the_prompt_and_asked_ones_are_a_lookup():
    cog = await make_cog()
    await Fact.objects.acreate(title="Basics", text="Catch with /catch.", mode="always", position=1)
    await Fact.objects.acreate(title="Earning coins", text="Coins come from /daily.", mode="asked", position=2)
    await Fact.objects.acreate(title="Secret", text="Not yet announced.", mode="off", position=3)

    def script(model, contents, config, n):
        if n == 1:
            return FakeResponse(calls=[call("look_up_facts", title="Earning coins")])
        return FakeResponse(text="Use /daily!")

    gemini = install_gemini(script)
    await say(cog, ALICE, "how do I get coins?")
    first_config = gemini.requests[0][2]
    assert "Catch with /catch." in first_config.system_instruction
    prompt = first_config.system_instruction
    assert "/daily" not in prompt and "Not yet announced" not in prompt
    names = [d.name for d in first_config.tools[0].function_declarations]
    assert "look_up_facts" in names
    response = gemini.requests[1][1][-1].parts[0].function_response.response
    assert response == {"results": [{"title": "Earning coins", "text": "Coins come from /daily."}]}
    cog.cog_unload()


async def test_without_asked_facts_there_is_no_lookup():
    cog = await make_cog()
    await Fact.objects.acreate(title="Basics", text="Catch with /catch.", mode="always")
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, ALICE, "hi")
    names = [d.name for d in gemini.requests[0][2].tools[0].function_declarations]
    assert "look_up_facts" not in names
    cog.cog_unload()


def test_lookup_planning_offers_the_notes_only_when_there_are_some():
    with_notes = questions({"get_my_collection", "look_up_facts"})["lookup"]["criteria"]
    without = questions({"get_my_collection"})["lookup"]["criteria"]
    assert "notes" in with_notes and "notes" not in without


def test_lookup_planning_leaves_the_title_to_function_calling():
    answers = {"lookup": SimpleNamespace(choice="notes", confidence=0.97)}
    plan = read_plan(answers, {"look_up_facts"}, 30)
    assert plan.tools and plan.lookup is None and "function calling" in plan.reason
