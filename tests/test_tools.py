"""The collection and lookup tools, against stub Ballsdex models."""

import pytest
from bd_models.models import Ball, BallInstance, Player

from aichat.ext.tools import ToolContext, build_tools, dispatch

SPEAKER = 42


async def _world():
    """
    4 released kinds, one retired (disabled) kind the player still owns, one soft-disabled
    (rarity 0) kind, and two kinds whose names overlap ("India" / "British India").
    """
    await BallInstance.objects.all().adelete()
    await Ball.objects.all().adelete()
    await Player.objects.all().adelete()
    player = await Player.objects.acreate(discord_id=SPEAKER)
    # British India is created first on purpose: a plain "contains, first row" lookup picks it for "India".
    await Ball.objects.acreate(country="British India", rarity=3)
    usa = await Ball.objects.acreate(country="United States of America", short_name="USA", rarity=5)
    france = await Ball.objects.acreate(country="France", rarity=1)
    india = await Ball.objects.acreate(country="India", rarity=2)
    retired = await Ball.objects.acreate(country="Retired", rarity=1, enabled=False)
    soft = await Ball.objects.acreate(country="Soft", rarity=0)
    for ball in (usa, france, india, retired, soft):
        await BallInstance.objects.acreate(ball=ball, player=player)
    await BallInstance.objects.acreate(ball=france, player=player, favorite=True)
    return ToolContext(discord_id=SPEAKER, allowed=build_tools(True, True, True)[1])


@pytest.mark.parametrize(
    "args",
    [{}, {"sort_by": "rarest"}, {"favorites_only": True}, {"name": "fr"}, {"specials_only": True}],
)
async def test_collection_totals_ignore_filters_and_sorting(args):
    # 1.5.0 computed the totals from the filtered list: completion changed with sort_by, and a
    # name filter reported the completion of just that name.
    ctx = await _world()
    result = await dispatch("get_my_collection", args, ctx)
    assert result["total_owned"] == 6
    # 4 released kinds owned (USA, France, India, Soft) of 5 released (plus British India).
    assert (result["unique_species"], result["species_available"]) == (4, 5)
    assert result["completion_percent"] == 80.0


async def test_completion_never_counts_retired_kinds():
    # 1.5.0 counted owned retired kinds on top but not underneath, which could exceed 100%.
    ctx = await _world()
    await Ball.objects.filter(country__in=["British India"]).aupdate(enabled=False)
    result = await dispatch("get_my_collection", {}, ctx)
    assert (result["unique_species"], result["species_available"], result["completion_percent"]) == (4, 4, 100.0)


async def test_filtered_list_reports_how_many_kinds_matched():
    ctx = await _world()
    result = await dispatch("get_my_collection", {"name": "a", "limit": 1}, ctx)
    # France, India, USA (by full name) all contain "a"; one row was asked for.
    assert result["matching_species"] == 3 and len(result["results"]) == 1


async def test_a_short_name_from_one_tool_works_in_the_next():
    # The collection shows "USA"; 1.5.0 then searched full names only and found nothing.
    ctx = await _world()
    listed = await dispatch("get_my_collection", {"sort_by": "commonest", "limit": 1}, ctx)
    name = listed["results"][0]["name"]
    assert name == "USA"
    assert (await dispatch("get_my_instances", {"name": name}, ctx))["matched"] == 1
    assert (await dispatch("get_ball_info", {"name": name}, ctx))["name"] == "United States of America"
    assert (await dispatch("search_collectibles", {"name": name}, ctx))["count"] == 1


async def test_lookups_prefer_the_exact_name():
    ctx = await _world()
    assert (await dispatch("get_ball_info", {"name": "India"}, ctx))["name"] == "India"
    assert (await dispatch("get_ball_info", {"name": "india"}, ctx))["name"] == "India"
    assert (await dispatch("get_ball_info", {"name": "Brit"}, ctx))["name"] == "British India"
    # Contains, not starts with: the shortest match wins.
    assert (await dispatch("get_ball_info", {"name": "ndi"}, ctx))["name"] == "India"


async def test_lookups_never_reveal_disabled_kinds():
    ctx = await _world()
    assert await dispatch("get_ball_info", {"name": "Retired"}, ctx) == {"found": False}
    assert await dispatch("get_ball_info", {"name": "  "}, ctx) == {"found": False}
