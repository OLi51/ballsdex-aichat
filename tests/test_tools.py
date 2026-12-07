"""The collection and lookup tools, against stub Ballsdex models."""

import datetime

import pytest
from bd_models.models import Ball, BallInstance, Player, Special
from django.utils import timezone

from aichat.ext.tokens import data_tokens
from aichat.ext.tools import ToolContext, build_tools, dispatch, shrink_result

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


# ---------------- 1.6.0: lean results and row limits ----------------


async def test_copies_only_carry_the_fields_that_say_something():
    ctx = await _world()
    result = await dispatch("get_my_instances", {"name": "France"}, ctx)
    plain, favorite = sorted(result["results"], key=lambda r: "favorite" in r)
    assert set(plain) == {"id", "name", "attack", "health", "attack_bonus", "health_bonus", "rarity", "caught"}
    assert favorite["favorite"] is True
    # A date, not a 32-character timestamp: on Gemma every digit is a token.
    assert len(plain["caught"]) == 10


async def test_rarity_is_rounded():
    ctx = await _world()
    await Ball.objects.filter(country="France").aupdate(rarity=0.1 + 0.2)
    assert (await dispatch("get_ball_info", {"name": "France"}, ctx))["rarity"] == 0.3


async def test_events_list_the_live_ones_first_and_keep_finished_ones_short():
    await Special.objects.all().adelete()
    now = timezone.now()
    day = datetime.timedelta(days=1)
    await Special.objects.acreate(name="Old", catch_phrase="was fun", start_date=now - 9 * day, end_date=now - 8 * day)
    await Special.objects.acreate(name="Live", catch_phrase="go go", start_date=now - 3 * day, end_date=now + day)
    await Special.objects.acreate(name="Soon", catch_phrase="wait", start_date=now + 2 * day, end_date=None, tradeable=False)
    ctx = ToolContext(discord_id=SPEAKER, allowed=build_tools(True, True, True)[1])
    result = await dispatch("list_special_events", {}, ctx)
    assert [e["name"] for e in result["events"]] == ["Live", "Soon", "Old"]
    live, soon, old = result["events"]
    assert live["catch_phrase"] == "go go" and "catch_phrase" not in old
    assert "ends" not in soon and soon["tradeable"] is False
    assert live["ends"].endswith(" UTC") and len(live["ends"]) == len("2026-12-07 22:47 UTC")


def test_row_limits_follow_the_profile_and_tolerate_odd_numbers():
    ctx = ToolContext(discord_id=SPEAKER, rows_default=10, rows_max=30)
    assert [ctx.rows(v) for v in (None, 100, 0, "5", 25.0, "lots")] == [10, 30, 1, 5, 25, 10]


async def test_lists_never_pass_the_row_limit():
    ctx = await _world()
    ctx.rows_default, ctx.rows_max = 1, 2
    assert len((await dispatch("get_my_collection", {}, ctx))["results"]) == 1
    assert len((await dispatch("get_my_collection", {"limit": 50}, ctx))["results"]) == 2
    assert len((await dispatch("search_collectibles", {"limit": 50}, ctx))["results"]) == 2


def test_a_result_too_big_keeps_its_first_rows_and_says_how_many_went():
    rows = [{"name": f"Card {i}", "count": i} for i in range(200)]
    result = {"matched": 200, "results": rows}
    assert shrink_result(result, 100_000) is result
    cut = shrink_result(result, 300)
    assert 0 < len(cut["results"]) < 200 and cut["truncated"] == 200 - len(cut["results"])
    assert cut["results"] == rows[: len(cut["results"])]
    assert data_tokens(cut) <= 300
    assert "error" in shrink_result(result, 5)
    assert "error" in shrink_result({"text": "x" * 5_000}, 100)
