import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import timezone as dt_timezone
from functools import lru_cache
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import quote, urlsplit

import aiohttp  # always there: discord.py depends on it

from django.db.models import Count, F, Max, Q
from django.db.models.functions import Length
from django.utils import timezone
from google.genai import types

from bd_models.models import Ball, BallInstance, Special
from bd_models.models import Player as PlayerModel
from settings.models import settings

from .. import overrides
from ..addresses import resolve_secret
from ..models import DailyUsage, Status
from ..overrides import TOOL_DESCRIPTIONS
from ..presets import IMAGE, SONG, SPEECH
from .quota import quota_day
from .tokens import data_tokens

log = logging.getLogger("ballsdex.packages.aichat")


@dataclass
class ToolContext:
    """
    Per-request context threaded into tool calls.

    - `discord_id` is bound by the cog to whoever is actually talking, so the model can never
      ask to see someone else's collection just by naming their user ID.
    - `allowed` is the set of tool names the owner has enabled for this request. dispatch()
      refuses anything outside it, so even a hallucinated call to a disabled tool is a no-op.
    """

    discord_id: int
    allowed: set[str] = field(default_factory=set)
    pending_attachment: Path | None = None
    # How many rows a list tool returns when the model doesn't say, and the most it may ask for.
    # Set from the profile: Gemma's small token caps need much shorter lists than Gemini's.
    rows_default: int = 25
    rows_max: int = 100
    # The bot's own slash commands, {"command": "/name", "description": ...}, read from its command
    # tree by the cog (1.9.0). Empty leaves list_bot_commands out.
    commands: list[dict] = field(default_factory=list)
    # The owner's facts marked "When asked" (2.0.0), {"title": ..., "text": ...}, for look_up_facts.
    facts: list[dict] = field(default_factory=list)
    # Media (2.0.0): the cog's answer to make_image, make_song and say_aloud, given the kind and what
    # the model asked for. It checks the route's guards and queues the job (media.MediaDesk.ask).
    media: Callable[[str, dict], Awaitable[dict]] | None = None

    def rows(self, limit, default: int | None = None, cap: int | None = None) -> int:
        """The model's `limit`, or the default, kept within 1 and the cap. Tolerates 25.0 and "25"."""
        default = self.rows_default if default is None else default
        cap = self.rows_max if cap is None else cap
        try:
            wanted = int(limit) if limit is not None else default
        except (TypeError, ValueError):
            wanted = default
        return max(1, min(wanted, cap))


def _name_matches(name: str, prefix: str = "") -> Q:
    """
    Collectibles whose full name OR short name contains `name`.

    The tools show a collectible by its short name when it has one, so the model naturally asks
    the next tool about it by that name. Matching only the full name made those follow-ups find
    nothing (ask about "USA", search "United States of America").
    """
    return Q(**{f"{prefix}country__icontains": name}) | Q(**{f"{prefix}short_name__icontains": name})


async def _find_ball(name: str) -> Ball | None:
    """
    The released collectible `name` most plausibly means: an exact name, then a name that starts
    with it, then one that contains it — the shortest first within each.

    A bare "contains, first row" picked by database order, so "India" could answer with "British
    India" simply because it was created first.
    """
    name = (name or "").strip()
    if not name:
        return None
    # enabled_objects only: never leak stats or artwork for disabled / unreleased collectibles.
    released = Ball.enabled_objects.all()
    exact = await released.filter(Q(country__iexact=name) | Q(short_name__iexact=name)).order_by("pk").afirst()
    if exact:
        return exact
    for matches in (
        Q(country__istartswith=name) | Q(short_name__istartswith=name),
        _name_matches(name),
    ):
        ball = await released.filter(matches).order_by(Length("country"), "pk").afirst()
        if ball:
            return ball
    return None


# Which axis the model wants the collection ranked by. Remember `Ball.rarity` is a spawn
# WEIGHT: a lower number means the collectible spawns less often, i.e. is rarer — so "rarest"
# sorts ascending, not descending.
COLLECTION_SORTS = {
    "count": "-count",
    "rarest": "ball__rarity",
    "commonest": "-ball__rarity",
    "recent": "-latest_catch",
    "oldest": "latest_catch",
    "strongest": "-ball__attack",
    "toughest": "-ball__health",
}
MAX_COLLECTION_ROWS = 100
# list_bot_commands describes this many commands at most; a longer list is names only.
COMMANDS_WITH_DESCRIPTIONS = 15
# search_collectibles lists the whole game, not the speaker's own: shorter lists suit it.
SEARCH_ROWS = (15, 25)


def _day(moment) -> str | None:
    """A catch time as a date: 2026-12-07 costs 9 tokens on Gemma, a full timestamp 26."""
    return moment.date().isoformat() if moment else None


def _minute(moment) -> str | None:
    """An event boundary to the minute, in UTC: whether it ends tonight matters, seconds don't."""
    return moment.astimezone(dt_timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if moment else None


def _rarity(value: float | None) -> float | None:
    """Spawn weights are floats like 0.30000000000000004; three significant digits say the same."""
    if value is None:
        return None
    return float(f"{value:.3g}")


async def get_my_collection(
    ctx: ToolContext,
    sort_by: str = "count",
    limit: int | None = None,
    name: str | None = None,
    specials_only: bool = False,
    favorites_only: bool = False,
) -> dict:
    """Species-level summary: one row per kind of collectible, with how many the player owns."""
    try:
        player = await PlayerModel.objects.aget(discord_id=ctx.discord_id)
    except PlayerModel.DoesNotExist:
        return {
            "total_owned": 0,
            "unique_species": 0,
            "species_available": 0,
            "completion_percent": 0.0,
            "specials_owned": 0,
            "favorites_owned": 0,
            "matching_species": 0,
            "sorted_by": sort_by,
            "results": [],
            "collectible_name": settings.plural_collectible_name,
        }

    order = COLLECTION_SORTS.get(sort_by, "-count")
    limit = ctx.rows(limit)

    # The default manager already excludes soft-deleted rows, so no explicit `deleted` filter.
    everything = BallInstance.objects.filter(player=player)
    owned = everything
    if name:
        owned = owned.filter(_name_matches(name, "ball__"))
    if specials_only:
        owned = owned.filter(special__isnull=False)
    if favorites_only:
        owned = owned.filter(favorite=True)

    # Ranking by rarity is only meaningful for collectibles that can actually spawn. A
    # rarity of 0 is the "soft-disabled" convention (still owned/visible, but weight 0 so it
    # can never be rolled) — left in, such an entry would always top the "rarest" list and
    # bury genuinely rare collectibles.
    ranked = owned.filter(ball__rarity__gt=0) if sort_by in ("rarest", "commonest") else owned

    # Grouped DB-side rather than tallying instances in Python: correct at any collection size,
    # and returns only `limit` rows instead of deserializing the whole collection.
    grouped = (
        ranked.values("ball_id", "ball__short_name", "ball__country", "ball__rarity", "ball__attack", "ball__health")
        .annotate(count=Count("id"), latest_catch=Max("catch_date"))
        .order_by(order)
    )
    matching_species = await grouped.acount()
    rows = [row async for row in grouped[:limit]]

    # The totals describe the whole collection, whatever the list below was filtered or sorted by:
    # they used to be computed from the filtered set, so "completion" changed with sort_by and a
    # name filter reported the completion of that name. Completion counts released kinds only, on
    # both sides of the fraction — a retired kind the player still owns can't push it past 100%.
    released = Ball.enabled_objects.values("pk")
    total = await everything.acount()
    unique_species = await everything.filter(ball_id__in=released).values("ball_id").distinct().acount()
    species_available = await Ball.enabled_objects.acount()
    specials_owned = await everything.filter(special__isnull=False).acount()
    favorites_owned = await everything.filter(favorite=True).acount()

    return {
        "total_owned": total,
        "unique_species": unique_species,
        "species_available": species_available,
        "completion_percent": round(unique_species / species_available * 100, 1) if species_available else 0.0,
        "specials_owned": specials_owned,
        "favorites_owned": favorites_owned,
        # How many kinds match the filters, so the model knows whether `results` is all of them.
        "matching_species": matching_species,
        "sorted_by": sort_by if sort_by in COLLECTION_SORTS else "count",
        "results": [
            {
                "name": row["ball__short_name"] or row["ball__country"],
                "count": row["count"],
                "rarity": _rarity(row["ball__rarity"]),
                "attack": row["ball__attack"],
                "health": row["ball__health"],
                "last_caught": _day(row["latest_catch"]),
            }
            for row in rows
        ],
        "collectible_name": settings.plural_collectible_name,
    }


# Per-INSTANCE sorting. `attack`/`health` here are the effective values from the core
# manager's with_stats() annotation (base stat adjusted by that individual's bonus roll),
# not the species' base stats.
INSTANCE_SORTS = {
    "recent": "-catch_date",
    "oldest": "catch_date",
    "best_attack": "-attack",
    "best_health": "-health",
    "worst_attack": "attack",
    "worst_health": "health",
    "rarest": "ball__rarity",
}


async def get_my_instances(
    ctx: ToolContext,
    name: str | None = None,
    sort_by: str = "recent",
    limit: int | None = None,
    specials_only: bool = False,
    favorites_only: bool = False,
) -> dict:
    """
    Individual-copy view: each row is one specific collectible the speaker owns, with its own
    ID and stat rolls — the level of detail needed to talk about a *particular* one rather
    than a species in aggregate.
    """
    try:
        player = await PlayerModel.objects.aget(discord_id=ctx.discord_id)
    except PlayerModel.DoesNotExist:
        return {"matched": 0, "sorted_by": sort_by, "results": [], "collectible_name": settings.plural_collectible_name}

    order = INSTANCE_SORTS.get(sort_by, "-catch_date")
    limit = ctx.rows(limit)

    query = BallInstance.objects.with_stats().filter(player=player)
    if name:
        query = query.filter(_name_matches(name, "ball__"))
    if specials_only:
        query = query.filter(special__isnull=False)
    if favorites_only:
        query = query.filter(favorite=True)
    if sort_by == "rarest":
        query = query.filter(ball__rarity__gt=0)  # see get_my_collection for why

    matched = await query.acount()
    # `.values(...)` instead of iterating model instances: with_stats()'s `attack`/`health`
    # annotations collide with BallInstance's own read-only @property of the same names, so
    # materializing an annotated queryset into model instances raises AttributeError on the
    # setattr Django does internally. Dicts sidestep that entirely.
    rows = [
        row
        async for row in query.values(
            "id",
            "ball__short_name",
            "ball__country",
            "ball__rarity",
            "attack",
            "health",
            "attack_bonus",
            "health_bonus",
            "special__name",
            "favorite",
            "tradeable",
            "catch_date",
        ).order_by(order)[:limit]
    ]

    return {
        "matched": matched,
        "sorted_by": sort_by if sort_by in INSTANCE_SORTS else "recent",
        "results": [_instance_row(row) for row in rows],
        "collectible_name": settings.plural_collectible_name,
    }


def _instance_row(row: dict) -> dict:
    """
    One copy, with only the fields that say something: a special, a favorite or an untradeable copy
    is flagged, the ordinary case is left out. Each copy used to carry eight fields of nulls and
    defaults; on a 100-row list that was a third of the tokens.
    """
    entry = {
        # Ballsdex shows instance IDs as uppercase hex, which is how players refer to them.
        "id": f"{row['id']:0X}",
        "name": row["ball__short_name"] or row["ball__country"],
        "attack": row["attack"],
        "health": row["health"],
        "attack_bonus": row["attack_bonus"],
        "health_bonus": row["health_bonus"],
        "rarity": _rarity(row["ball__rarity"]),
        "caught": _day(row["catch_date"]),
    }
    if row["special__name"]:
        entry["special"] = row["special__name"]
    if row["favorite"]:
        entry["favorite"] = True
    if not row["tradeable"]:
        entry["tradeable"] = False
    return entry


async def get_my_balance(ctx: ToolContext) -> dict:
    """
    The speaker's currency balance.

    Only ever offered when the owner has configured a currency (see build_tools) — `Player.money`
    exists on every instance, but an instance that never set `currency_name` has no user-facing
    currency at all, and reporting a number for a thing the game doesn't acknowledge is worse
    than not answering.
    """
    balance = await PlayerModel.objects.filter(discord_id=ctx.discord_id).values_list("money", flat=True).afirst()
    return {
        "balance": balance or 0,
        "currency_name": settings.currency_name,
        "currency_plural": settings.currency_plural,
    }


async def list_bot_commands(ctx: ToolContext, search: str | None = None) -> dict:
    """
    The bot's slash commands with Discord's own descriptions of them (1.9.0).

    Asked "how do I earn more?", a model with no facts about the game made up quests and rewards
    for catching. The command list is what the bot can actually do, and it's public: Discord shows
    it to anyone who types a slash. Staff-only commands are left out by the cog.

    One line a command, "/name: what it does". A long list comes as names only: on a live bot the
    whole list with descriptions was cut to fit a 4K-context model, and the model then talked about
    commands it hadn't been shown.
    """
    rows = ctx.commands
    words = [w for w in (search or "").lower().split() if w]
    if words:
        found = [r for r in rows if any(w in f"{r['command']} {r['description']}".lower() for w in words)]
        # A search that finds nothing gets the whole list: the model's word may just not be the bot's.
        rows = found or rows
    if len(rows) > COMMANDS_WITH_DESCRIPTIONS:
        return {
            "results": [r["command"] for r in rows],
            "count": len(rows),
            "note": "Names only. Search with a word, such as 'trade', to see what those commands do.",
        }
    lines = [f"{r['command']}: {r['description']}" if r["description"] else r["command"] for r in rows]
    return {"results": lines, "count": len(rows)}


async def look_up_facts(ctx: ToolContext, title: str | None = None) -> dict:
    """
    One of the owner's facts marked "When asked" (2.0.0), by its title.

    The titles are in the declaration, so the model knows what there is to look up; the texts cost
    nothing until one is asked for. A title that matches none, or no title, gets the list of titles.
    """
    facts = ctx.facts
    wanted = " ".join((title or "").lower().split())
    found = []
    if wanted:
        found = [f for f in facts if f["title"].lower() == wanted]
        found = found or [f for f in facts if wanted in f["title"].lower() or f["title"].lower() in wanted]
        if not found:
            words = set(wanted.split())
            found = [f for f in facts if words & set(f["title"].lower().split())]
    if found:
        return {"results": [{"title": f["title"], "text": f["text"]} for f in found]}
    return {"titles": [f["title"] for f in facts], "note": "Ask again with one of these titles."}


# The media tools (2.0.0) and what each makes. A call only asks for the file: it is made after the
# reply is sent, and follows it (see media.py).
MEDIA_TOOLS = {"make_image": IMAGE, "make_song": SONG, "say_aloud": SPEECH}


async def _ask_media(ctx: ToolContext, capability: str, args: dict) -> dict:
    if ctx.media is None:
        return {"error": "Making files is off on this server."}
    return await ctx.media(capability, {k: v for k, v in args.items() if v not in (None, "")})


async def make_image(ctx: ToolContext, prompt: str) -> dict:
    return await _ask_media(ctx, IMAGE, {"prompt": prompt})


async def make_song(ctx: ToolContext, prompt: str, lyrics: str | None = None, seconds=None) -> dict:
    return await _ask_media(ctx, SONG, {"prompt": prompt, "lyrics": lyrics, "seconds": seconds})


async def say_aloud(ctx: ToolContext, text: str) -> dict:
    return await _ask_media(ctx, SPEECH, {"text": text})


async def list_special_events() -> dict:
    """
    Every non-hidden special event, each flagged as currently active or not.

    `enabled_objects` is core's own hidden=False manager, so events the owner deliberately hid are
    never listed — that's the one hard boundary. Everything else is returned with an `active` flag
    rather than filtered out, so the AI can answer "what's on now?" and "did I miss it?" from one
    call, and can say when a past event ran instead of pretending it never existed.

    `active` uses the same window core uses to decide what can actually spawn
    (countryball.py::get_random_special): a null start or end date means unbounded, and is left out.
    """
    now = timezone.now()
    events = []
    async for ev in Special.enabled_objects.values(
        "name", "emoji", "catch_phrase", "tradeable", "start_date", "end_date"
    ).order_by("-start_date"):
        # Obtainable right now: the only field that matters for "what event is on?".
        active = (ev["start_date"] is None or ev["start_date"] <= now) and (
            ev["end_date"] is None or ev["end_date"] >= now
        )
        event = {"name": ev["name"], "emoji": ev["emoji"], "active": active}
        if ev["start_date"]:
            event["starts"] = _minute(ev["start_date"])
        if ev["end_date"]:
            event["ends"] = _minute(ev["end_date"])
        # The catch phrase is flavour for an event someone can still catch; for a finished one it
        # only costs tokens.
        if active and ev["catch_phrase"]:
            event["catch_phrase"] = ev["catch_phrase"]
        if not ev["tradeable"]:
            event["tradeable"] = False
        events.append(event)
    # Active ones first, so a list cut to fit a token cap loses the oldest finished events.
    events.sort(key=lambda e: not e["active"])
    return {"count": len(events), "active_count": sum(e["active"] for e in events), "events": events}


async def get_ball_info(name: str) -> dict:
    ball = await _find_ball(name)
    if not ball:
        return {"found": False}
    info = {
        "found": True,
        "name": ball.country,
        "rarity": _rarity(ball.rarity),
        "health": ball.health,
        "attack": ball.attack,
        "ability": ball.capacity_name,
        "ability_description": ball.capacity_description,
        "tradeable": ball.tradeable,
    }
    if ball.credits:
        info["credits"] = ball.credits
    return info


async def search_collectibles(ctx: ToolContext, name: str | None = None, limit: int | None = None) -> dict:
    # enabled_objects only, same leak protection as get_ball_info.
    query = Ball.enabled_objects.all()
    if name:
        query = query.filter(_name_matches(name))
    default, cap = _search_rows(ctx.rows_default, ctx.rows_max)
    limit = ctx.rows(limit, default, cap)
    matched = await query.acount()
    results = [
        {"name": ball.country, "rarity": _rarity(ball.rarity), "ability": ball.capacity_name}
        async for ball in query.order_by("rarity", "pk")[:limit]
    ]
    return {"count": len(results), "matched": matched, "results": results}


def _search_rows(rows_default: int, rows_max: int) -> tuple[int, int]:
    return min(SEARCH_ROWS[0], rows_default), min(SEARCH_ROWS[1], rows_max)


async def get_ball_image(ctx: ToolContext, name: str) -> dict:
    ball = await _find_ball(name)
    if not ball or not ball.collection_card:
        return {"found": False}
    ctx.pending_attachment = Path(ball.collection_card.path)
    return {"found": True, "name": ball.country}


# --- Tool declarations, built per request: the row limits in them come from the profile ---
#
# Every request re-sends these, and Gemma counts them against a 16K-token minute, so they say what
# the model needs to pick and call a tool and no more. The rules that matter most (whose data, what
# `active` and `rarity` mean) stay.


@lru_cache(maxsize=8)
def _decl_collection(rows_default: int, rows_max: int) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name="get_my_collection",
        description=TOOL_DESCRIPTIONS["get_my_collection"],
        parameters_json_schema={
            "type": "object",
            "properties": {
                "sort_by": {
                    "type": "string",
                    "enum": sorted(COLLECTION_SORTS),
                    "description": "count: most copies (default). rarest/commonest: by rarity. "
                    "recent/oldest: by last catch. strongest/toughest: by attack/health.",
                },
                "limit": {"type": "integer", "description": f"Rows, 1-{rows_max}, default {rows_default}."},
                "name": {"type": "string", "description": "Only kinds whose name contains this."},
                "specials_only": {"type": "boolean", "description": "Only special/event copies."},
                "favorites_only": {"type": "boolean", "description": "Only favorites."},
            },
        },
    )


@lru_cache(maxsize=8)
def _decl_instances(rows_default: int, rows_max: int) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name="get_my_instances",
        description=TOOL_DESCRIPTIONS["get_my_instances"],
        parameters_json_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Only copies whose name contains this."},
                "sort_by": {
                    "type": "string",
                    "enum": sorted(INSTANCE_SORTS),
                    "description": "recent (default)/oldest: by catch date. best_/worst_attack, "
                    "best_/worst_health: by this copy's stats. rarest: by rarity.",
                },
                "limit": {"type": "integer", "description": f"Rows, 1-{rows_max}, default {rows_default}."},
                "specials_only": {"type": "boolean", "description": "Only special/event copies."},
                "favorites_only": {"type": "boolean", "description": "Only favorites."},
            },
        },
    )


_DECL_BALANCE = types.FunctionDeclaration(
    name="get_my_balance",
    description=TOOL_DESCRIPTIONS["get_my_balance"],
    parameters_json_schema={"type": "object", "properties": {}},
)

_DECL_EVENTS = types.FunctionDeclaration(
    name="list_special_events",
    description=TOOL_DESCRIPTIONS["list_special_events"],
    parameters_json_schema={"type": "object", "properties": {}},
)

_DECL_COMMANDS = types.FunctionDeclaration(
    name="list_bot_commands",
    description=TOOL_DESCRIPTIONS["list_bot_commands"],
    parameters_json_schema={
        "type": "object",
        "properties": {
            "search": {"type": "string", "description": "Optional words to look for, such as 'trade'."}
        },
    },
)

_DECL_BALL_INFO = types.FunctionDeclaration(
    name="get_ball_info",
    description=TOOL_DESCRIPTIONS["get_ball_info"],
    parameters_json_schema={
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Its name."}},
        "required": ["name"],
    },
)


@lru_cache(maxsize=8)
def _decl_search(rows_default: int, rows_max: int) -> types.FunctionDeclaration:
    default, cap = _search_rows(rows_default, rows_max)
    return types.FunctionDeclaration(
        name="search_collectibles",
        description=TOOL_DESCRIPTIONS["search_collectibles"],
        parameters_json_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name fragment, optional."},
                "limit": {"type": "integer", "description": f"Rows, 1-{cap}, default {default}."},
            },
        },
    )


_DECL_IMAGE = types.FunctionDeclaration(
    name="get_ball_image",
    description=TOOL_DESCRIPTIONS["get_ball_image"],
    parameters_json_schema={
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Its name."}},
        "required": ["name"],
    },
)

def _decl_facts(titles: tuple[str, ...], short: bool = False) -> types.FunctionDeclaration:
    key = "tool_short.look_up_facts" if short else "tool.look_up_facts"
    description = overrides.fill(overrides.value(key).strip() or overrides.DEFAULTS[key], titles="; ".join(titles))
    return types.FunctionDeclaration(
        name="look_up_facts",
        description=description,
        parameters_json_schema={
            "type": "object",
            "properties": {"title": {"type": "string", "enum": list(titles)}},
            "required": ["title"],
        },
    )


_DECL_MAKE_IMAGE = types.FunctionDeclaration(
    name="make_image",
    description=TOOL_DESCRIPTIONS["make_image"],
    parameters_json_schema={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The picture, described in English in one or two sentences: subject, style, mood.",
            }
        },
        "required": ["prompt"],
    },
)

_DECL_MAKE_SONG = types.FunctionDeclaration(
    name="make_song",
    description=TOOL_DESCRIPTIONS["make_song"],
    parameters_json_schema={
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "Genre, mood and instruments, in English, comma-separated."},
            "lyrics": {"type": "string", "description": "The words to sing, if any. Leave out for an instrumental."},
            "seconds": {"type": "integer", "description": "How long, if they said."},
        },
        "required": ["prompt"],
    },
)

_DECL_SAY_ALOUD = types.FunctionDeclaration(
    name="say_aloud",
    description=TOOL_DESCRIPTIONS["say_aloud"],
    parameters_json_schema={
        "type": "object",
        "properties": {"text": {"type": "string", "description": "Exactly what to say."}},
        "required": ["text"],
    },
)

_MEDIA_DECLS = {IMAGE: _DECL_MAKE_IMAGE, SONG: _DECL_MAKE_SONG, SPEECH: _DECL_SAY_ALOUD}


_CTX_AWARE = {
    "get_my_collection",
    "get_my_instances",
    "get_my_balance",
    "get_ball_image",
    "search_collectibles",
    "list_bot_commands",
    "look_up_facts",
    *MEDIA_TOOLS,
}
_HANDLERS = {
    "list_bot_commands": list_bot_commands,
    "get_my_collection": get_my_collection,
    "get_my_instances": get_my_instances,
    "get_my_balance": get_my_balance,
    "list_special_events": list_special_events,
    "get_ball_info": get_ball_info,
    "search_collectibles": search_collectibles,
    "get_ball_image": get_ball_image,
    "look_up_facts": look_up_facts,
    "make_image": make_image,
    "make_song": make_song,
    "say_aloud": say_aloud,
}

# --- Outside lookups (2.0.0, Advanced) ---
#
# Endpoints of the owner's own that the AI may read, each a lookup, with the address as the owner wrote
# it (overrides._check_outside). GET fills only the parameters they named, after the host and
# URL-encoded. POST (2.0.0) keeps its url fixed and puts the parameters in the owner's body template,
# each one a JSON string, so a value can't add to the body's shape; the owner says the endpoint only
# reads ("reads_only"), and it has a daily cap. Each call is logged and counted in Daily usage as
# "outside:<name>". What comes back is cut to the lookup's `keep` characters.

OUTSIDE_MAX_BYTES = 1024 * 1024


def outside_names() -> set[str]:
    return {item["name"] for item in overrides.outside_lookups()}


# What the model is told first about an edit endpoint (Advanced: Allow edit endpoints).
EDIT_NOTE = (
    "This changes something; it isn't a lookup. Use it only when the person asks for exactly this, and say "
    "what was done. "
)


def _decl_outside(item: dict) -> types.FunctionDeclaration:
    properties = {name: {"type": "string", "description": text} for name, text in item["params"].items()}
    return types.FunctionDeclaration(
        name=item["name"],
        description=(EDIT_NOTE if item.get("edit") else "") + item["description"],
        parameters_json_schema={"type": "object", "properties": properties, "required": sorted(properties)},
    )


def outside_url(template: str, args: dict, params: dict) -> str:
    """The lookup's address with the model's values for its named parameters, each URL-encoded."""
    values = {name: quote(str(args.get(name, "")), safe="") for name in params}
    return overrides.fill(template, **values)


def outside_body(template, args: dict, params: dict):
    """
    A POST lookup's body: the template with the model's values for its named parameters, each a
    string inside a JSON string, or {name: value} for each parameter when there's no template.
    """
    values = {name: str(args.get(name, "")) for name in params}

    def filled(part):
        if isinstance(part, str):
            return overrides.fill(part, **values)
        if isinstance(part, dict):
            return {key: filled(value) for key, value in part.items()}
        if isinstance(part, list):
            return [filled(value) for value in part]
        return part

    return values if template is None else filled(template)


def _outside_key(name: str) -> str:
    return f"outside:{name}"


async def _outside_spent(name: str) -> int:
    rows = DailyUsage.objects.filter(date=quota_day(), model=_outside_key(name))
    return await rows.values_list("requests", flat=True).afirst() or 0


async def _count_outside(name: str):
    row, _ = await DailyUsage.objects.aget_or_create(date=quota_day(), model=_outside_key(name))
    await DailyUsage.objects.filter(pk=row.pk).aupdate(requests=F("requests") + 1)


# Each person's calls today, by lookup: one Status row a day, "outside:<date>", {"<name>:<id>": calls}.
_person_lock = asyncio.Lock()


async def _count_person(name: str, discord_id: int, cap: int) -> bool:
    """Count one call by this person, or False when they have made today's `cap` already."""
    today = f"outside:{quota_day().isoformat()}"
    key = f"{name}:{discord_id}"
    async with _person_lock:
        await Status.objects.filter(name__startswith="outside:").exclude(name=today).adelete()
        row, _ = await Status.objects.aget_or_create(name=today)
        calls = dict(row.value or {})
        if calls.get(key, 0) >= cap:
            return False
        calls[key] = calls.get(key, 0) + 1
        row.value = calls
        await row.asave(update_fields=["value", "updated_at"])
    return True


async def look_up_outside(item: dict, args: dict, discord_id: int | None = None) -> dict:
    name, method, params = item["name"], item.get("method", "GET"), item["params"]
    per_day, per_person = item.get("per_day", 0), item.get("per_person", 0)
    try:
        if per_person and discord_id is not None and not await _count_person(name, discord_id, per_person):
            log.info(f"Outside lookup {name}: <@{discord_id}> has used today's {per_person}")
            return {"error": f"They have used {name} {per_person} times today, as many as one person may."}
        if per_day and await _outside_spent(name) >= per_day:
            log.info(f"Outside lookup {name}: its {per_day} a day are used up")
            return {"error": f"{name} has been used {per_day} times today, as many as it may be."}
        await _count_outside(name)
    except Exception as e:
        # The count is bookkeeping: a database hiccup doesn't stop the lookup.
        log.warning(f"Couldn't count outside lookup {name}: {e!r}")
    headers = {key: resolve_secret(value) for key, value in (item.get("headers") or {}).items()}
    if method == "GET":
        url, body = outside_url(item["url"], args, params), None
    else:
        url, body = item["url"], outside_body(item.get("body"), args, params)
    sent = ", ".join(f"{key}={str(args.get(key, ''))[:60]!r}" for key in params) or "nothing"
    if discord_id is not None:
        sent += f"; asked by <@{discord_id}>"
    where = f"{method} {urlsplit(item['url']).netloc}"
    # An edit endpoint's calls stand out in the log.
    say = log.warning if item.get("edit") else log.info
    kind = "Edit endpoint" if item.get("edit") else "Outside lookup"
    timeout = aiohttp.ClientTimeout(total=item["timeout"])
    started = time.monotonic()
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # No redirects: the address stays the one the owner wrote.
            async with session.request(method, url, json=body, headers=headers, allow_redirects=False) as response:
                raw = await response.content.read(OUTSIDE_MAX_BYTES)
                status = response.status
    except (aiohttp.ClientError, TimeoutError) as e:
        say(f"{kind} {name}: {where} couldn't be reached ({type(e).__name__}); sent {sent}")
        return {"error": f"{name} couldn't be reached ({type(e).__name__})."}
    seconds = time.monotonic() - started
    say(f"{kind} {name}: {where} answered {status}, {len(raw):,} bytes in {seconds:.1f} s; sent {sent}")
    if not 200 <= status < 300:
        return {"error": f"{name} answered {status}."}
    text = raw.decode("utf-8", errors="replace")
    try:
        text = json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        pass
    keep = item["keep"]
    return {"answer": text[:keep], **({"cut": True} if len(text) > keep else {})}


# --- Small-context mode (2.0.0) ---
#
# A model with a 4K context pays for every declaration on every round. In this mode each tool is
# declared with one short line and no notes on its parameters, and only the tools the message seems
# to want are sent (choose_tools). The short lines are Advanced's tool_short items.

# The words that point at each lookup, as the start of a word ("collect" finds "collection").
_TOPICS: dict[str, tuple[str, ...]] = {
    "get_my_collection": ("my", "mine", "collect", "own", "have", "rarest", "commonest", "complet", "how many"),
    "get_my_instances": ("my", "mine", "cop", "caught", "catch", "best", "worst", "favo", "special", "latest"),
    "list_bot_commands": ("command", "how do", "how to", "how can", "earn", "trade", "help", "use", "/"),
    "list_special_events": ("event", "special", "limited", "season"),
    "get_my_balance": ("balance", "money", "coin", "currenc", "rich", "afford", "cost", "earn"),
    "get_ball_info": ("stat", "rarity", "rare", "attack", "health", "hp", "abilit", "strong"),
    "search_collectibles": ("search", "find", "which", "list", "rarest", "name"),
    "get_ball_image": ("picture", "image", "art", "look like", "show", "pic", "card"),
    "make_image": ("draw", "picture", "image", "paint", "art", "pic", "sketch", "make me", "generate", "photo"),
    "make_song": ("song", "sing", "music", "tune", "compose", "melod", "rap", "jingle", "lyric"),
    "say_aloud": ("say", "voice", "read", "speak", "aloud", "out loud", "pronounc", "hear"),
}


def _topic_words(name: str) -> tuple[str, ...]:
    """A lookup's words, with the names the owner gave the collectible and the currency."""
    words = _TOPICS.get(name, ())
    if name in ("get_my_collection", "get_my_instances", "search_collectibles"):
        words += (settings.collectible_name, settings.plural_collectible_name)
    if name == "get_my_balance" and settings.currency_enabled:
        words += (settings.currency_name, settings.currency_plural)
    return tuple(w.lower() for w in words if w)


def choose_tools(question: str, names: list[str]) -> set[str]:
    """
    The lookups in `names` that `question` seems to want: those whose words it has. The owner's facts
    always, since what they say is the one source of the game's rules, and their outside lookups. When it names none of the
    others, all of them: a question in another language, or put in other words, loses nothing.
    """
    text = " ".join(question.lower().split())
    # The facts, and the owner's outside lookups, have no words of their own: they always go.
    always = {name for name in names if name not in _TOPICS}
    chosen = set()
    for name in names:
        if any(re.search(r"(^|\W)" + re.escape(word), text) for word in _topic_words(name)):
            chosen.add(name)
    if not chosen:
        return set(names)
    return chosen | always


def _shortened(decl: types.FunctionDeclaration) -> types.FunctionDeclaration:
    """The declaration with its short description and no notes on its parameters."""
    schema = decl.parameters_json_schema or {"type": "object", "properties": {}}
    properties = {
        key: {k: v for k, v in prop.items() if k != "description"} for key, prop in schema.get("properties", {}).items()
    }
    key = f"tool_short.{decl.name}"
    description = decl.description
    if key in overrides.KNOBS and decl.name != "look_up_facts":
        description = overrides.value(key).strip() or overrides.DEFAULTS[key]
    return types.FunctionDeclaration(
        name=decl.name,
        description=description,
        parameters_json_schema={**schema, "properties": properties},
    )


def _described(decl: types.FunctionDeclaration) -> types.FunctionDeclaration:
    """The declaration with Advanced's description for it, when the owner changed it."""
    key = f"tool.{decl.name}"
    if key not in overrides.KNOBS or decl.name == "look_up_facts":
        return decl
    description = overrides.value(key).strip() or overrides.DEFAULTS[key]
    if description == decl.description:
        return decl
    return types.FunctionDeclaration(
        name=decl.name, description=description, parameters_json_schema=decl.parameters_json_schema
    )


def build_tools(
    allow_stats: bool,
    allow_artwork: bool,
    allow_events: bool = False,
    rows_default: int = 25,
    rows_max: int = MAX_COLLECTION_ROWS,
    commands: bool = False,
    fact_titles: tuple[str, ...] = (),
    small: bool = False,
    question: str | None = None,
    media: tuple[str, ...] = (),
    can_manage: bool = False,
) -> tuple[list[types.FunctionDeclaration], set[str]]:
    """
    Build the tool set for a request based on the owner's settings.

    The speaker's own-collection tools (aggregate and per-instance) are always available — they
    only ever reveal the caller's own data, and are bound to their Discord ID rather than any
    ID the model could name. Balance follows the same own-data rule but is only offered when the
    instance actually has a currency configured, mirroring how core's own money cog self-disables.
    Events, stats/search and artwork are OFF by default so a curious user can't coax the AI into
    leaking details, images, or unannounced events.

    `rows_default`/`rows_max` go into the list tools' descriptions; pass the same values to the
    ToolContext so what the model is told matches what it gets. `commands` adds the bot's command
    list, public information, when the caller has it to give (ToolContext.commands). `fact_titles`
    adds look_up_facts, for the owner's facts marked "When asked" (2.0.0).

    `small` (2.0.0, small-context mode): short declarations, and only the ones `question` seems to
    want (choose_tools). What dispatch allows stays the whole set: a model that calls a lookup it
    wasn't offered this time still gets its answer.

    `media` (2.0.0): the kinds of file this person may ask for (image, song, speech), each a tool.

    The owner's outside lookups (Advanced) are added, those for managers only when the speaker has
    Manage Messages (`can_manage`), and every description is Advanced's.
    """
    decls = [_decl_collection(rows_default, rows_max), _decl_instances(rows_default, rows_max)]
    if commands:
        decls.append(_DECL_COMMANDS)
    if allow_events:
        decls.append(_DECL_EVENTS)
    if settings.currency_enabled:
        decls.append(_DECL_BALANCE)
    if allow_stats:
        decls += [_DECL_BALL_INFO, _decl_search(rows_default, rows_max)]
    if allow_artwork:
        decls.append(_DECL_IMAGE)
    if fact_titles:
        decls.append(_decl_facts(tuple(fact_titles), short=small))
    decls += [_MEDIA_DECLS[kind] for kind in (IMAGE, SONG, SPEECH) if kind in media]
    decls += [
        _decl_outside(item)
        for item in overrides.outside_lookups()
        if item["who"] == "everyone" or can_manage
    ]
    decls = [_described(d) for d in decls]
    allowed = {d.name for d in decls}
    if small:
        chosen = choose_tools(question or "", [d.name for d in decls])
        decls = [_shortened(d) for d in decls if d.name in chosen]
    return decls, allowed


async def dispatch(name: str, args: dict, ctx: ToolContext) -> dict:
    if name not in ctx.allowed:
        return {"error": f"The {name} tool is disabled on this server."}
    handler = _HANDLERS.get(name)
    if not handler:
        outside = next((item for item in overrides.outside_lookups() if item["name"] == name), None)
        if outside is not None:
            return await look_up_outside(outside, args, ctx.discord_id)
        return {"error": f"Unknown tool {name}"}
    try:
        if name in _CTX_AWARE:
            return await handler(ctx, **args)
        return await handler(**args)
    except Exception as e:
        log.error(f"Tool {name} failed: {e}")
        return {"error": str(e)}


# The list in each tool result that can be cut short when the result is too big to send.
_LISTS = ("results", "events")


def shrink_result(result: dict, max_tokens: int) -> dict:
    """
    `result` cut down to about `max_tokens`, by keeping the first rows of its list.

    The lists are sorted by what was asked (rarest first, newest first, active events first), so
    the rows kept are the ones that answer the question. `truncated` tells the model how many were
    left out, so it can say "and 40 more" instead of claiming the list is complete. A result with no
    list, or one that doesn't fit even empty, is replaced by an error the model can relay.
    """
    if data_tokens(result) <= max_tokens:
        return result
    key = next((k for k in _LISTS if isinstance(result.get(k), list)), None)
    if key is None:
        return {"error": "This result was too large to send. Ask for less."}
    rows = result[key]

    def cut(n: int) -> dict:
        return {**result, key: rows[:n], "truncated": len(rows) - n}

    if data_tokens(cut(0)) > max_tokens:
        return {"error": "This result was too large to send. Ask for less."}
    low, high = 0, len(rows)  # cut(low) fits; find the most rows that still fit
    while low < high:
        mid = (low + high + 1) // 2
        if data_tokens(cut(mid)) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return cut(low)
