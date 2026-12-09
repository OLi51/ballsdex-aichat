import asyncio
import contextlib
import functools
import io
import logging
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

import discord
from discord import app_commands
from discord.ext import commands
from django.utils import timezone
from google.genai import types

from ballsdex.core.utils.formatting import pagify
from settings.models import settings

from .client import FALLBACK_REPLY, TurnUsage, failure_reason, is_key_error, run_chat
from .decide import Decider
from .gemini_queue import GeminiQueue, ModelLimiters, QueueFullError, TurnStats
from .local import WARM_UP_SECONDS, LocalBusyError, LocalClient, LocalLimitError, LocalLine
from .media import (
    FAIL_MESSAGE,
    MediaDesk,
    MediaJob,
    MediaOutcome,
    MediaRoute,
    load_media_routes,
)
from .quota import BudgetExhaustedError, ChainExhaustedError, DailyBudget, UserCooldown
from .routing import ChatRoute, Lane, ProviderInfo, load_chat_route, order_lanes
from .tokens import TokenEstimator, content_tokens
from .. import overrides
from ..models import AIChatSettings, ChatMessage, Fact, Route, Status, Turn

if TYPE_CHECKING:
    from ballsdex.core.bot import BallsDexBot

log = logging.getLogger("ballsdex.packages.aichat")

# The stock Ballsdex /about description. Most people experimenting never change it, and it
# hardcodes the word "countryballs" — which contradicts a reskinned collectible (e.g. "melodies").
# We only feed the description to the AI if the owner actually customized it away from this.
STOCK_ABOUT_DEFAULT = "Collect countryballs on Discord, exchange them and battle with friends!"

# Shown when the owner's daily request budget is spent. Deliberately warm and specific about
# *when* it comes back, because the alternative — the generic 429 line, over and over for hours —
# reads as the bot being broken rather than resting.
# (2.0.0: each of the bot's texts can be changed in Advanced, Messages and touches; these are the defaults.)
BUDGET_SPENT_REPLY = overrides.MESSAGES["budget_spent"][1]

# Reacting costs no API quota and doesn't add a message to the channel, so a user who is going too
# fast still gets told, without the throttle itself becoming the spam. The same reaction answers a
# message turned away at the waiting-list door: to the person, both mean "not now, shortly".
COOLDOWN_REACTION = "⏳"

# /chat's answer when the waiting-list door is shut (see AIChat._admit).
TOO_BUSY_REPLY = overrides.MESSAGES["too_busy"][1]

# The reply is free-form generated text, and the bot sets no restrictive allowed_mentions default,
# so a reply containing a user, role or @everyone mention would actually ping it — and a user can
# simply ask for one. Nothing the AI says should ever notify anyone.
NO_PINGS = discord.AllowedMentions.none()

# Old turn records are deleted at most this often, in seconds.
PRUNE_EVERY = 3600.0

# 2.0.0, replies: the IDs of this many of aichat's latest messages are remembered, so a reply to one
# is answered without a ping, and a reply to any other message of the bot's (a spawn, a catch) isn't.
SENT_KEPT = 5_000
# 2.0.1: a reply to the bot's message that aichat doesn't remember sending (it has restarted since, or
# 1.x sent it) still counts when the message's text is in one of the channel's kept AI replies. A text
# shorter than this must be a whole reply, so a spawn's or a catch's short line never passes for one.
MATCH_PART_MIN = 20
# The debug footer, which is sent but not kept.
_FOOTER_RE = re.compile(r"\n-# [^\n]*\Z")
# How much of the message being replied to goes with the turn, when it isn't the bot's latest reply.
QUOTE_CHARS = 300

# What the Overview says about plain DMs: the intent alone doesn't prove one arrives, the first DM does.
DM_WAITING = "the intent is on; no DM has arrived yet"
DM_RECEIVED = "received"

# 2.0.0, plain DMs: how long after loading aichat waits before reconnecting to Discord with the DM
# messages intent, so the bot's own start (loading packages, syncing commands) is over by then.
DM_RECONNECT_DELAY = 10.0

# How long after loading the bot checks whether /chat is synced, so Ballsdex's own sync is done.
STATUS_DELAY = 30.0

_MENTION_RE = re.compile(r"<(@[!&]?|#)(\d{15,21})>")


def _readable(
    text: str,
    *,
    bot_id: int,
    user_name: Callable[[int], str | None],
    role_name: Callable[[int], str | None],
    channel_name: Callable[[int], str | None],
) -> str:
    """
    Raw Discord mention codes turned into the names people actually see, and the bot's own removed.

    History used to store raw codes like `<@123456789012345678>`: the model can't tell who that is,
    and if it repeats the code, Discord renders it as a mention. A lookup that finds nothing still
    yields readable text rather than the raw code.
    """

    def replace(match: re.Match) -> str:
        kind, ident = match[1], int(match[2])
        if kind in ("@", "@!"):
            if ident == bot_id:
                return ""
            return f"@{user_name(ident) or 'someone'}"
        if kind == "@&":
            return f"@{role_name(ident) or 'a role'}"
        return f"#{channel_name(ident) or 'a channel'}"

    return _MENTION_RE.sub(replace, text).strip()


def _message_text(message: discord.Message, bot_id: int) -> str:
    """A message's text, its mentions as the names people see (_readable)."""
    users = {u.id: u.display_name for u in getattr(message, "mentions", [])}
    roles = {r.id: r.name for r in getattr(message, "role_mentions", [])}
    channels = {c.id: getattr(c, "name", None) for c in getattr(message, "channel_mentions", [])}
    return _readable(
        message.content or "", bot_id=bot_id, user_name=users.get, role_name=roles.get, channel_name=channels.get
    )


def _can_manage(channel, member) -> bool:
    """Whether a member has Manage Messages in a server channel (a media route's Who may use it)."""
    try:
        return bool(channel.permissions_for(member).manage_messages)
    except Exception:
        return False


def _replied_to(message: discord.Message) -> discord.Message | None:
    """The message this one replies to, when Discord sent it along (not when it was deleted)."""
    resolved = getattr(getattr(message, "reference", None), "resolved", None)
    return resolved if resolved is not None and hasattr(resolved, "author") else None


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s")


async def _command_rows(bot) -> list[dict]:
    """
    The bot's global slash commands for list_bot_commands: "/name sub" and Discord's description.

    Staff commands are left out: any command or group with default permissions set, which Discord
    hides from members without them ("0" means administrators only). So are server-specific
    commands, such as an admin server's, and context-menu commands.

    Names and descriptions go through the tree's translator when it has one, as members see them:
    Ballsdex's renames "countryball" to the bot's collectible, and a model shown "countryball" says
    it. Descriptions keep their first sentence only, since the list has to fit a small model.
    """
    tree = getattr(bot, "tree", None)
    if tree is None:
        return []
    translator = getattr(tree, "translator", None)
    where = app_commands.TranslationContextLocation

    async def shown(text: str, location, data) -> str:
        if translator is None or not text:
            return text
        try:
            context = app_commands.TranslationContext(location=location, data=data)
            translated = await translator.translate(
                app_commands.locale_str(text), discord.Locale.american_english, context
            )
        except Exception:
            return text
        return translated or text

    rows = []
    for command in tree.get_commands(type=discord.AppCommandType.chat_input):
        if getattr(command, "default_permissions", None) is not None:
            continue
        if isinstance(command, app_commands.Group):
            leaves = [c for c in command.walk_commands() if isinstance(c, app_commands.Command)]
        else:
            leaves = [command]
        for leaf in leaves:
            names, node = [], leaf
            while node is not None:
                group = isinstance(node, app_commands.Group)
                names.append(await shown(node.name, where.group_name if group else where.command_name, node))
                node = node.parent
            description = leaf.description if leaf.description not in ("", "…", "...") else ""
            description = await shown(description, where.command_description, leaf)
            description = _SENTENCE_END_RE.split(" ".join(description.split()), maxsplit=1)[0]
            rows.append({"command": "/" + " ".join(reversed(names)), "description": description})
    return sorted(rows, key=lambda r: r["command"])


@dataclass
class _Turn:
    """One accepted message, waiting for or getting its reply."""

    channel_id: int
    author_id: int
    author_name: str
    text: str
    # 2.0.0, for the turn's record: how it came in (command, mention, reply, dm), and the server.
    way_in: str = ""
    guild_id: int | None = None
    # Every lane's try at it, added up (TurnUsage.add), and why the lanes that never started a
    # request couldn't take it.
    usage: TurnUsage = field(default_factory=TurnUsage)
    # Media (2.0.0): whether the speaker has Manage Messages here, the media routes they may use this
    # turn, and the files the model asked for, made once the reply is out.
    can_manage: bool = False
    media: dict[str, MediaRoute] = field(default_factory=dict)
    jobs: list[MediaJob] = field(default_factory=list)

    @property
    def history_line(self) -> str:
        return f"{self.author_name}: {self.text}"


def _build_system_prompt(personality: str, speaker: str | None = None, facts: str = "") -> str:
    """
    Bake the bot's identity into every request by prepending the core Ballsdex settings
    (the same values that name the bot everywhere else) ahead of the admin-authored
    personality text. This way the AI always knows which bot it is and what's collected
    without the owner having to repeat it inside the personality field.

    Safeguards, because most people experimenting never touch the default settings:
    - The collectible name (which owners *do* customize) is the source of truth for identity,
      not the /about description (which they usually don't).
    - The /about description is only included if it was genuinely customized and doesn't still
      say "countryball" — otherwise the AI would introduce itself with the wrong collectible.
    - A behavioral guard tells the AI not to over-play its "I'm just a collector bot" identity
      or hide behind it to refuse ordinary requests.
    - 1.9.0, from the first tests with a small local model: it turned down a guessing game to talk
      about collections instead, and made up how the currency is earned. So: join in, and don't
      invent the game's rules, with the owner's `facts` (pinned facts) as the one place they're
      written down. Kept short, since a 4K-context model pays for every line on every turn. No
      language rule: the model answers in the language the chat is in, which is what owners want.
    - `speaker` names who sent the message being answered. A channel's history mixes several people,
      while the "my collection" tools only ever read the current speaker's data — without being told
      who that is, the model would happily answer Bob's "what's my rarest?" from Alice's answer a
      few messages up.
    """
    bot_name = settings.bot_name
    collectible = settings.collectible_name
    collectibles = settings.plural_collectible_name
    about = (settings.about_description or "").strip()
    # The currency only when the game has one, as with the balance lookup (tools.build_tools).
    things = collectibles
    if settings.currency_enabled:
        things += f" or {settings.currency_plural or 'currency'}"
    values = dict(
        bot_name=bot_name,
        collectible=collectible,
        collectibles=collectibles,
        about=about,
        things=things,
        sources="the owner's facts below and your lookups" if facts.strip() else "your lookups",
        # The personality field has a model-level default, but guard against it being blanked out.
        personality=personality.strip() or "Be warm, brief, and friendly.",
        facts=facts.strip(),
        speaker=speaker or "",
    )
    # The blocks that have nothing to say this turn.
    skip = set()
    if not about or about == STOCK_ABOUT_DEFAULT or "countryball" in about.lower():
        skip.add("about")
    if not facts.strip():
        skip.add("facts")
    if not speaker:
        skip.add("this_turn")

    # Each block's text and their order can be changed in Advanced (overrides.PROMPT_BLOCKS).
    parts = []
    for name in overrides.prompt_order():
        text = overrides.value(f"prompt.{name}")
        if name not in skip and text.strip():
            parts.append(overrides.fill(text, **values))
    return "\n\n".join(parts)


async def _send_reply(send: Callable[..., Awaitable], text: str, attachment_path: Path | None = None) -> list:
    """Send the reply, in as many messages as it takes; the messages sent, as `send` returns them."""
    # pagify() (not a hand-rolled fixed-size slicer) breaks on line boundaries where possible, and
    # still escapes mass mentions as a second line of defence behind NO_PINGS. It yields nothing for
    # empty/whitespace-only text (it strips before checking), so fall back to a placeholder rather
    # than silently sending nothing.
    chunks = list(pagify(text)) or ["(empty response)"]
    file = discord.File(attachment_path) if attachment_path and attachment_path.exists() else None
    sent = []
    for i, chunk in enumerate(chunks):
        kwargs = {"file": file} if file and i == len(chunks) - 1 else {}
        sent.append(await send(chunk, allowed_mentions=NO_PINGS, **kwargs))
    return [m for m in sent if m is not None]


async def _facts() -> tuple[str, list[dict]]:
    """
    The owner's facts (2.0.0: one row each), in their order: the text of those sent with every
    message, and those marked "When asked", for look_up_facts.
    """
    always: list[str] = []
    asked: list[dict] = []
    rows = Fact.objects.exclude(mode=Fact.Mode.OFF).order_by("position", "pk").values_list("title", "text", "mode")
    async for title, text, mode in rows:
        text = (text or "").strip()
        if not text:
            continue
        if mode == Fact.Mode.ALWAYS:
            always.append(text)
        else:
            asked.append({"title": (title or "").strip() or f"Note {len(asked) + 1}", "text": text})
    return "\n\n".join(always), asked


def _lane_failure(exc: BaseException) -> str:
    """Why a lane never got to ask its models, in a few words, for the turn's record."""
    if isinstance(exc, LocalLimitError):
        return "daily limit"
    if isinstance(exc, ChainExhaustedError):
        return "daily quota spent"
    if isinstance(exc, BudgetExhaustedError):
        return "budget spent" if "budget" in str(exc) else "daily stop"
    if isinstance(exc, (QueueFullError, LocalBusyError)):
        return "busy"
    return failure_reason(exc)


def _fit_history(history: list[types.Content], budget: int) -> list[types.Content]:
    """
    The newest messages of `history` that fit in `budget` estimated tokens, oldest first.

    max_history counts messages, and messages vary wildly in length: ten one-liners and ten pasted
    walls of text cost very different amounts, and Gemma re-sends all of it on every tool round
    against a 16K-a-minute token quota. A window cut this way may open on a reply whose question
    was cut, so a leading reply goes too, as in _build_history.
    """
    kept: list[types.Content] = []
    used = 0
    for content in reversed(history):
        cost = content_tokens(content)
        if used + cost > budget:
            break
        kept.append(content)
        used += cost
    kept.reverse()
    while kept and kept[0].role == "model":
        kept.pop(0)
    return kept


def _brief(exc: BaseException) -> str:
    """
    An error for a log line that follows the turn's own: a failed chain is already itemised there
    (TurnUsage.summary), so only its size is repeated; anything else, in full.
    """
    failures = getattr(exc, "failures", None)
    if failures is not None:
        return f"all {len(failures)} attempts failed (see the turn line above)"
    return repr(exc)


def _friendly_error(exc: Exception, fail_message: str = "") -> str:
    """
    What to tell the person, judged from every model that was tried, not just the last one.

    A refused key wins: nothing works until the owner fixes it, so retrying is pointless and they
    should know who can fix it. Otherwise any quota error means "busy, try later" — a chain that
    ended on, say, a stale fallback ID would read as a mysterious failure when the real cause was
    the primary being out of quota.
    """
    errors = [e for _, e in getattr(exc, "failures", None) or [("", exc)]]
    if any(is_key_error(e) for e in errors):
        return "I can't think right now — my API key isn't being accepted. Let the bot owner know!"
    if any(getattr(e, "code", None) == 429 for e in errors):
        return "I've hit my usage limit for the moment — give me a little while and try again!"
    return fail_message or "Something went wrong on my end trying to think of a reply. Try again in a bit?"


class AIChat(commands.Cog):
    """
    A chatty companion cog: mention the bot or DM it to talk. The chat route's steps answer (2.0.0):
    Google, a model of the owner's own, or both, in the route's order (see routing.py and _answer).
    """

    def __init__(self, bot: "BallsDexBot"):
        self.bot = bot
        # Per provider, by name, made when first used:
        # - a Google provider's queue, which runs one turn at a time so its key is never hit with
        #   concurrent requests or bursts past its per-minute quota, and what its turns cost (for the
        #   waiting-list door);
        # - an OpenAI-compatible provider's line, so a slow local reply never holds up a Google turn,
        #   and its pacing, for hosted gateways with a per-minute limit.
        self._queues: dict[str, GeminiQueue] = {}
        self._stats: dict[str, TurnStats] = {}
        self._lines: dict[str, LocalLine] = {}
        self._local_limiters: dict[str, ModelLimiters] = {}
        # Quota protection, configured live from the settings row on each use.
        self.cooldown = UserCooldown()
        self.budget = DailyBudget()
        self.decider = Decider(self.budget)
        # Learned across turns: how far the token estimate is off per model.
        self.estimator = TokenEstimator()
        # People with a turn waiting or being answered. The cooldown alone spaces out *arrivals*;
        # when a turn takes longer than the cooldown, one person could still stack several turns
        # that everyone else then waits behind.
        self._active: set[int] = set()
        self._warm_task: asyncio.Task | None = None
        # Round-robin's count of turns.
        self._turns = 0
        # When old turn records were last deleted (time.monotonic()).
        self._pruned_at = float("-inf")
        # aichat's latest messages, by ID (insertion-ordered, at most SENT_KEPT), and its latest in each
        # channel: a reply to one of them is a reply to the AI.
        self._sent: dict[int, None] = {}
        self._last_sent: dict[int, int] = {}
        # Plain DMs: the one reconnect that adds the DM messages intent, and how that went.
        self._dm_task: asyncio.Task | None = None
        self._dm_status = "not needed"
        # What the admin panel's Overview can't see for itself (models.Status): the ways in, as they
        # work right now, and the models set aside, as last written.
        self._discord = {"chat_command": "not checked yet", "dm": self._dm_status}
        self._held_back: dict[str, str] = {}
        self._status_tasks: set[asyncio.Task] = set()
        # Generated media: guards, lines, and the jobs being made.
        self.media = MediaDesk()

    @property
    def dm_status(self) -> str:
        return self._dm_status

    @dm_status.setter
    def dm_status(self, text: str):
        if text != self._dm_status:
            self._dm_status = self._discord["dm"] = text
            self._post_status("discord", dict(self._discord))

    def _post_status(self, name: str, value: dict):
        task = asyncio.create_task(self._save_status(name, value))
        self._status_tasks.add(task)
        task.add_done_callback(self._status_tasks.discard)

    @staticmethod
    async def _save_status(name: str, value: dict):
        try:
            await Status.objects.aupdate_or_create(name=name, defaults={"value": value})
        except Exception as e:
            log.warning(f"Couldn't save the {name} status for the admin panel: {e!r}")

    async def _check_discord(self):
        """Whether /chat is among the bot's synced commands, for the Overview."""
        await asyncio.sleep(STATUS_DELAY)
        tree = getattr(self.bot, "tree", None)
        state = "unknown"
        if tree is not None:
            try:
                names = {command.name for command in await tree.fetch_commands()}
                state = "synced" if "chat" in names else "not synced"
            except Exception as e:
                state = f"unknown ({type(e).__name__})"
        self._discord["chat_command"] = state
        await self._save_status("discord", dict(self._discord))

    def _held_back_now(self) -> dict[str, str]:
        """The models set aside or held back after a 429, with until when (UTC, ISO)."""
        now, wall = time.monotonic(), time.time()
        found: dict[str, str] = {}
        for limiters in [queue.limiters for queue in self._queues.values()] + list(self._local_limiters.values()):
            for model, until in limiters.held_back().items():
                when = datetime.fromtimestamp(wall + until - now, tz=dt_timezone.utc)
                found[model] = when.isoformat(timespec="seconds")
        return found

    def queue(self, name: str) -> GeminiQueue:
        queue = self._queues.get(name)
        if queue is None:
            queue = self._queues[name] = GeminiQueue()
            queue.start()
        return queue

    def stats(self, name: str) -> TurnStats:
        return self._stats.setdefault(name, TurnStats())

    def line(self, provider: ProviderInfo) -> LocalLine:
        line = self._lines.setdefault(provider.name, LocalLine())
        line.configure(provider.max_concurrent)
        return line

    def local_limiters(self, name: str) -> ModelLimiters:
        return self._local_limiters.setdefault(name, ModelLimiters())

    async def cog_load(self):
        # A local model on this machine or network is loaded now, while nobody is waiting, rather
        # than by the first message after a restart. Not a hosted gateway: there every request
        # counts, and there is nothing to load.
        config = await AIChatSettings.objects.afirst()
        overrides.use(config)
        if not config or not config.enabled:
            return
        self._post_status("discord", dict(self._discord))
        self._status_tasks.add(asyncio.create_task(self._check_discord()))
        self._want_dm_intent(config)
        route = await load_chat_route(config)
        if route is None:
            return
        lanes = [lane for lane in route.lanes + route.then if lane.provider.own_server and lane.provider.warm_up]
        if lanes:
            self._warm_task = asyncio.create_task(self._warm_up(lanes))

    def cog_unload(self):
        for queue in self._queues.values():
            queue.stop()
        for task in (self._warm_task, self._dm_task, *self.media.tasks, *self._status_tasks):
            if task is not None:
                task.cancel()

    def _want_dm_intent(self, config: AIChatSettings):
        """
        Plain DMs (2.0.0) need the DM messages intent, which Ballsdex doesn't ask Discord for: without
        it, Discord never sends the bot a DM, so on_message never sees one. Packages load after the bot
        has connected, so the intent is added to the connection's own and each shard reconnects once,
        which sends Discord the new intents (a fresh IDENTIFY). Ballsdex's on_ready returns early on a
        reconnect. Done once per start, and only when the settings want plain DMs.
        """
        if config.dm_mode != AIChatSettings.DMs.PLAIN or self._dm_task is not None:
            return
        intents = getattr(getattr(self.bot, "_connection", None), "_intents", None)
        if intents is None:
            return
        if intents.dm_messages:
            self.dm_status = DM_WAITING
            return
        self.dm_status = "reconnecting"
        self._dm_task = asyncio.create_task(self._reconnect_for_dms(intents))

    def _decider(self, config: AIChatSettings) -> Decider | None:
        """Lookup planning for this turn, at the Lookups tab's threshold, or None when it's off."""
        if not config.decide_lookups:
            return None
        self.decider.threshold = config.decide_threshold
        return self.decider

    async def _reconnect_for_dms(self, intents: discord.Intents):
        await asyncio.sleep(DM_RECONNECT_DELAY)
        shards = getattr(self.bot, "shards", None)
        if not shards:
            self.dm_status = "not received: this bot can't be reconnected from a package"
            log.warning(
                "Plain DMs need the DM messages intent, and this bot can't reconnect to add it; set "
                "dm_messages=True in the bot's intents, or answer DMs through /chat only"
            )
            return
        intents.dm_messages = True
        log.info("Reconnecting to Discord once, with the DM messages intent, so plain DMs reach the bot")
        try:
            for shard in list(shards.values()):
                await shard.reconnect()
        except Exception as e:
            self.dm_status = f"not received: the reconnect failed ({e!r})"
            log.warning(f"Couldn't reconnect for plain DMs; discord.py will reconnect on its own: {e!r}")
            return
        self.dm_status = DM_WAITING
        log.info("Reconnected with the DM messages intent; the Overview says so once the first DM arrives")

    def _remember_sent(self, channel_id: int, messages: list, latest: bool = True):
        """
        aichat's messages, which a reply answers. `latest`: the channel's latest AI message, which a
        reply to needs no quote; a file that follows a reply isn't.
        """
        for message in messages:
            message_id = getattr(message, "id", None)
            if message_id is None:
                continue
            self._sent[message_id] = None
            if latest:
                self._last_sent[channel_id] = message_id
        while len(self._sent) > SENT_KEPT:
            del self._sent[next(iter(self._sent))]

    def _is_ours(self, message) -> bool:
        """Whether a message is one of aichat's own replies, sent since it started."""
        return message is not None and message.id in self._sent

    async def _was_ours(self, message, channel_id: int, bot_id: int) -> bool:
        """
        Whether the bot's message is an AI reply sent before aichat started (a restart, or 1.x): its text
        is in one of the channel's kept AI replies. Once found, it's remembered like one sent now.
        """
        if message is None or getattr(message.author, "id", None) != bot_id:
            return False
        text = _FOOTER_RE.sub("", message.content or "").strip()
        if not text:
            return False
        rows = ChatMessage.objects.filter(channel_id=channel_id, role=ChatMessage.Role.ASSISTANT)
        rows = rows.filter(content__contains=text) if len(text) >= MATCH_PART_MIN else rows.filter(content=text)
        if not await rows.aexists():
            return False
        self._remember_sent(channel_id, [message], latest=False)
        return True

    async def _warm_up(self, lanes: list[Lane]):
        done: set[str] = set()
        for lane in lanes:
            if lane.name in done:
                continue
            done.add(lane.name)
            model = lane.models[0]
            client = self._client(lane, timeout=max(lane.provider.timeout, WARM_UP_SECONDS))
            try:
                seconds = await client.warm_up(model)
            except Exception as e:
                log.info(f"Couldn't warm up the local model {model}; the first message will load it: {e!r}")
                continue
            log.info(f"Local model {model} is loaded and ready ({seconds:.1f} s)")

    @staticmethod
    def _client(lane: Lane, timeout: float | None = None) -> LocalClient:
        return LocalClient(
            base_url=lane.provider.base_url,
            api_key=lane.provider.api_key,
            timeout=timeout or lane.profile.request_timeout,
            context_tokens=lane.provider.context_tokens,
            keep_alive=lane.provider.keep_alive_value,
            headers=lane.provider.headers,
        )

    def _admit(self, config: AIChatSettings, route: ChatRoute, user_id: int) -> str | None:
        """
        Claim a turn for this person, or say why not. None means admitted.

        Checking and claiming happen in one synchronous step — no await in between — so two
        messages from the same person arriving together can't both pass. Every admitted turn must
        end with _release(), in a finally.

        Both entry points share one cooldown bucket per person. Keeping them separate — as they
        were, with /chat on a hardcoded decorator — means raising one limit just moves the traffic
        to the other, and the decorator couldn't read the setting anyway.

        The waiting-list door: a Google provider runs one turn at a time, so a busy moment builds a
        line, and on a free-tier key the line moves at the pace of the quota, not of the model. The
        tenth person in it would wait minutes for a one-line answer. When every lane is full (a
        Google line estimated past max_wait_seconds, see TurnStats; a local line with no free slot),
        the message is turned away now instead. It doesn't use up the person's cooldown: trying
        again soon is exactly what they're told to do. A route with only local lanes takes a turn
        while any of its lines has a place to wait.
        """
        self.cooldown.seconds = config.user_cooldown_seconds
        retry_after = self.cooldown.retry_after(user_id)
        if retry_after > 0:
            # Rounded up, so "1s" never means "actually still 0.4s away, try again".
            return overrides.message("cooldown", seconds=math.ceil(retry_after))
        if user_id in self._active:
            return overrides.message("still_working")
        if not self._door_open(config, route):
            google = next((lane for lane in route.lanes if lane.provider.google), None)
            if google is None:
                log.info("Waiting list full: every local slot is busy and the line is full")
            else:
                turns = self.queue(google.name).turns_ahead
                log.info(f"Waiting list full: about {self._wait(config, google):.0f}s for {turns} turns ahead")
            return overrides.message("too_busy")
        self.cooldown.stamp(user_id)
        self._active.add(user_id)
        return None

    def _release(self, user_id: int):
        self._active.discard(user_id)

    def _door_open(self, config: AIChatSettings, route: ChatRoute) -> bool:
        if any(not self._full(config, lane) for lane in route.lanes):
            return True
        if not route.has_google:
            return any(self.line(lane.provider).can_wait for lane in route.lanes)
        return False

    def _wait(self, config: AIChatSettings, lane: Lane) -> float:
        """About how many seconds a turn sent to this lane now would wait before it starts."""
        if lane.provider.google:
            return self.stats(lane.name).estimated_wait(self.queue(lane.name).turns_ahead, lane.profile)
        return 0.0 if self.line(lane.provider).has_room else lane.profile.job_timeout

    def _full(self, config: AIChatSettings, lane: Lane) -> bool:
        """A Google lane past the waiting-list door, or a local lane with no free slot."""
        if lane.provider.google:
            return config.max_wait_seconds > 0 and self._wait(config, lane) > config.max_wait_seconds
        return not self.line(lane.provider).has_room

    async def _get_settings(self) -> tuple[AIChatSettings, ChatRoute] | None:
        """The settings and the chat route, or None when chat is off or has no step to answer with."""
        config = await AIChatSettings.objects.afirst()
        overrides.use(config)
        if not config or not config.enabled:
            return None
        self._turns += 1
        self._want_dm_intent(config)
        route = await load_chat_route(config, self._turns)
        if route is None:
            return None
        return config, route

    async def _build_history(self, channel_id: int, limit: int) -> list[types.Content]:
        """The latest `limit` stored messages of this channel, oldest first."""
        if limit <= 0:
            return []
        rows = [
            row
            async for row in ChatMessage.objects.filter(channel_id=channel_id).order_by("-created_at", "-pk")[:limit]
        ]
        rows.reverse()
        # A window that starts mid-exchange opens on a reply to a question that's no longer there.
        while rows and rows[0].role == ChatMessage.Role.ASSISTANT:
            rows.pop(0)
        history: list[types.Content] = []
        for row in rows:
            part = types.Part.from_text(text=row.content)
            if row.role == ChatMessage.Role.ASSISTANT:
                history.append(types.ModelContent(parts=[part]))
            else:
                history.append(types.UserContent(parts=[part]))
        return history

    async def _save_exchange(self, turn: _Turn, reply: str, model: str = ""):
        # One insert for both rows, the question first, so they share a timestamp order and the
        # (created_at, pk) ordering keeps the pair together. The reply keeps the model that wrote it.
        await ChatMessage.objects.abulk_create(
            [
                ChatMessage(
                    channel_id=turn.channel_id, author_id=turn.author_id, role=ChatMessage.Role.USER,
                    content=turn.history_line,
                ),
                ChatMessage(
                    channel_id=turn.channel_id, author_id=None, role=ChatMessage.Role.ASSISTANT, content=reply,
                    model=model[: ChatMessage.MODEL_LENGTH],
                ),
            ]
        )

    async def _trim_history(self, channel_id: int, max_history: int):
        keep_ids = [
            pk
            async for pk in ChatMessage.objects.filter(channel_id=channel_id)
            .order_by("-created_at", "-pk")
            .values_list("pk", flat=True)[:max_history]
        ]
        if keep_ids:
            await ChatMessage.objects.filter(channel_id=channel_id).exclude(pk__in=keep_ids).adelete()

    async def _chain(self, config: AIChatSettings, lane: Lane) -> list[str]:
        """
        The lane's models this turn may use, best first, or a BudgetExhaustedError saying why there
        are none.

        A Google lane refreshes today's counts and checks the daily request budget (budget.check);
        any lane then drops the models past their daily stop.
        """
        profile = lane.profile
        if lane.provider.google:
            await self.budget.check(config.daily_request_budget)
        elif any(profile.daily_stops.values()):
            await self.budget.refresh()
        chain = list(profile.models)
        stopped = self.budget.stopped(chain, profile.stop_for)
        if stopped:
            chain = [m for m in chain if m not in stopped]
            if not chain:
                if lane.provider.google:
                    raise BudgetExhaustedError("every model has reached its daily stop")
                raise LocalLimitError(f"{lane.name} has reached the daily limit of its steps")
        if lane.provider.google and self.budget.chain_spent(chain):
            raise ChainExhaustedError("every model in the chain has spent its daily quota")
        return chain

    async def _run_turn(self, config: AIChatSettings, lane: Lane, turn: _Turn) -> tuple[str, Path | None]:
        """
        One whole turn on one lane, run as a single job in its provider's queue or line.

        Everything that depends on what came before happens here, when the turn actually starts,
        rather than when the message arrived:
        - The budget is checked when the turn starts. Checked at arrival, every message queued
          behind the last affordable turn passed the check, and all of them then ran.
        - History is read now, so it includes every turn that finished while this one waited, in
          order. Read at arrival, two turns in one channel each saw the other's question but not its
          answer, and saved their rows in whatever order they finished.
        - The question is stored together with its answer, and only once there is one. Stored at
          arrival, every failed turn left an unanswered question that was replayed as context on
          every later turn — and was never trimmed, since trimming only ran after a success.

        Turns on different providers run beside each other, so a local turn and a Google turn in
        the same channel at the same moment don't see each other's exchange. With one local slot
        (the default), local turns are still in order among themselves.

        Every turn that gets this far writes one log line (1.9.0), answered or not: the model that
        answered, the ones that failed before it, the lookups, tokens and time (TurnUsage.summary).
        """
        profile = lane.profile
        chain = await self._chain(config, lane)

        # The current message is added in memory below, so read one fewer from the database. At
        # least the message itself is always sent, whatever max_history says.
        max_history = max(config.max_history, 1)
        history = await self._build_history(turn.channel_id, max_history - 1)
        current = types.UserContent(parts=[types.Part.from_text(text=turn.history_line)])
        if profile.history_tokens:
            history = _fit_history(history, profile.history_tokens - content_tokens(current))
        history.append(current)

        usage = TurnUsage()
        if not lane.provider.google:
            usage.plan = "not asked (local)"
        started = time.monotonic()
        try:
            reply, attachment_path = await self._ask(config, lane, chain, turn, history, usage)
        except BaseException as e:
            # BaseException: the job timeout (the queue's, or the local line's) cancels the turn, and
            # that is the turn the log most needs to explain. Unloading the cog cancels it too.
            if isinstance(e, asyncio.CancelledError):
                why = "was cancelled (job timeout?)"
            else:
                why = f"failed ({type(e).__name__})"
            elapsed = time.monotonic() - started
            log.warning(f"Turn for {turn.author_name} ({lane.name}) {why} after {elapsed:.1f} s: {usage.summary()}")
            raise
        finally:
            turn.usage.add(usage)
            # The waiting-list door estimates a Google queue's wait, which local turns don't add to.
            if usage.requests and lane.provider.google:
                self.stats(lane.name).observe(time.monotonic() - started, usage.requests, usage.input_tokens)

        # The "tangled up" line is an apology, not an answer; keeping it would only teach the model
        # to repeat it. The question goes too, so retrying doesn't send it twice.
        gave_up = reply == FALLBACK_REPLY
        log.info(
            f"Turn for {turn.author_name} ({lane.name}) {'gave up' if gave_up else 'done'} in "
            f"{time.monotonic() - started:.1f} s: {usage.summary()}"
        )
        if not gave_up:
            await self._save_exchange(turn, reply, usage.answered_by or "")
            await self._trim_history(turn.channel_id, max_history)
        return reply, attachment_path

    async def _ask(
        self,
        config: AIChatSettings,
        lane: Lane,
        chain: list[str],
        turn: _Turn,
        history: list[types.Content],
        usage: TurnUsage,
    ) -> tuple[str, Path | None]:
        """
        One lane's request loop. A Google lane gets Google's extras (web search, lookup planning,
        daily-quota flags); an OpenAI-compatible one is paced only if its steps set a limit.
        """
        always, asked = await _facts()
        common = dict(
            models=chain,
            system_prompt=_build_system_prompt(
                overrides.personality_for(config, turn.guild_id), speaker=turn.author_name, facts=always
            ),
            facts=asked,
            step_settings=lane.step_settings,
            reply_tokens=overrides.reply_tokens(config),
            history=history,
            discord_id=turn.author_id,
            allow_stats=config.allow_stats_lookup,
            allow_artwork=config.allow_artwork,
            allow_events=config.allow_special_events,
            on_request=self.budget.record,
            profile=lane.profile,
            estimator=self.estimator,
            on_usage=self.budget.record_tokens,
            usage=usage,
            bot_commands=await _command_rows(self.bot) if config.allow_commands_lookup else None,
            media=tuple(turn.media),
            on_media=functools.partial(self._media_call, turn) if turn.media else None,
            can_manage=turn.can_manage,
        )
        if lane.provider.google:
            return await run_chat(
                api_key=lane.provider.api_key,
                allow_web_search=config.allow_web_search,
                limiters=self.queue(lane.name).limiters,
                # Read once per turn from the budget's cache, which check() has just refreshed from
                # the database — so this survives a restart and costs no extra query.
                exhausted_models=self.budget.exhausted_models,
                on_daily_exhausted=self.budget.mark_exhausted,
                on_daily_recovered=self.budget.mark_recovered,
                decider=self._decider(config),
                **common,
            )
        limiters = None
        if lane.paced:
            limiters = self.local_limiters(lane.name)
            limiters.set_rate(lane.profile.requests_per_minute, lane.profile.tokens_per_minute, lane.profile.rates)
        return await run_chat(api_key="", client=self._client(lane), limiters=limiters, **common)

    async def _run_lane(self, config: AIChatSettings, lane: Lane, turn: _Turn) -> tuple[str, Path | None]:
        """The turn, queued in the lane's provider's queue (Google) or line (anything else)."""
        if lane.provider.google:
            queue = self.queue(lane.name)
            # Before submitting, so the job timeout for this turn is already the lane's: the queue
            # reads it when the job starts.
            queue.configure(lane.profile)
            return await queue.submit(lambda: self._run_turn(config, lane, turn))
        line = self.line(lane.provider)
        return await line.run(lambda: self._run_turn(config, lane, turn), lane.profile.job_timeout)

    async def _answer(self, config: AIChatSettings, route: ChatRoute, turn: _Turn) -> tuple[str, Path | None]:
        """
        The reply to an admitted turn, from the first lane that can give one.

        The lanes go in the route's pattern (routing.order_lanes), then the then-preset's. A lane
        that fails (an error, a budget or daily limit reached, a full line) passes the turn to the
        next. When all fail, the first Google lane's error is the one reported, since that says why
        Google couldn't answer (a refused key, a spent budget); with no Google lane, the first one's.
        """
        lanes = order_lanes(route, lambda lane: self._wait(config, lane), lambda lane: self._full(config, lane))
        lanes += route.then
        errors: list[tuple[Lane, Exception]] = []
        for index, lane in enumerate(lanes):
            try:
                return await self._run_lane(config, lane, turn)
            except Exception as e:
                errors.append((lane, e))
                # A lane whose models were asked has its failures in its usage already.
                if getattr(e, "failures", None) is None:
                    turn.usage.failed.append((lane.name, _lane_failure(e)))
                if index + 1 < len(lanes):
                    log.warning(f"{lane.name} couldn't answer, asking {lanes[index + 1].name} instead: {_brief(e)}")
                elif len(lanes) > 1:
                    log.warning(f"{lane.name} couldn't answer either: {_brief(e)}")
        reported = next((e for lane, e in errors if lane.provider.google), errors[0][1])
        raise reported

    async def _converse(
        self,
        config: AIChatSettings,
        route: ChatRoute,
        turn: _Turn,
        send: Callable[..., Awaitable],
        typing: Callable[[], contextlib.AbstractAsyncContextManager],
    ):
        """
        Answer an admitted turn, wait for it, send whatever came of it, and record the turn. Files the
        model asked for are made after the reply is sent, each in a task of its own (_make).
        """
        started = time.monotonic()
        attachment_path = None
        outcome = Turn.Outcome.FAILED
        sent = False
        turn.media = await self._media_routes(turn)
        try:
            async with typing():
                reply, attachment_path = await self._answer(config, route, turn)
        except BudgetExhaustedError:
            reply = overrides.message("budget_spent")
        except (QueueFullError, LocalBusyError) as e:
            reply = str(e)
        except Exception as e:
            log.error(f"Chat request failed: {e!r}")
            reply = _friendly_error(e, route.fail_message)
        else:
            outcome = Turn.Outcome.GAVE_UP if reply == FALLBACK_REPLY else Turn.Outcome.DONE
        if turn.channel_id in overrides.channel_ids(overrides.get(config, "debug_footer_channels")):
            # Advanced's debug footer: who answered, and how long the turn took.
            who = turn.usage.answered_by or outcome
            reply = f"{reply}\n-# {who} · {time.monotonic() - started:.1f} s"
        try:
            self._remember_sent(turn.channel_id, await _send_reply(send, reply, attachment_path))
            sent = True
        finally:
            await self._record(config, turn, outcome, time.monotonic() - started)
            self._start_media(config, route, turn, send, go=sent and outcome == Turn.Outcome.DONE)

    async def _media_routes(self, turn: _Turn) -> dict[str, MediaRoute]:
        """The media routes this speaker may use: on, working, and open to them (Who may use it)."""
        try:
            routes = await load_media_routes()
        except Exception as e:
            log.warning(f"Couldn't read the media routes; no files this turn: {e!r}")
            return {}
        return {kind: r for kind, r in routes.items() if r.who != Route.Who.MANAGE_MESSAGES or turn.can_manage}

    async def _media_call(self, turn: _Turn, capability: str, args: dict) -> dict:
        """A media tool call from the turn's model: the guards' answer, and the job queued on the turn."""
        route = turn.media.get(capability)
        if route is None:
            return {"error": "Making that is off here."}
        return await self.media.ask(route, turn.author_id, args, turn.jobs)

    def _start_media(self, config: AIChatSettings, route: ChatRoute, turn: _Turn, send, go: bool):
        """The turn's files, each made in a task of its own; or, when the reply never went out, none."""
        jobs, turn.jobs = turn.jobs, []
        if not go:
            for job in jobs:
                self.media.drop(job)
            return
        chat_models = [(lane.provider, lane.models) for lane in route.lanes + route.then if not lane.provider.google]
        for job in jobs:
            task = asyncio.create_task(self._make(config, turn, job, send, chat_models))
            self.media.tasks.add(task)
            task.add_done_callback(self.media.tasks.discard)

    async def _make(self, config: AIChatSettings, turn: _Turn, job: MediaJob, send, chat_models: list):
        """
        One file asked for in a turn: "Working on it…" (when the route says so), the file made by the
        first step that can, that message edited into the file (or the route's failure message), and
        a Turn row of the file's kind.
        """
        route = job.route
        started = time.monotonic()
        outcome = MediaOutcome()
        posted = False
        try:
            working = None
            if route.working_message:
                with contextlib.suppress(discord.HTTPException):
                    working = await send(overrides.message("media_working"), allowed_mentions=NO_PINGS)
            with contextlib.suppress(Exception):
                await self.budget.refresh()
            outcome = await self.media.produce(
                job,
                chat_models=chat_models,
                on_request=self.budget.record,
                used=self.budget.used,
                daily_stop_percent=config.daily_stop_percent,
            )
            if outcome.file is not None:
                filename = outcome.file.filename
                if overrides.value("media_spoiler"):
                    filename = f"SPOILER_{filename}"
                file = discord.File(io.BytesIO(outcome.file.data), filename=filename)
                if working is not None:
                    await working.edit(content=None, attachments=[file])
                    message = working
                else:
                    message = await send(file=file, allowed_mentions=NO_PINGS)
                posted = True
            else:
                text = overrides.message("media_busy") if outcome.busy else (route.fail_message or FAIL_MESSAGE)
                if working is not None:
                    await working.edit(content=text)
                    message = working
                else:
                    message = await send(text, allowed_mentions=NO_PINGS)
            self._remember_sent(turn.channel_id, [message], latest=False)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.error(f"Couldn't post the {job.capability} for {turn.author_name}: {e!r}")
            if outcome.file is not None:
                outcome.failures.append(("discord", f"couldn't post it ({type(e).__name__})"))
        finally:
            self.media.drop(job)
            seconds = time.monotonic() - started
            if posted:
                log.info(
                    f"Made a {job.capability} for {turn.author_name} with {outcome.answered_by} in {seconds:.1f} s"
                    f" ({len(outcome.file.data) // 1024} KB)"
                )
            await self._write_turn(
                config,
                capability=job.capability,
                way_in=turn.way_in,
                guild_id=turn.guild_id,
                channel_id=turn.channel_id,
                author_id=job.author_id,
                outcome=Turn.Outcome.DONE if posted else Turn.Outcome.FAILED,
                answered_by=outcome.answered_by[:128] if posted else "",
                failures=[list(f) for f in outcome.failures],
                requests=outcome.requests,
                seconds=round(seconds, 2),
                media=[{"file": outcome.file.filename, "bytes": len(outcome.file.data)}] if posted else [],
            )

    async def _record(self, config: AIChatSettings, turn: _Turn, outcome: str, seconds: float):
        """One Turn row for a chat turn (2.0.0): what it did, never what anyone said."""
        usage = turn.usage
        await self._write_turn(
            config,
            capability="chat",
            way_in=turn.way_in,
            guild_id=turn.guild_id,
            channel_id=turn.channel_id,
            author_id=turn.author_id,
            outcome=outcome,
            answered_by=(usage.answered_by or "")[:128],
            failures=[list(f) for f in usage.failed],
            requests=usage.requests,
            empty=usage.empty,
            lookups=list(usage.lookups),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            seconds=round(seconds, 2),
        )

    async def _write_turn(self, config: AIChatSettings, **fields):
        """
        One Turn row for the Overview. Once an hour at most, the rows older than the days kept go. A
        failure here is logged and nothing more: the reply has been sent, and the record is only for
        looking back.
        """
        try:
            await Turn.objects.acreate(**fields)
            held_back = self._held_back_now()
            if held_back != self._held_back:
                self._held_back = held_back
                await self._save_status("aside", held_back)
            if time.monotonic() - self._pruned_at > PRUNE_EVERY:
                self._pruned_at = time.monotonic()
                days = max(overrides.get(config, "turn_days"), 1)
                await Turn.objects.filter(created_at__lt=timezone.now() - timedelta(days=days)).adelete()
        except Exception as e:
            log.warning(f"Couldn't record the turn: {e!r}")

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """
        A mention, a reply to one of aichat's messages (2.0.0: even without a ping), or a DM.

        A reply that isn't to the bot's latest message carries what it replies to, briefly, so the
        model knows which message is meant: the bot's own older reply, or someone else's message.
        """
        if message.author.bot or not self.bot.user:
            return
        bot_id = self.bot.user.id

        is_dm = message.guild is None
        if is_dm and self._dm_status != DM_RECEIVED:
            self.dm_status = DM_RECEIVED
        replied = _replied_to(message)
        mentioned = self.bot.user in message.mentions
        to_us = self._is_ours(replied) or await self._was_ours(replied, message.channel.id, bot_id)
        if not is_dm and not mentioned and not to_us:
            return

        text = _message_text(message, bot_id)
        if not text:
            return

        got = await self._get_settings()
        if not got:
            return
        config, route = got
        if is_dm:
            if config.dm_mode != AIChatSettings.DMs.PLAIN:
                return
        elif not ((mentioned and config.answer_mentions) or (to_us and config.answer_replies)):
            return
        # The channel whitelist only restricts server channels; DMs are always allowed (the user
        # explicitly chose to message the bot directly). Checked before the cooldown: a message the
        # bot ignores must neither get a reaction nor use up the person's cooldown.
        if not is_dm and config.allowed_channels and message.channel.id not in config.allowed_channels:
            return
        if not is_dm and overrides.server_off(message.guild.id):
            return

        if self._admit(config, route, message.author.id) is not None:
            reaction = overrides.value("cooldown_reaction").strip()
            try:
                if reaction:
                    await message.add_reaction(reaction)
            except (discord.HTTPException, TypeError):
                # Missing Add Reactions, the message vanished, or not an emoji Discord knows. The
                # throttle still applied, and failing to signal it is not worth a log line on every
                # rate-limited message.
                pass
            return

        if replied is not None and replied.id != self._last_sent.get(message.channel.id):
            quoted = " ".join(_message_text(replied, bot_id).split())
            if quoted:
                if len(quoted) > QUOTE_CHARS:
                    quoted = quoted[: QUOTE_CHARS - 1].rstrip() + "…"
                whose = "your earlier message" if replied.author.id == bot_id else replied.author.display_name
                text = f'(replying to {whose}: "{quoted}")\n{text}'

        way_in = "dm" if is_dm else "reply" if to_us else "mention"
        turn = _Turn(
            message.channel.id, message.author.id, message.author.display_name, text,
            way_in=way_in, guild_id=message.guild.id if message.guild else None,
            can_manage=not is_dm and _can_manage(message.channel, message.author),
        )
        send = message.channel.send
        if overrides.value("reply_as_reply"):
            # fail_if_not_exists=False: a message deleted meanwhile still gets its answer, as a plain one.
            send = functools.partial(send, reference=message.to_reference(fail_if_not_exists=False))
        typing = message.channel.typing if overrides.value("typing") else contextlib.nullcontext
        working = overrides.value("working_reaction").strip()
        if working:
            with contextlib.suppress(discord.HTTPException, TypeError):
                await message.add_reaction(working)
        try:
            await self._converse(config, route, turn, send, typing)
        finally:
            self._release(message.author.id)
            if working and self.bot.user:
                with contextlib.suppress(discord.HTTPException, TypeError):
                    await message.remove_reaction(working, self.bot.user)

    @app_commands.command(name="chat")
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    # No @app_commands.checks.cooldown here on purpose: a decorator's interval is fixed at import
    # time, so it could neither honour user_cooldown_seconds nor share a bucket with the mention
    # path — and a per-path cooldown just relocates the spam. See _admit.
    async def chat(self, interaction: discord.Interaction, message: str):
        """
        Chat with the bot directly, without needing to mention it.

        Parameters
        ----------
        message: str
            What do you want to say?
        """
        # Every refusal is answered before deferring. After a public defer, Discord turns the first
        # followup into an edit of the "thinking…" message and ignores its ephemeral flag, so
        # refusals sent that way were posted for the whole channel to see.
        async def refuse(text: str):
            await interaction.response.send_message(text, ephemeral=True)

        got = await self._get_settings()
        if not got:
            await refuse(overrides.message("not_set_up"))
            return
        config, route = got

        # guild_id, not guild: when the bot isn't in the server where the command was used,
        # `guild` is None there too, and that must not count as a DM that skips the whitelist.
        is_dm = interaction.guild_id is None
        if is_dm and config.dm_mode == AIChatSettings.DMs.OFF:
            await refuse(overrides.message("no_dms"))
            return
        if not is_dm and config.allowed_channels and interaction.channel_id not in config.allowed_channels:
            await refuse(overrides.message("wrong_channel"))
            return
        if not is_dm and overrides.server_off(interaction.guild_id):
            await refuse(overrides.message("server_off"))
            return

        guild = interaction.guild

        def user_name(user_id: int) -> str | None:
            user = (guild.get_member(user_id) if guild else None) or self.bot.get_user(user_id)
            return user.display_name if user else None

        text = _readable(
            message,
            bot_id=self.bot.user.id if self.bot.user else 0,
            user_name=user_name,
            role_name=lambda i: getattr(guild.get_role(i) if guild else None, "name", None),
            channel_name=lambda i: getattr(guild.get_channel(i) if guild else None, "name", None),
        )
        if not text:
            await refuse(overrides.message("say_something"))
            return

        refusal = self._admit(config, route, interaction.user.id)
        if refusal is not None:
            await refuse(refusal)
            return

        turn = _Turn(
            interaction.channel_id, interaction.user.id, interaction.user.display_name, text,
            way_in="command", guild_id=interaction.guild_id,
            can_manage=not is_dm and bool(getattr(getattr(interaction, "permissions", None), "manage_messages", False)),
        )
        try:
            await interaction.response.defer(thinking=True)
            # wait=True: a followup returns the message it sent only when asked to, and a reply to it
            # is a reply to the AI.
            send = functools.partial(interaction.followup.send, wait=True)
            await self._converse(config, route, turn, send, contextlib.nullcontext)
        finally:
            self._release(interaction.user.id)

    @app_commands.command(name="forget")
    @app_commands.allowed_contexts(guilds=True, dms=True, private_channels=True)
    async def forget(self, interaction: discord.Interaction):
        """
        Clear the bot's memory of this channel's conversation.
        """
        await ChatMessage.objects.filter(channel_id=interaction.channel_id).adelete()
        overrides.use(await AIChatSettings.objects.afirst())
        await interaction.response.send_message(overrides.message("forgotten"), ephemeral=True)
