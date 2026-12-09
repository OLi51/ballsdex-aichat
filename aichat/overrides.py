"""
Advanced's room to fiddle (2.0.0): the built-in numbers and texts the code reads through here, with
their defaults. The settings row's `overrides` holds the owner's changes, by name; a value that can't
be read as its item's kind is ignored, so a typo never stops a turn.

The cog hands each turn's settings row to use(), and the code reads value(name): a change saved in
the admin panel counts from the next turn, with no restart.

No Django, discord or google-genai imports: the admin page uses this too.
"""

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

# --- The built-in texts ---
#
# The system prompt's blocks, in the order they are sent (prompt.order). A placeholder in braces is
# filled in; an empty text switches its block off.
PROMPT_BLOCKS: dict[str, str] = {
    "identity": 'You are the companion AI built into the Discord bot named "{bot_name}". In this bot, players '
    "collect and trade {collectibles} (singular: {collectible}).",
    "about": "Here is how the bot describes itself: {about}",
    "in_character": "Stay in character as part of this specific bot. When people ask what you are, you are "
    "{bot_name}'s companion, not a generic assistant.",
    "talk_normally": "Talk like a normal, friendly person. Don't constantly announce that you're an AI, a bot, or "
    "a {collectible} collector, and never hide behind that identity to dodge ordinary requests (avoid lines like "
    "\"I'm just a Discord collector bot, I can't do that\"). If you genuinely can't help with something, say so "
    "briefly and naturally without exaggerating your limitations. Keep replies concise and in character.",
    "join_in": "Join in with games and off-topic chat; don't steer every talk back to the game.",
    "never_make_up": "Never make up how {bot_name} works (how to get {things}, commands, events, rules). Go by "
    "{sources}; if they don't say, say you're not sure. When a lookup would help, use it now instead of saying "
    "you will.",
    "personality": "--- Your personality and behavior (set by the bot owner) ---\n{personality}",
    "facts": "--- Facts about this bot and server (set by the bot owner; trust these over your guesses) ---\n"
    "{facts}",
    "this_turn": "--- This turn ---\nYou are replying to {speaker}, who sent the latest message. Earlier messages "
    "may be from other people; each one starts with its author's name. Tools about \"my\" collection, copies or "
    "balance return {speaker}'s own data, so never present what was said about someone else's collection as "
    "{speaker}'s — look it up instead.",
}
PROMPT_ORDER = "identity; about; in_character; talk_normally; join_in; never_make_up; personality; facts; this_turn"
PROMPT_PLACEHOLDERS = {
    "identity": "{bot_name}, {collectible}, {collectibles}",
    "about": "{about}: your /about description, sent only when it is your own",
    "in_character": "{bot_name}",
    "talk_normally": "{bot_name}, {collectible}, {collectibles}",
    "join_in": "{bot_name}",
    "never_make_up": "{bot_name}, {things} (the collectibles, and the currency if any), {sources}",
    "personality": "{personality}: the Conversation tab's personality",
    "facts": "{facts}: the facts marked Always (left out when there are none)",
    "this_turn": "{speaker}: who sent the message being answered",
}

# Each lookup's description, as the model reads it, and the one line small-context mode sends instead.
TOOL_DESCRIPTIONS: dict[str, str] = {
    "get_my_collection": "The speaker's own collection: totals (owned, kinds, completion; never affected by the "
    "filters) and one row per kind they own, with copies, rarity, attack, health and last catch date. rarity is a "
    "spawn weight: lower is rarer. Pick sort_by to fit the question. Only ever the speaker's own.",
    "get_my_instances": "The speaker's individual copies: one row per copy with its ID, its own attack and health, "
    "bonus %, catch date, and special/favorite when set. Use it for particular copies (best roll, a copy's stats, "
    "recent catches, specials); get_my_collection is for totals. Only ever the speaker's own.",
    "get_my_balance": "How much in-game currency the speaker has. Only ever the speaker's own.",
    "list_special_events": "Special events (limited-time backgrounds), past, current and future. Only those with "
    "active=true can be caught now. Call events by name; the emoji is decoration.",
    "list_bot_commands": "Your lookup of the bot's slash commands. It isn't a command itself, and players don't "
    "see what it returns, so name the commands in your reply. Use it instead of guessing when someone asks what "
    "commands there are or how to do something (earn currency, catch, trade, see their collection).",
    "get_ball_info": "Stats of one released collectible: rarity (lower is rarer), attack, health, ability.",
    "search_collectibles": "Released collectibles whose name contains a fragment (or any), rarest first.",
    "get_ball_image": "Attach the artwork of one released collectible to the reply.",
    "look_up_facts": "The bot owner's notes about this bot and server, on: {titles}. Look one up by its title when "
    "it may answer the question, and trust it over your guesses.",
    "make_image": "Make a picture and post it after your reply. Only when someone asks for a picture.",
    "make_song": "Make a short song and post it after your reply. Only when someone asks for a song.",
    "say_aloud": "Read text aloud, posted as a voice clip after your reply. Only when someone asks to hear it.",
}
SHORT_DESCRIPTIONS: dict[str, str] = {
    "get_my_collection": "The speaker's own collection: totals, and a row per kind. Lower rarity is rarer.",
    "get_my_instances": "The speaker's own copies, a row each, with their own stats.",
    "get_my_balance": "The speaker's own currency.",
    "list_special_events": "Special events. active=true can be caught now.",
    "list_bot_commands": "The bot's slash commands. Name them in your reply.",
    "get_ball_info": "One collectible's stats. Lower rarity is rarer.",
    "search_collectibles": "Collectibles whose name has a fragment, rarest first.",
    "get_ball_image": "Attach one collectible's artwork to the reply.",
    "look_up_facts": "The owner's notes on: {titles}.",
    "make_image": "Make a picture someone asked for. Prompt in English.",
    "make_song": "Make a song someone asked for. Prompt: genre, mood, instruments.",
    "say_aloud": "Read text aloud as a voice clip, when asked.",
}

# The bot's own texts (2.0.0, Messages and touches): what it says, by name, as (label, default, help).
# An emptied one is the default again, since Discord can't send an empty message.
MESSAGES: dict[str, tuple[str, str, str]] = {
    "budget_spent": (
        "When the day's requests are spent",
        "I've used up my thinking budget for today — I'll be back to my chatty self tomorrow!",
        "",
    ),
    "cooldown": (
        "/chat, too soon after the last one",
        "Give me a moment to catch up — try again in {seconds}s.",
        "{seconds}: how long until they may ask again.",
    ),
    "still_working": (
        "/chat, while their last one is still being answered",
        "I'm still working on your last message — give me a moment!",
        "",
    ),
    "too_busy": (
        "/chat, when the waiting list is full",
        "Lots of people are talking to me right now — try again in a minute or two!",
        "",
    ),
    "not_set_up": (
        "/chat, when chat is off or has nothing to answer with",
        "Chat isn't set up on this server yet.",
        "",
    ),
    "no_dms": ("/chat in a DM, when DMs are off", "I don't chat in DMs, only on servers.", ""),
    "wrong_channel": ("/chat in a channel it doesn't chat in", "I can't chat in this channel.", ""),
    "server_off": ("/chat on a server where it stays quiet", "I don't chat on this server.", ""),
    "say_something": ("/chat with nothing to answer", "Say something and I'll answer!", ""),
    "forgotten": ("/forget", "Alright, clean slate!", ""),
    "media_working": ("While a picture, song or speech is made", "-# Working on it…", ""),
    "media_busy": (
        "When too much is being made",
        "Too much is being made right now; ask again in a few minutes.",
        "",
    ),
}

# The kinds an item can be: how the admin page shows it and how a value is read.
TEXT = "text"  # several lines
LINE = "line"  # one line
INT = "int"
FLOAT = "float"
BOOL = "bool"
JSON = "json"


@dataclass(frozen=True)
class Knob:
    name: str
    group: str
    label: str
    default: Any
    kind: str
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    # Shown with a danger mark on the page: a switch that lets the AI do more than read.
    danger: bool = False


GROUPS = (
    "Instructions",
    "Tools",
    "Requests",
    "Tokens",
    "Back-off and pacing",
    "Thinking",
    "Replies",
    "Messages and touches",
    "Records",
    "Debug",
    "Outside lookups",
)


def _number(name, group, label, default, help="", minimum=None, maximum=None) -> Knob:
    kind = FLOAT if isinstance(default, float) else INT
    return Knob(name, group, label, default, kind, help, minimum, maximum)


def _knobs() -> list[Knob]:
    knobs = [
        Knob(
            f"prompt.{name}",
            "Instructions",
            name.replace("_", " ").capitalize(),
            text,
            TEXT,
            f"Fills in {PROMPT_PLACEHOLDERS[name]}. Empty: this block is not sent.",
        )
        for name, text in PROMPT_BLOCKS.items()
    ]
    knobs.append(
        Knob(
            "prompt.order",
            "Instructions",
            "Order of the blocks",
            PROMPT_ORDER,
            LINE,
            "The blocks above by name, separated by semicolons. A block left out is not sent.",
        )
    )
    for name, text in TOOL_DESCRIPTIONS.items():
        note = "Fills in {titles}: the When asked facts." if "{titles}" in text else ""
        knobs.append(Knob(f"tool.{name}", "Tools", name, text, TEXT, f"Its name stays. {note}".strip()))
        knobs.append(Knob(f"tool_short.{name}", "Tools", f"{name}, small-context", SHORT_DESCRIPTIONS[name], LINE, note))
    requests = "Requests"
    tokens = "Tokens"
    pacing = "Back-off and pacing"
    knobs += [
        _number(
            "reply_share_percent",
            requests,
            "Share of a local model's context kept for the reply, %",
            25,
            "With its thinking. The rest caps the request.",
            5,
            90,
        ),
        _number(
            "history_percent",
            requests,
            "History sent, % of the largest request",
            25.0,
            "When Conversation's history tokens is 0.",
            1,
            90,
        ),
        _number(
            "history_percent_metered",
            requests,
            "History sent where Google meters tokens a minute, %",
            12.5,
            "Every lookup round sends it again.",
            1,
            90,
        ),
        _number("history_ceiling", requests, "Most history sent to Google, tokens", 8_000, "", 100),
        _number("history_floor", requests, "Least history sent to a local model, tokens", 500, "", 0),
        _number(
            "fit_margin",
            requests,
            "Tokens kept spare when lookups are cut to fit",
            200,
            "The estimate errs high, but not by a fixed amount.",
            0,
        ),
        Knob(
            "empty_reply_retry",
            requests,
            "Ask again, once, after an empty reply",
            True,
            BOOL,
            "A small local model sometimes answers with nothing; asked again, it answers.",
        ),
        _number("google_turn_seconds", requests, "Longest Google turn, seconds", 180.0, "", 10),
        _number(
            "google_turn_seconds_small",
            requests,
            "Longest Google turn on a small model, seconds",
            300.0,
            "It waits for its token window.",
            10,
        ),
        _number(
            "local_turn_extra_seconds",
            requests,
            "A local turn's time on top of its rounds, seconds",
            30.0,
            "A local turn may take the provider's timeout for every round, and this.",
            0,
        ),
        _number(
            "chars_per_token_text",
            tokens,
            "Characters per token, text",
            4.0,
            "Digits count one each. Lower: the estimate errs higher.",
            0.5,
            20,
        ),
        _number("chars_per_token_tools", tokens, "Characters per token, tool declarations", 3.8, "", 0.5, 20),
        _number("chars_per_token_data", tokens, "Characters per token, lookups (JSON)", 2.3, "", 0.5, 20),
        _number(
            "estimate_learning",
            tokens,
            "How fast the estimate follows the server's count",
            0.3,
            "0: trust our estimate only. 1: take the server's last count.",
            0,
            1,
        ),
        _number(
            "minute_off_min",
            pacing,
            "After a 429, wait at least, seconds",
            5.0,
            "Google's own hint is used between these two.",
            0,
        ),
        _number("minute_off_max", pacing, "After a 429, wait at most, seconds", 60.0, "", 1),
        _number(
            "waiting_per_slot",
            pacing,
            "Turns waiting for each local slot before the line is full",
            2,
            "The provider's At most at once, times this.",
            0,
        ),
        Knob(
            "thinking_levels",
            "Thinking",
            "Thinking level by model, when a step says auto",
            {"(^|/)gemma-?4": "minimal"},
            JSON,
            "A pattern matched against the model's name, and minimal, low, medium or high. A model no pattern "
            "matches keeps its own default.",
        ),
        Knob(
            "reasoning_effort",
            "Thinking",
            "Thinking level as an OpenAI-compatible server is asked for it",
            {"minimal": "none", "low": "low", "medium": "medium", "high": "high"},
            JSON,
            "Sent as reasoning_effort. Ollama takes none and then doesn't reason at all.",
        ),
        _number(
            "reply_tokens_short",
            "Replies",
            "Short reply, output tokens",
            512,
            "Where a step sets no output cap of its own. A thinking model's thinking counts against it on Google.",
            16,
        ),
        _number("reply_tokens_normal", "Replies", "Normal reply, output tokens", 2048, "", 16),
        _number("reply_tokens_long", "Replies", "Long reply, output tokens", 8192, "", 16),
        _number("turn_days", "Records", "Turn records kept, days", 30, "", 1),
        Knob(
            "debug_footer_channels",
            "Debug",
            "Add who answered and how long it took, in these channels",
            "",
            LINE,
            "Channel IDs separated by semicolons. Each reply there ends with -# model · seconds.",
        ),
        Knob(
            "edit_endpoints",
            "Outside lookups",
            "Allow edit endpoints",
            False,
            BOOL,
            'Lets the outside lookups marked "reads_only": false run: endpoints of yours that change things, '
            "called when the AI decides a message asks for it. Off: they are never offered, whatever the list "
            "says. On, each still has its who, per_person and per_day.",
            danger=True,
        ),
        Knob(
            "outside_lookups",
            "Outside lookups",
            "Outside lookups (GET and POST)",
            [],
            JSON,
            "Endpoints of your own the AI may read, each a lookup. The address's host stays as written, and only "
            "the named parameters are filled in, after it. keep: characters of the answer kept. Each: "
            '{"name": "weather", "description": "Today\'s weather in a city.", '
            '"url": "https://example.com/weather?city={city}", "params": {"city": "The city."}, '
            '"timeout": 10, "keep": 2000}. A POST one has a fixed url, its parameters in a "body" '
            'template, "reads_only": true, and "per_day" (100 by default). An edit endpoint is POST, PUT or '
            'PATCH with "reads_only": false, and runs only while Allow edit endpoints is on. An answer goes to '
            "the AI as it comes: text in it can try to steer the AI (prompt injection), so list only endpoints "
            "whose answers you trust.",
            danger=True,
        ),
    ]
    return knobs + _touches()


def _touches() -> list[Knob]:
    """Messages and touches (2.0.0): the bot's texts, and small things about how it answers."""
    group = "Messages and touches"
    knobs = [
        Knob(f"text.{name}", group, label, default, LINE, help or "Empty: the default.")
        for name, (label, default, help) in MESSAGES.items()
    ]
    knobs += [
        Knob(
            "cooldown_reaction",
            group,
            "Reaction to a message that came too soon",
            "⏳",
            LINE,
            "An emoji, put on a mention, reply or DM that came within the cooldown or that the full waiting "
            "list turned away. Empty: none.",
        ),
        Knob(
            "working_reaction",
            group,
            "Reaction while answering",
            "",
            LINE,
            "An emoji, such as 💭, put on the mention, reply or DM being answered and taken off after. Empty: none.",
        ),
        Knob("typing", group, "Show typing… while answering a mention, reply or DM", True, BOOL),
        Knob(
            "reply_as_reply",
            group,
            "Answer as a reply to the message",
            False,
            BOOL,
            "A mention, reply or DM is answered as a Discord reply to it, without a ping. /chat answers its "
            "command anyway.",
        ),
        Knob(
            "media_spoiler",
            group,
            "Post pictures, songs and speech as spoilers",
            False,
            BOOL,
            "Each file stays hidden until someone clicks it.",
        ),
        Knob(
            "servers_off",
            group,
            "Servers where it stays quiet",
            "",
            LINE,
            "Server IDs separated by semicolons. Mentions and replies there are left alone, and /chat says so.",
        ),
        Knob(
            "personality_by_server",
            group,
            "Personality by server",
            {},
            JSON,
            "A server ID and the personality used there instead of the Conversation tab's: "
            '{"123456789012345678": "Speak like a pirate."}',
        ),
    ]
    return knobs


KNOBS: dict[str, Knob] = {knob.name: knob for knob in _knobs()}
DEFAULTS: dict[str, Any] = {name: knob.default for name, knob in KNOBS.items()}


class Invalid(ValueError):
    """A value that can't be read as its item's kind, with why."""


def read(name: str, raw: Any) -> Any:
    """`raw` read as item `name`'s kind, or Invalid."""
    knob = KNOBS[name]
    kind = knob.kind
    if kind in (TEXT, LINE):
        if not isinstance(raw, str):
            raise Invalid("Not text.")
        return raw
    if kind == BOOL:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            return raw.strip().lower() in ("true", "on", "1")
        raise Invalid("Not on or off.")
    if kind in (INT, FLOAT):
        if isinstance(raw, bool):
            raise Invalid("Not a number.")
        try:
            number = int(raw) if kind == INT else float(raw)
        except (TypeError, ValueError):
            raise Invalid("Not a whole number." if kind == INT else "Not a number.") from None
        if knob.minimum is not None and number < knob.minimum:
            raise Invalid(f"At least {knob.minimum:g}.")
        if knob.maximum is not None and number > knob.maximum:
            raise Invalid(f"At most {knob.maximum:g}.")
        return number
    if kind == JSON:
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError as e:
                raise Invalid(f"Not JSON: {e}") from None
        if not isinstance(raw, type(knob.default)):
            raise Invalid("Should be a list." if isinstance(knob.default, list) else "Should be an object.")
        checker = _CHECKS.get(name)
        if checker is not None:
            checker(raw)
        return raw
    raise Invalid("Unknown kind.")


def get(config: Any, name: str) -> Any:
    """The value `name` has on this settings row: the owner's override, or the default."""
    default = DEFAULTS[name]
    changed = getattr(config, "overrides", None) or {}
    if name not in changed:
        return default
    try:
        return read(name, changed[name])
    except Invalid:
        return default


# The settings row of the latest turn (use), for code that has no row of its own to hand.
_config: Any = None


def use(config: Any):
    global _config
    _config = config


def value(name: str) -> Any:
    """The value `name` has now: the owner's override on the latest settings row, or the default."""
    return get(_config, name)


def setting(name: str, default: Any) -> Any:
    """A field of the latest settings row (not an override), or `default` before there is one."""
    return getattr(_config, name, default) if _config is not None else default


def reply_tokens(config: Any) -> int | None:
    """The output cap for the settings' reply length."""
    length = getattr(config, "reply_length", "normal") or "normal"
    return get(config, f"reply_tokens_{length}") if f"reply_tokens_{length}" in DEFAULTS else None


# How long a step that fails on the server's side is set aside, each time it fails again in a row:
# the Limits tab's back-off, or this.
BACKOFF_SECONDS = (60.0, 120.0, 300.0, 900.0)


def backoff_seconds() -> tuple[float, ...]:
    """The Limits tab's back-off, in seconds."""
    text = setting("backoff_minutes", "")
    try:
        steps = tuple(float(part) * 60 for part in str(text).split(";") if part.strip())
    except ValueError:
        steps = ()
    return tuple(s for s in steps if s > 0) or BACKOFF_SECONDS


_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")


def fill(text: str, **values: Any) -> str:
    """`text` with each {name} that has a value filled in; any other braces stay as they are."""
    return _PLACEHOLDER_RE.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text)


def prompt_order() -> list[str]:
    """The system prompt's blocks, by name, in the order they go."""
    order: list[str] = []
    for name in value("prompt.order").replace(",", ";").split(";"):
        name = name.strip()
        if name in PROMPT_BLOCKS and name not in order:
            order.append(name)
    return order


def channel_ids(text: str) -> set[int]:
    return {int(part) for part in re.split(r"[;,\s]+", text or "") if part.isdigit()}


def message(name: str, **values: Any) -> str:
    """One of the bot's texts (MESSAGES): the owner's, or the default when theirs is empty."""
    return fill(value(f"text.{name}").strip() or DEFAULTS[f"text.{name}"], **values)


def server_off(guild_id: int | None) -> bool:
    """Whether the server is one where the bot stays quiet (Messages and touches)."""
    return guild_id is not None and guild_id in channel_ids(value("servers_off"))


def personality_for(config: Any, guild_id: int | None) -> str:
    """The personality for a turn: the server's own (Personality by server), or the Conversation tab's."""
    own = get(config, "personality_by_server").get(str(guild_id)) if guild_id is not None else None
    return own if own and own.strip() else getattr(config, "personality", "")


# --- Outside lookups (GET) ---

OUTSIDE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
OUTSIDE_TIMEOUT = 10
OUTSIDE_KEEP = 2_000
OUTSIDE_KEEP_MAX = 20_000
# A POST lookup always has a daily cap (a GET one only if the owner gives it one).
OUTSIDE_POST_PER_DAY = 100
OUTSIDE_PER_DAY_MAX = 10_000
# An edit endpoint ("reads_only": false): its defaults are tighter.
EDIT_PER_DAY = 20
EDIT_PER_PERSON = 5
WHO = ("everyone", "managers")
OUTSIDE_METHODS = ("GET", "POST", "PUT", "PATCH")
OUTSIDE_KEYS = {
    "name", "description", "url", "params", "timeout", "keep", "on",
    "method", "body", "reads_only", "headers", "per_day", "who", "per_person",
}
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")


def body_placeholders(body) -> set[str]:
    """The {name}s in a POST body template's strings; its keys stay as written."""
    if isinstance(body, str):
        return set(_PLACEHOLDER_RE.findall(body))
    parts = body.values() if isinstance(body, dict) else body if isinstance(body, list) else ()
    return set().union(*(body_placeholders(part) for part in parts))


def is_edit(item: dict) -> bool:
    """Whether a lookup is an edit endpoint: one the owner marked "reads_only": false."""
    return item.get("reads_only") is False


def outside_per_day(item: dict) -> int:
    """A lookup's daily cap for the whole bot: its own, or 20 for an edit endpoint, 100 for another
    POST one; 0 is none (only GET may have none)."""
    if is_edit(item):
        default = EDIT_PER_DAY
    else:
        default = 0 if item.get("method", "GET") == "GET" else OUTSIDE_POST_PER_DAY
    return item.get("per_day", default)


def outside_per_person(item: dict) -> int:
    """A lookup's daily cap per person: its own, or 5 for an edit endpoint; 0 is none."""
    return item.get("per_person", EDIT_PER_PERSON if is_edit(item) else 0)


def outside_who(item: dict) -> str:
    """Who may have the AI use it: its own, or members with Manage Messages for an edit endpoint."""
    return item.get("who", "managers" if is_edit(item) else "everyone")


def _check_outside(items: list):
    seen: set[str] = set()
    for index, item in enumerate(items, 1):
        where = f"Lookup {index}"
        if not isinstance(item, dict):
            raise Invalid(f"{where}: should be an object.")
        if stray := sorted(set(item) - OUTSIDE_KEYS):
            known = ", ".join(sorted(OUTSIDE_KEYS))
            raise Invalid(f"{where}: {', '.join(stray)} isn't something a lookup has ({known}).")
        name = item.get("name")
        if not isinstance(name, str) or not OUTSIDE_NAME_RE.match(name):
            raise Invalid(f"{where}: name should be 3 to 41 lowercase letters, digits or _, starting with a letter.")
        if name in TOOL_DESCRIPTIONS or name in seen:
            raise Invalid(f"{where}: the name {name} is taken.")
        seen.add(name)
        description = item.get("description")
        if not isinstance(description, str) or not description.strip():
            raise Invalid(f"{where}: needs a description, which is how the AI knows when to use it.")
        url = item.get("url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise Invalid(f"{where}: url should start with http:// or https://.")
        if "{" in (urlsplit(url).netloc or "{"):
            raise Invalid(f"{where}: the address's host is fixed; parameters go after it.")
        method = item.get("method", "GET")
        if method not in OUTSIDE_METHODS:
            raise Invalid(f'{where}: method should be "GET", "POST", "PUT" or "PATCH".')
        if method != "GET":
            if not isinstance(item.get("reads_only"), bool):
                raise Invalid(
                    f'{where}: a {method} lookup needs "reads_only": true, your word that the endpoint only '
                    'reads and changes nothing, or "reads_only": false for an edit endpoint, which runs only '
                    "while Allow edit endpoints is on."
                )
            if _PLACEHOLDER_RE.search(url):
                raise Invalid(f"{where}: a {method} lookup's url is fixed; its parameters go in the body.")
            if item.get("body") is not None and not isinstance(item["body"], (dict, list)):
                raise Invalid(f"{where}: body should be a JSON object or list.")
        elif "body" in item:
            raise Invalid(f"{where}: a GET lookup has no body; its parameters go in the url.")
        elif item.get("reads_only") is False:
            raise Invalid(f'{where}: an edit endpoint is POST, PUT or PATCH, not GET.')
        if outside_who(item) not in WHO:
            raise Invalid(f'{where}: who should be "everyone" or "managers" (members with Manage Messages).')
        params = item.get("params", {})
        if not isinstance(params, dict) or not all(
            isinstance(k, str) and re.match(r"^[a-z_]+$", k) and isinstance(v, str) for k, v in params.items()
        ):
            raise Invalid(f'{where}: params should be {{"name": "what it is"}}, with lowercase names.')
        unknown = set(_PLACEHOLDER_RE.findall(url)) - set(params)
        if unknown:
            raise Invalid(f"{where}: the url uses {', '.join(sorted(unknown))}, which params doesn't name.")
        unknown = body_placeholders(item.get("body")) - set(params)
        if unknown:
            raise Invalid(f"{where}: the body uses {', '.join(sorted(unknown))}, which params doesn't name.")
        headers = item.get("headers", {})
        if not isinstance(headers, dict) or not all(
            isinstance(k, str) and _HEADER_NAME_RE.match(k) and isinstance(v, str) and not {"\r", "\n"} & set(v)
            for k, v in headers.items()
        ):
            raise Invalid(f'{where}: headers should be {{"Name": "value"}}; a value may be env:NAME or file:/path.')
        for key, number, low in (
            ("per_day", outside_per_day(item), 0 if method == "GET" else 1),
            ("per_person", outside_per_person(item), 0),
        ):
            if isinstance(number, bool) or not isinstance(number, int) or not low <= number <= OUTSIDE_PER_DAY_MAX:
                raise Invalid(f"{where}: {key} should be a whole number from {low} to {OUTSIDE_PER_DAY_MAX:,}.")
        for key, low, high in (("timeout", 1, 60), ("keep", 100, OUTSIDE_KEEP_MAX)):
            number = item.get(key, low)
            if isinstance(number, bool) or not isinstance(number, int) or not low <= number <= high:
                raise Invalid(f"{where}: {key} should be a whole number from {low} to {high}.")


LEVELS = ("minimal", "low", "medium", "high")


def _check_levels(levels: dict):
    for pattern, level in levels.items():
        try:
            re.compile(pattern)
        except re.error as e:
            raise Invalid(f"{pattern!r} isn't a pattern: {e}") from None
        if level not in LEVELS:
            raise Invalid(f"{level!r} should be minimal, low, medium or high.")


def _check_effort(efforts: dict):
    for level, effort in efforts.items():
        if level not in LEVELS or not isinstance(effort, str):
            raise Invalid("Give minimal, low, medium and high each a word, such as none or low.")


def _check_by_server(personalities: dict):
    for server, text in personalities.items():
        if not str(server).isdigit() or not isinstance(text, str):
            raise Invalid('Give each server ID a personality: {"123456789012345678": "Speak like a pirate."}')


_CHECKS = {
    "outside_lookups": _check_outside,
    "thinking_levels": _check_levels,
    "reasoning_effort": _check_effort,
    "personality_by_server": _check_by_server,
}


def outside_lookups() -> list[dict]:
    """
    The owner's outside lookups that are on, each with its method, timeout, caps, who and how much it
    keeps. Edit endpoints only while Allow edit endpoints is on.
    """
    edits_allowed = value("edit_endpoints")
    return [
        {
            **item,
            "method": item.get("method", "GET"),
            "params": dict(item.get("params") or {}),
            "headers": dict(item.get("headers") or {}),
            "edit": is_edit(item),
            "who": outside_who(item),
            "per_day": outside_per_day(item),
            "per_person": outside_per_person(item),
            "timeout": item.get("timeout") or OUTSIDE_TIMEOUT,
            "keep": item.get("keep") or OUTSIDE_KEEP,
        }
        for item in value("outside_lookups")
        if item.get("on", True) and (edits_allowed or not is_edit(item))
    ]
