"""
How many input tokens aichat's requests cost under each built-in profile, against a dummy world.

It runs the real client (run_chat) with a scripted stand-in for the model, so every request is
exactly what the bot would send: the real system prompt, tool declarations and tool results, the
history cut to the profile's token budget, lists cut to its row limits and request cap, and its
number of tool rounds. Each request is then counted two ways:

- est:  aichat's own estimate (aichat/ext/tokens.py), the number the caps work from.
- real: Gemma 4's real tokenizer and chat template, when a tokenizer folder is given.

The estimate is meant to land a little above the real count; a ratio under 1.00 means it ran low.

Run from the repository root:

    uv run --group dev python scripts/measure_tokens.py
    uv run --group dev --with transformers --with jinja2 python scripts/measure_tokens.py <tokenizer dir>

<tokenizer dir> holds tokenizer.json and chat_template.jinja from the google/gemma-4-26b-a4b-it
repository on Hugging Face (accepting Gemma's terms there is needed to download them).
"""

import asyncio
import os
import random
import sys
import tempfile
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(REPO, "tests")
sys.path[:0] = [os.path.join(TESTS, "stubs"), TESTS, REPO]
os.environ["AICHAT_TEST_DB"] = os.path.join(tempfile.mkdtemp(prefix="aichat-measure-"), "db.sqlite3")
os.environ["DJANGO_SETTINGS_MODULE"] = "django_settings"

import django  # noqa: E402

django.setup()
from django.core.management import call_command  # noqa: E402

call_command("migrate", run_syncdb=True, verbosity=0)

from bd_models.models import Ball, BallInstance, Player, Special  # noqa: E402
from google.genai import types  # noqa: E402

import aichat.ext.client as client_mod  # noqa: E402
from aichat.ext.cog import _build_system_prompt, _fit_history  # noqa: E402
from aichat.ext.profiles import GEMINI_PROFILE, GEMMA_PROFILE  # noqa: E402
from aichat.ext.tokens import content_tokens, request_tokens  # noqa: E402
from aichat.models import DEFAULT_PERSONALITY  # noqa: E402

SPEAKER = 42
MAX_HISTORY = 12  # the settings default

random.seed(7)
NAMES = """Afghanistan Albania Algeria Andorra Angola Argentina Armenia Australia Austria Azerbaijan Bahamas
Bahrain Bangladesh Barbados Belarus Belgium Belize Benin Bhutan Bolivia Botswana Brazil Brunei Bulgaria Burundi
Cambodia Cameroon Canada Chad Chile China Colombia Comoros Croatia Cuba Cyprus Czechia Denmark Djibouti Dominica
Ecuador Egypt Eritrea Estonia Eswatini Ethiopia Fiji Finland France Gabon Gambia Georgia Germany Ghana Greece
Grenada Guatemala Guinea Guyana Haiti Honduras Hungary Iceland India Indonesia Iran Iraq Ireland Israel Italy
Jamaica Japan Jordan Kazakhstan Kenya Kiribati Kosovo Kuwait Laos Latvia Lebanon Lesotho Liberia Libya
Liechtenstein Lithuania Luxembourg Madagascar Malawi Malaysia Maldives Mali Malta Mauritania Mauritius Mexico
Moldova Monaco Mongolia Montenegro Morocco Mozambique Myanmar Namibia Nauru Nepal Netherlands Nicaragua Niger
Nigeria Norway Oman Pakistan Palau Panama Paraguay Peru Philippines Poland Portugal Qatar Romania Russia Rwanda
Samoa Senegal Serbia Seychelles Singapore Slovakia Slovenia Somalia Spain Sudan Suriname Sweden Switzerland Syria
Tajikistan Tanzania Thailand Togo Tonga Tunisia Turkey Turkmenistan Tuvalu Uganda Ukraine Uruguay Uzbekistan
Vanuatu Venezuela Vietnam Yemen Zambia Zimbabwe""".split()
LONG = ["United States of America", "Democratic Republic of the Congo", "United Kingdom", "Saudi Arabia",
        "South Africa", "New Zealand", "Central African Republic", "Papua New Guinea", "Sri Lanka", "Ivory Coast"]
SHORT = {"United States of America": "USA", "Democratic Republic of the Congo": "DR Congo", "United Kingdom": "UK",
         "Central African Republic": "CAR"}
EVENTS = [("Shiny", "✨"), ("Halloween 2026", "🎃"), ("Winter Fest", "❄️"), ("Anniversary", "🎉"),
          ("Summer Splash", "🌊"), ("Lunar New Year", "🧧"), ("Spring Bloom", "🌸"), ("Retro Pixel", "👾")]


async def build_world(species=170, owned_kinds=130, instances=650):
    """A big collection: 650 copies of 130 kinds, out of 170, with 8 events."""
    player = await Player.objects.acreate(discord_id=SPEAKER, money=12345)
    balls = []
    for name in (LONG + NAMES)[:species]:
        balls.append(await Ball.objects.acreate(
            country=name, short_name=SHORT.get(name), rarity=round(random.uniform(0.05, 12), 2),
            attack=random.randint(300, 4000), health=random.randint(300, 4000),
            capacity_name=f"{name} Resolve",
            capacity_description=f"Boosts own attack by {random.randint(5, 40)}% for two turns when health "
            f"drops below half, then {random.choice(['heals', 'shields', 'weakens the opponent'])}.",
            credits="Artwork by someone on the art team",
        ))
    specials = [
        await Special.objects.acreate(name=name, emoji=emoji, catch_phrase=f"A {name.lower()} card appeared!",
                                      tradeable=i % 2 == 0)
        for i, (name, emoji) in enumerate(EVENTS)
    ]
    kinds = balls[:owned_kinds]
    for n in range(instances):
        await BallInstance.objects.acreate(
            ball=kinds[n % owned_kinds] if n < owned_kinds else random.choice(kinds), player=player,
            special=random.choice(specials) if random.random() < 0.08 else None,
            favorite=random.random() < 0.05,
            attack_bonus=random.randint(-20, 20), health_bonus=random.randint(-20, 20),
        )


SENTENCES = [
    "honestly that pull was wild, I did not expect to get it this early in the season",
    "do you think it's worth trading my duplicates or should I keep them for later",
    "lol yeah the last event was rough, I only caught two of the special ones",
    "what would you pick if you could only keep one card from the whole collection",
]
REPLIES = [
    "Ooh, that's a great pull! Early ones like that are always the best feeling.",
    "I'd hang on to the duplicates for now — trades tend to get better once an event starts.",
    "Two specials from that event is honestly not bad, plenty of people got none at all!",
    "Tough call, but I'd keep the rarest one you own; the rest you can always catch again.",
]


def _fill(pool, length):
    out = ""
    while len(out) < length:
        out += random.choice(pool) + ". "
    return out[:length].strip()


def history(user_len, bot_len) -> list[types.Content]:
    """MAX_HISTORY - 1 earlier messages, as the cog reads them."""
    out = []
    for i in range(MAX_HISTORY - 1):
        if i % 2 == 0:
            out.append(types.UserContent(parts=[types.Part.from_text(text=f"alice: {_fill(SENTENCES, user_len)}")]))
        else:
            out.append(types.ModelContent(parts=[types.Part.from_text(text=_fill(REPLIES, bot_len))]))
    while out and out[0].role == "model":
        out.pop(0)
    return out


HISTORIES = {
    "typical history (user ~90, bot ~300 chars)": (90, 300),
    "long history (user ~500, bot ~1200 chars)": (500, 1200),
    "max-length history (2000 / 2000 chars)": (2000, 2000),
}
# What the stand-in model asks for, round by round, before it answers.
SCENARIOS = {
    "plain chat": [],
    "1 lookup": [("get_my_collection", {})],
    "1 lookup, asks 100 rows": [("get_my_collection", {"limit": 100})],
    "2 lookups": [("get_my_collection", {"sort_by": "rarest"}), ("get_my_instances", {"sort_by": "best_attack"})],
    "4 lookups, 100 rows": [("get_my_collection", {"limit": 100}), ("get_my_instances", {"limit": 100}),
                            ("get_ball_info", {"name": "France"}), ("list_special_events", {})],
}


class ScriptedModel:
    """Calls the scenario's tools one round at a time, then answers. Records every request."""

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.requests = []
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, model, contents, config):
        self.requests.append((list(contents), config))
        n = len(self.requests)
        if config.tools and n <= len(self.rounds):
            name, args = self.rounds[n - 1]
            call = types.FunctionCall(name=name, args=args)
            content = types.Content(role="model", parts=[types.Part.from_function_call(name=name, args=args)])
            return SimpleNamespace(text=None, function_calls=[call], candidates=[SimpleNamespace(content=content)])
        content = types.Content(role="model", parts=[types.Part.from_text(text="Here you go!")])
        return SimpleNamespace(text="Here you go!", function_calls=None, candidates=[SimpleNamespace(content=content)])


def _decls(config):
    return [d for tool in config.tools or [] for d in tool.function_declarations or []]


class GemmaCounter:
    """Real counts with Gemma 4's tokenizer and chat template."""

    def __init__(self, folder):
        from transformers import PreTrainedTokenizerFast

        self.tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(folder, "tokenizer.json"))
        with open(os.path.join(folder, "chat_template.jinja")) as f:
            self.tok.chat_template = f.read()
        self.tok.bos_token = "<bos>"

    def count(self, system, contents, decls):
        messages = [{"role": "system", "content": system}]
        for content in contents:
            calls = [p.function_call for p in content.parts if p.function_call]
            answers = [p.function_response for p in content.parts if p.function_response]
            if calls:
                messages.append({"role": "assistant", "tool_calls": [
                    {"type": "function", "function": {"name": c.name, "arguments": dict(c.args or {})}} for c in calls
                ]})
            elif answers:
                messages[-1]["tool_responses"] = [{"name": a.name, "response": a.response} for a in answers]
            else:
                role = "assistant" if content.role == "model" else "user"
                messages.append({"role": role, "content": "".join(p.text or "" for p in content.parts)})
        tools = [{"type": "function", "function": {"name": d.name, "description": d.description,
                                                   "parameters": d.parameters_json_schema}} for d in decls]
        text = self.tok.apply_chat_template(messages, tools=tools or None, tokenize=False, add_generation_prompt=True)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


async def measure(profile, counter):
    system = _build_system_prompt(DEFAULT_PERSONALITY, speaker="alice")
    tpm = profile.tokens_per_minute
    print(f"\n=== {profile.key} profile: {', '.join(profile.models)} ===")
    print(f"caps: {tpm} tokens a minute per model, largest request {profile.max_request_tokens}, "
          f"history {profile.history_tokens} tokens, {profile.tool_rounds} rounds, "
          f"rows {profile.rows_default}/{profile.rows_max}")
    for hname, (user_len, bot_len) in HISTORIES.items():
        random.seed(11)
        earlier = history(user_len, bot_len)
        current = types.UserContent(parts=[types.Part.from_text(text="alice: what's my rarest one, and its stats?")])
        if profile.history_tokens:
            earlier = _fit_history(earlier, profile.history_tokens - content_tokens(current))
        print(f"\n-- {hname}: {len(earlier)} earlier messages sent")
        for sname, rounds in SCENARIOS.items():
            model = ScriptedModel(rounds)
            client_mod.genai = SimpleNamespace(Client=lambda **kwargs: model)
            await client_mod.run_chat(
                api_key="-", models=[profile.models[0]], system_prompt=system, history=earlier + [current],
                discord_id=SPEAKER, allow_stats=True, allow_artwork=True, allow_events=True, profile=profile,
            )
            ests, reals = [], []
            for contents, config in model.requests:
                ests.append(request_tokens(system, _decls(config), contents))
                if counter:
                    reals.append(counter.count(system, contents, _decls(config)))
            shown = reals or ests
            line = f"  {sname:26s} requests={shown}  turn={sum(shown):6d}"
            if tpm:
                line += f"  turns/min/model={tpm / sum(shown):5.1f}"
            if reals:
                line += f"  est/real={sum(ests) / sum(reals):4.2f}"
            print(line)


async def main():
    counter = GemmaCounter(sys.argv[1]) if len(sys.argv) > 1 else None
    if counter is None:
        print("No tokenizer folder given: showing aichat's estimates only (see the docstring).")
    await build_world()
    for profile in (GEMINI_PROFILE, GEMMA_PROFILE):
        await measure(profile, counter)


if __name__ == "__main__":
    asyncio.run(main())
