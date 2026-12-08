"""
Check the built-in profiles against the real API with your own key: a few requests per model.

What it checks, per model:
- that the model answers at all on this key (and how long it takes);
- Google's own input-token count next to aichat's estimate, so you can see how far off it is;
- whether the model sends thinking text back (aichat strips it before re-sending), with the
  same thinking level aichat asks for (minimal on Gemma 4);
- whether it calls a tool when it should, with arguments aichat understands, and then answers
  from the tool result.

Then it asks Gemini Decision 1 to plan a few sample messages, the way `decide_lookups` does,
and prints each answer with its confidence next to the plan aichat would make from it.

It makes about 3 requests per model (12 in all) and one Decision request per sample (14), well
inside every free-tier limit. Nothing is stored. Run from the repository root:

    GEMINI_API_KEY=... uv run --group dev python scripts/live_check.py
    GEMINI_API_KEY=... uv run --group dev python scripts/live_check.py gemma-4-31b-it   # one model
    GEMINI_API_KEY=... uv run --group dev python scripts/live_check.py decide           # Decision only

`local` checks a local model (or a hosted OpenAI-compatible gateway) instead, through the same
client aichat uses, with the same three requests, then one as big as aichat will send for the
given context size (default 8192), to see whether the server takes it whole. Set LOCAL_API_KEY
if the server wants a key. No Google key is needed:

    uv run --group dev python scripts/live_check.py local http://localhost:11434/v1 gemma4:e4b
    uv run --group dev python scripts/live_check.py local http://localhost:11434/v1 gemma4:e4b 16384
"""

import asyncio
import logging
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(REPO, "tests")
sys.path[:0] = [os.path.join(TESTS, "stubs"), TESTS, REPO]
os.environ["AICHAT_TEST_DB"] = os.path.join(tempfile.mkdtemp(prefix="aichat-live-"), "db.sqlite3")
os.environ["DJANGO_SETTINGS_MODULE"] = "django_settings"

import django  # noqa: E402

django.setup()

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from aichat.ext.client import thinking_config  # noqa: E402
from aichat.ext.cog import _build_system_prompt  # noqa: E402
from aichat.ext.decide import (  # noqa: E402
    DECISION_MODEL,
    conversation_text,
    decision_client,
    questions,
    read_plan,
)
from aichat.ext.local import REPLY_SHARE, LocalClient  # noqa: E402
from aichat.ext.profiles import GEMINI_PROFILE, GEMMA_PROFILE  # noqa: E402
from aichat.ext.quota import LOCAL_PREFIX, is_daily_quota_error  # noqa: E402
from aichat.ext.tokens import request_tokens  # noqa: E402
from aichat.ext.tools import build_tools  # noqa: E402
from aichat.models import DEFAULT_PERSONALITY  # noqa: E402

# Twice the text, taken whole, counts close to twice the tokens (a little under: the system prompt
# and the request's own markers don't double).
CUT_GROWTH = 1.8

# Stands in for a real collection: the shape get_my_collection returns, with a few rows.
FAKE_COLLECTION = {
    "total_owned": 41, "unique_species": 17, "species_available": 120, "completion_percent": 14.2,
    "specials_owned": 2, "favorites_owned": 1, "matching_species": 17, "sorted_by": "strongest",
    "results": [
        {"name": "Germany", "count": 3, "rarity": 1.4, "attack": 3120, "health": 1980, "last_caught": "2026-12-01"},
        {"name": "Japan", "count": 1, "rarity": 0.6, "attack": 2890, "health": 2410, "last_caught": "2026-11-20"},
    ],
    "collectible_name": "countryballs",
}


# Every lookup on, as on a server with stats, events and a currency enabled.
ALL_LOOKUPS = {
    "get_my_collection", "get_my_instances", "get_my_balance", "list_special_events",
    "get_ball_info", "search_collectibles",
}
# (the conversation, oldest first, with the bot's lines starting "bot: "; the lookup expected).
DECISION_SAMPLES = [
    (["alice: hey! how are you today?"], "chat"),
    (["alice: what's my rarest countryball?"], "collection"),
    (["alice: show me my whole collection"], "collection"),
    (["alice: what's my strongest special copy?"], "copies"),
    (["alice: how many coins do I have?"], "balance"),
    (["alice: are there any events going on right now?"], "events"),
    (["alice: how many Frances do I have?"], "collection"),
    (["alice: what's Germany's attack stat?"], "collectible"),
    (["alice: what's my rarest countryball?", "bot: Your rarest is Chad: you have one.", "alice: and the strongest?"],
     "collection"),
    (["alice: which of my favourites is the rarest?"], "copies"),
    (["alice: show me my special ones"], "copies"),
    (["alice: what did I catch last?"], "copies"),
    (["alice: list my 5 weakest copies"], "copies"),
    (["alice: what's my best roll on health?"], "copies"),
]


def _history(lines: list[str]) -> list[types.Content]:
    return [
        types.Content(role="model", parts=[types.Part.from_text(text=line.removeprefix("bot: "))])
        if line.startswith("bot: ")
        else types.UserContent(parts=[types.Part.from_text(text=line)])
        for line in lines
    ]


async def check_decision(key: str):
    print(f"\n=== {DECISION_MODEL} ===")
    client = decision_client(key, timeout_seconds=30)
    asked = questions(ALL_LOOKUPS)
    as_expected = 0
    for lines, expected in DECISION_SAMPLES:
        print(f"  {lines[-1]!r}" + (f" (after {len(lines) - 1} earlier lines)" if len(lines) > 1 else ""))
        started = time.monotonic()
        try:
            response = await client.aio.decisions.create(
                model=DECISION_MODEL, input=conversation_text(_history(lines)), questions=asked
            )
        except Exception as e:
            print(f"    FAILED ({type(e).__name__}, status {getattr(e, 'status_code', None)}): {e}")
            if getattr(e, "status_code", None) in (400, 401, 403, 404):
                return
            continue
        elapsed = time.monotonic() - started
        answers = response.answers or {}
        said = []
        for name, answer in answers.items():
            if getattr(answer, "choice", None) is not None:
                said.append(f"{name}={answer.choice} ({answer.confidence:.2f})")
            elif getattr(answer, "noul", None) is not None:
                said.append(f"{name}={answer.noul:.2f}")
        usage = getattr(getattr(response, "usage", None), "total_input_tokens", None)
        print(f"    {elapsed:.2f}s, input tokens {usage}: {', '.join(said)}")
        feedback = getattr(response, "prompt_feedback", None)
        if getattr(feedback, "block_reason", None):
            print(f"    BLOCKED: {feedback.block_reason}")
            continue
        plan = read_plan(answers, ALL_LOOKUPS, 100)
        what = "no tools" if not plan.tools else f"runs {plan.lookup}({plan.args})" if plan.lookup else "function calling"
        lookup = getattr(answers.get("lookup"), "choice", None)
        mark = "as expected" if lookup == expected else f"DIFFERENT, expected {expected}"
        as_expected += lookup == expected
        print(f"    plan: {what} ({plan.reason}); lookup {mark}")
    print(f"  {as_expected} of {len(DECISION_SAMPLES)} lookups as expected")


def _thoughts(response) -> int:
    parts = response.candidates[0].content.parts or [] if response.candidates else []
    return sum(len(p.text or "") for p in parts if p.thought)


def _usage(response) -> int | None:
    return getattr(getattr(response, "usage_metadata", None), "prompt_token_count", None)


async def check(client: genai.Client | LocalClient, model: str):
    print(f"\n=== {model} ===")
    system = _build_system_prompt(DEFAULT_PERSONALITY, speaker="alice")
    decls, _ = build_tools(False, False, False, 10, 30)
    thinking = thinking_config(model)
    config = types.GenerateContentConfig(
        system_instruction=system, tools=[types.Tool(function_declarations=decls)], thinking_config=thinking
    )

    async def ask(contents, cfg, label):
        estimate = request_tokens(system, decls if cfg.tools else [], contents)
        started = time.monotonic()
        try:
            response = await client.aio.models.generate_content(model=model, contents=contents, config=cfg)
        except Exception as e:
            kind = "daily quota" if is_daily_quota_error(e) else type(e).__name__
            print(f"  {label}: FAILED ({kind}): {e}")
            return None
        reported = _usage(response)
        ratio = f"{estimate / reported:.2f}" if reported else "n/a"
        print(f"  {label}: {time.monotonic() - started:.1f}s, input tokens reported {reported}, "
              f"estimated {estimate} (est/real {ratio}), thinking chars sent back {_thoughts(response)}")
        return response

    hello = [types.UserContent(parts=[types.Part.from_text(text="alice: hey! how are you today?")])]
    response = await ask(hello, config, "plain chat")
    if response is None:
        return
    print(f"    reply: {(response.text or '').strip()[:160]!r}")

    question = [types.UserContent(parts=[types.Part.from_text(text="alice: what's my strongest card?")])]
    response = await ask(question, config, "tool question")
    if response is None:
        return
    calls = response.function_calls or []
    if not calls:
        print(f"    NO TOOL CALL. It answered: {(response.text or '').strip()[:160]!r}")
        return
    print(f"    called: {', '.join(f'{c.name}({dict(c.args or {})})' for c in calls)}")
    if calls[0].name not in {d.name for d in decls}:
        print("    UNKNOWN TOOL NAME")
        return
    model_turn = response.candidates[0].content
    model_turn = types.Content(role="model", parts=[p for p in model_turn.parts if not (p.thought and not p.function_call)])
    results = types.Content(role="user", parts=[
        types.Part.from_function_response(name=c.name, response=FAKE_COLLECTION) for c in calls
    ])
    answer_config = types.GenerateContentConfig(system_instruction=system, thinking_config=thinking)
    final = await ask(question + [model_turn, results], answer_config, "answer")
    if final is not None:
        text = (final.text or "").strip()
        print(f"    reply: {text[:200]!r}")
        print(f"    used the tool result: {'yes' if 'Germany' in text else 'NO (Germany is the strongest)'}")


async def check_context(client: LocalClient, name: str, context: int):
    """
    Whether the server takes a request as big as aichat sends for this context size.

    Ollama runs a model with a smaller context than most models allow unless OLLAMA_CONTEXT_LENGTH
    says otherwise, and cuts a longer request down to fit without an error. The same text is sent at
    half the size and at full size: taken whole, the second counts close to twice the first, whatever
    the tokenizer; cut, it counts much less.
    """
    print(f"\n=== {name}: requests as big as local_context_tokens={context} allows ===")
    system = "Answer with the single word OK."
    line = "alice: the tide came in over the harbour wall again this evening, and the boats rocked."
    full = int((context - context // REPLY_SHARE) * 0.9)
    lines = 1
    while request_tokens(system, [], [types.UserContent(parts=[types.Part.from_text(text=line)])] * lines) < full:
        lines += 1
    counts = []
    for size in (lines // 2, lines):
        body = {
            "model": name,
            "messages": [{"role": "system", "content": system}] + [{"role": "user", "content": line}] * size,
            "stream": False,
        }
        estimate = request_tokens(system, [], [types.UserContent(parts=[types.Part.from_text(text=line)])] * size)
        started = time.monotonic()
        try:
            data = await client._post(body)
        except Exception as e:
            print(f"  FAILED ({type(e).__name__}): {e}")
            return
        reported = (data.get("usage") or {}).get("prompt_tokens")
        print(f"  about {estimate} tokens sent: {time.monotonic() - started:.1f}s, input tokens reported {reported}")
        counts.append(reported)
    half, whole = counts
    if not half or not whole:
        print("  The server reports no token counts, so this can't tell. aichat still works.")
    elif whole < half * CUT_GROWTH:
        print(f"  CUT: twice the text counted only {whole / half:.2f} times as much. The server's context is "
              f"smaller than {context}: for Ollama, set OLLAMA_CONTEXT_LENGTH={context} on the Ollama server "
              f"(or lower local_context_tokens).")
    else:
        print(f"  Taken whole: twice the text counted {whole / half:.2f} times as much.")


async def check_local(args: list[str]):
    if len(args) < 2:
        sys.exit("usage: live_check.py local <base url> <model> [context tokens]")
    base_url, name = args[0], args[1]
    context = int(args[2]) if len(args) > 2 else 8192
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    client = LocalClient(
        base_url=base_url, api_key=os.environ.get("LOCAL_API_KEY", ""), timeout=300, context_tokens=context
    )
    print(f"Sending to {client.url}")
    await check(client, LOCAL_PREFIX + name)
    await check_context(client, name, context)


async def main():
    if sys.argv[1:2] == ["local"]:
        await check_local(sys.argv[2:])
        return
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY to the key the bot uses.")
    models = sys.argv[1:] or [*GEMINI_PROFILE.models, *GEMMA_PROFILE.models, DECISION_MODEL]
    if "decide" in models:
        models = [DECISION_MODEL if m == "decide" else m for m in models]
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90_000))
    for model in models:
        if model == DECISION_MODEL:
            await check_decision(key)
        else:
            await check(client, model)


if __name__ == "__main__":
    asyncio.run(main())
