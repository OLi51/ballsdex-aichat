"""
Check the built-in profiles against the real API with your own key: a few requests per model.

What it checks, per model:
- that the model answers at all on this key (and how long it takes);
- Google's own input-token count next to aichat's estimate, so you can see how far off it is;
- whether the model sends thinking text back (aichat strips it before re-sending), with the
  same thinking level aichat asks for (minimal on Gemma 4);
- whether it calls a tool when it should, with arguments aichat understands, and then answers
  from the tool result.

It makes about 3 requests per model (12 in all), well inside every free-tier limit. Nothing is
stored. Run from the repository root:

    GEMINI_API_KEY=... uv run --group dev python scripts/live_check.py
    GEMINI_API_KEY=... uv run --group dev python scripts/live_check.py gemma-4-31b-it   # one model
"""

import asyncio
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
from aichat.ext.profiles import GEMINI_PROFILE, GEMMA_PROFILE  # noqa: E402
from aichat.ext.quota import is_daily_quota_error  # noqa: E402
from aichat.ext.tokens import request_tokens  # noqa: E402
from aichat.ext.tools import build_tools  # noqa: E402
from aichat.models import DEFAULT_PERSONALITY  # noqa: E402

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


def _thoughts(response) -> int:
    parts = response.candidates[0].content.parts or [] if response.candidates else []
    return sum(len(p.text or "") for p in parts if p.thought)


def _usage(response) -> int | None:
    return getattr(getattr(response, "usage_metadata", None), "prompt_token_count", None)


async def check(client: genai.Client, model: str):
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


async def main():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY to the key the bot uses.")
    models = sys.argv[1:] or [*GEMINI_PROFILE.models, *GEMMA_PROFILE.models]
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90_000))
    for model in models:
        await check(client, model)


if __name__ == "__main__":
    asyncio.run(main())
