"""
Input-token estimates for a request, made before it is sent.

The token caps (the per-minute window and the per-request cap) have to judge a request before the
API has seen it, so they work from an estimate, which is then corrected per model by the counts the
API reports back (TokenEstimator.observe).

Why not just count characters: Gemma's tokenizer makes every digit its own token, so a timestamp such
as 2026-12-07T22:47:12.123456+00:00 costs 32 tokens, not 8, and tool results are full of numbers.
The estimate counts digits one by one and everything else at a rate per kind of text, calibrated
against Gemma 4's real tokenizer and chat template (scripts/measure_tokens.py) so that it errs a
little high. JSON is much denser in tokens than prose: quotes, colons and short keys.
"""

import json
import math
from typing import Any, Iterable

from google.genai import types

from .. import overrides

# Non-digit characters per token, set from scripts/measure_tokens.py so that the estimate lands
# slightly above the real count. Measured on Gemma 4: prose 4.0-4.6, tool declarations 3.9-4.1,
# tool calls and results as compact JSON 2.35-2.96. Advanced: chars_per_token_text (4.0),
# chars_per_token_tools (3.8), chars_per_token_data (2.3).
PROSE = "text"
TOOLS = "tools"
DATA = "data"
# The chat template's own markers around each message (measured: 5), and around the request (19).
MESSAGE_OVERHEAD = 6
REQUEST_OVERHEAD = 20

# How quickly the per-model correction follows the API's reported counts (Advanced:
# estimate_learning, 0.3), and how far it may move the raw estimate. The bounds stop one odd response
# from making the estimate useless.
CORRECTION_BOUNDS = (0.6, 1.6)


def text_tokens(text: str | None, kind: str = PROSE) -> int:
    """Estimated tokens in a piece of text: each digit is one, the rest at `kind`'s characters a token."""
    if not text:
        return 0
    digits = sum(ch.isdigit() for ch in text)
    return digits + math.ceil((len(text) - digits) / overrides.value(f"chars_per_token_{kind}"))


def data_tokens(value: Any) -> int:
    """Estimated tokens in a value sent as JSON: tool call arguments and tool results."""
    return text_tokens(_dumps(value), DATA)


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


# A lookup run before the chat model (decide.py) travels as text that is mostly JSON, so it is
# counted at the data rate: at the prose rate a big result would pass the request cap unnoticed.
LOOKUP_NOTE_PREFIX = "[Looked up for this message"


def part_tokens(part: types.Part) -> int:
    if part.text is not None:
        if part.text.startswith(LOOKUP_NOTE_PREFIX):
            return text_tokens(part.text, DATA)
        return text_tokens(part.text)
    if part.function_call is not None:
        return text_tokens(part.function_call.name) + data_tokens(part.function_call.args or {})
    if part.function_response is not None:
        return text_tokens(part.function_response.name) + data_tokens(part.function_response.response or {})
    return 0


def content_tokens(content: types.Content) -> int:
    return MESSAGE_OVERHEAD + sum(part_tokens(p) for p in content.parts or [])


def contents_tokens(contents: Iterable[types.Content]) -> int:
    return sum(content_tokens(c) for c in contents)


def tools_tokens(decls: Iterable[types.FunctionDeclaration]) -> int:
    return sum(
        text_tokens(
            _dumps({"name": d.name, "description": d.description, "parameters": d.parameters_json_schema}),
            TOOLS,
        )
        for d in decls
    )


def request_tokens(system_prompt: str, decls: Iterable[types.FunctionDeclaration], contents: Iterable[types.Content]) -> int:
    """Raw estimate of one request's input tokens: system prompt, tool declarations and messages."""
    return REQUEST_OVERHEAD + text_tokens(system_prompt) + tools_tokens(decls) + contents_tokens(contents)


class TokenEstimator:
    """
    Raw estimates scaled per model by what the API actually reported for earlier requests.

    The raw estimate is calibrated on Gemma's tokenizer; Gemini's counts differ somewhat, and both
    differ from the estimate by request shape. Each response's reported prompt_token_count moves
    that model's correction factor a little, so the caps track the real tokenizer over time.
    """

    def __init__(self):
        self._factor: dict[str, float] = {}

    def factor(self, model: str) -> float:
        return self._factor.get(model, 1.0)

    def scale(self, model: str, raw: int) -> int:
        return math.ceil(raw * self.factor(model))

    def observe(self, model: str, raw: int, reported: int | None):
        """Fold one reported count into the model's correction factor."""
        if not reported or raw <= 0:
            return
        low, high = CORRECTION_BOUNDS
        ratio = min(max(reported / raw, low), high)
        current = self.factor(model)
        self._factor[model] = current + overrides.value("estimate_learning") * (ratio - current)
