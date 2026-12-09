"""
A model of the owner's own, through any OpenAI-compatible server (1.8.0, off unless turned on).

Ollama, LM Studio, llama.cpp's server and vLLM all answer POST {base}/chat/completions in OpenAI's
format, tool calls included, and so do hosted gateways such as OpenRouter and ZenMux. LocalClient
speaks that format but looks like google-genai's client to run_chat (client.aio.models.
generate_content, taking and returning genai types), so the local model gets the same tool loop,
request cap, result cutting and accounting as Gemini, with none of it written twice.

Where it fits (2.0.0): an OpenAI-compatible provider, used by any step of the chat route. Cloud
first puts it after Google, Local only on its own, and a Custom route anywhere (see routing.py).

Local turns don't go through the cloud queue: a slow reply on a home graphics card would hold up
every Google turn behind it. They wait in a LocalLine of their own instead.

Requests are recorded in Daily usage as "<provider>:<model>" and don't count against
daily_request_budget. A hosted gateway has limits of its own, so its steps take a pace and a daily
limit; both are off for a server of your own.
"""

import asyncio
import json
import logging
import re
import time
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, TypeVar
from urllib.parse import urlsplit

import aiohttp  # always there: discord.py depends on it
from google.genai import errors as genai_errors
from google.genai import types

from .. import overrides
from ..addresses import is_own_server  # noqa: F401 (re-exported: the cog imports it from here)
from .quota import BudgetExhaustedError, model_name
from .tokens import request_tokens

log = logging.getLogger("ballsdex.packages.aichat")

LOCAL = "local"

# A quarter of the context is kept for the reply (and any thinking before it): the thresholds below
# are worked out with this share; a turn keeps Advanced's reply_share_percent (reply_room).
REPLY_SHARE = 4
# From this context size up, a turn gets Gemini's rounds and rows instead of Gemma's.
ROOMY_CONTEXT = 16_384

# A server that counts far fewer input tokens than were sent has cut the request: Ollama keeps the
# system prompt and the latest message and drops what doesn't fit its context, without an error.
# Each tokenizer counts differently from aichat's estimate, so what an honest count looks like is
# learned per model from requests too small for any server to cut (Ollama's smallest default context
# was 2048), and a bigger request counted at under CUT_SHARE of that was cut. Until there is one,
# only a count under half the estimate is taken as cut: no tokenizer is that far off.
SAFE_TOKENS = 1_500
CUT_SHARE = 0.75
UNLEARNED_CUT_RATIO = 0.5
TRUNCATION_WARN_EVERY = 600.0
_honest_ratio: dict[str, float] = {}
_last_truncation_warning = float("-inf")

# Reasoning models (Qwen 3, DeepSeek R1 and others) on some servers put their thinking in the reply.
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)

# A thinking level, as run_chat asks for it (client.thinking_config), in OpenAI's reasoning_effort
# (Advanced: reasoning_effort). Ollama takes "none" and then doesn't reason at all: a one-line answer
# from gemma4:e4b took 4.3 s that way and 16.3 s at "low", and without either a reply spent ~900
# output tokens no one saw.


def reply_room(context: int) -> int:
    """The tokens of a local context kept for the reply (Advanced: reply_share_percent)."""
    return context * overrides.value("reply_share_percent") // 100


def reasoning_effort(level) -> str | None:
    name = str(getattr(level, "value", level) or "").lower()
    return overrides.value("reasoning_effort").get(name)


# Servers that refused keep_alive (a 400 naming it): sent without it from then on.
_KEEP_ALIVE_REFUSED: set[str] = set()

# Loading a model is the slow part of a cold start (38 s for gemma4:e4b on the first test machine),
# so the warm-up waits at least this long.
WARM_UP_SECONDS = 180.0

T = TypeVar("T")


class LocalBusyError(Exception):
    """The local model's line is full: every slot busy, and as many turns waiting as it allows."""

    def __init__(self):
        super().__init__("Lots of people are talking to me right now — try again in a minute or two!")


class LocalLimitError(BudgetExhaustedError):
    """The local model has reached the daily limit set for it (local_daily_limit)."""


def chat_url(base_url: str) -> str:
    """
    The chat completions endpoint for an OpenAI-compatible base URL.

    The base is meant to end in /v1, as each server's documentation gives it. An address with no
    path at all (http://localhost:11434) gets /v1 added, because that is the mistake people make;
    any other path is taken as given, for gateways whose base is elsewhere (https://openrouter.ai/api/v1).
    """
    base = base_url.strip().rstrip("/")
    if not urlsplit(base).path:
        base += "/v1"
    return base + "/chat/completions"


def strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _system_text(instruction: Any) -> str:
    if instruction is None:
        return ""
    if isinstance(instruction, str):
        return instruction
    parts = getattr(instruction, "parts", None) or []
    return "\n\n".join(p.text for p in parts if getattr(p, "text", None))


def to_tools(decls: list[types.FunctionDeclaration]) -> list[dict]:
    """genai function declarations as OpenAI tools. Their parameters are already JSON Schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": d.name,
                "description": d.description or "",
                "parameters": d.parameters_json_schema or {"type": "object", "properties": {}},
            },
        }
        for d in decls
    ]


def to_messages(system: str, contents: list[types.Content]) -> list[dict]:
    """
    A genai conversation as OpenAI chat messages.

    run_chat sends tool results back without the call's ID (Gemini matches them by position), while
    OpenAI's format needs every result to name the call it answers. They come right after the turn
    that made the calls, in the same order, so the IDs are handed out by position.
    """
    messages: list[dict] = [{"role": "system", "content": system}] if system else []
    call_ids: list[str] = []
    for content in contents:
        parts = content.parts or []
        texts = [p.text for p in parts if p.text and not p.thought]
        if content.role == "model":
            calls = [p.function_call for p in parts if p.function_call is not None]
            call_ids = [call.id or f"call_{len(messages)}_{i}" for i, call in enumerate(calls)]
            message: dict[str, Any] = {"role": "assistant", "content": "\n\n".join(texts)}
            if calls:
                message["tool_calls"] = [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.args or {}, default=str)},
                    }
                    for call_id, call in zip(call_ids, calls)
                ]
            messages.append(message)
            continue
        for part in parts:
            result = part.function_response
            if result is None:
                continue
            by_position = call_ids.pop(0) if call_ids else None
            call_id = result.id or by_position or f"call_{len(messages)}"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(result.response or {}, ensure_ascii=False, default=str),
                }
            )
        if texts:
            messages.append({"role": "user", "content": "\n\n".join(texts)})
    return messages


def _arguments(raw: Any) -> dict:
    """A tool call's arguments: a JSON string in OpenAI's format, though some servers send an object."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        log.warning(f"The local model sent tool arguments that aren't JSON: {str(raw)[:200]!r}")
        return {}
    return value if isinstance(value, dict) else {}


def _reply_text(content: Any) -> str:
    if isinstance(content, list):  # some servers send content as parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return strip_thinking(content or "")


def from_reply(data: dict) -> types.GenerateContentResponse:
    """An OpenAI chat completion as the genai response run_chat expects."""
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    parts: list[types.Part] = []
    for i, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        parts.append(
            types.Part(
                function_call=types.FunctionCall(
                    id=call.get("id") or f"call_{i}",
                    name=function.get("name") or "",
                    args=_arguments(function.get("arguments")),
                )
            )
        )
    text = _reply_text(message.get("content"))
    if text or not parts:
        parts.append(types.Part.from_text(text=text))
    usage = data.get("usage") or {}
    # "length": the reply stopped at max_tokens (run_chat says so in the log).
    finish = types.FinishReason.MAX_TOKENS if choices[0].get("finish_reason") == "length" else None
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=usage.get("prompt_tokens"), candidates_token_count=usage.get("completion_tokens")
        ),
    )


def _error(status: int, data: Any, text: str) -> genai_errors.APIError:
    """
    An HTTP failure as the genai error run_chat already handles: a refused key stops at once, a 429
    sets the model back a while, a 5xx sets it aside.
    """
    error = data.get("error") if isinstance(data, dict) else None
    message = (error.get("message") if isinstance(error, dict) else error) or text[:300] or f"HTTP {status}"
    cls = genai_errors.ClientError if status < 500 else genai_errors.ServerError
    return cls(status, {"error": {"code": status, "message": str(message), "status": "LOCAL_MODEL"}})


class LocalClient:
    """
    google-genai's client, as far as run_chat uses it, over an OpenAI-compatible server.

    `model` arrives as "<provider>:<name>", as Daily usage counts it; the server gets the name.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        timeout: float,
        context_tokens: int,
        keep_alive: str | int | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.url = chat_url(base_url)
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.context_tokens = context_tokens
        # 2.0.0: how long the server keeps the model loaded after this request ("30m", or -1 for
        # always), for a server on this machine or network. None leaves it to the server.
        self.keep_alive = keep_alive
        self.headers = dict(headers or {})
        self.aio = SimpleNamespace(models=self)

    async def generate_content(
        self, *, model: str, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        system = _system_text(config.system_instruction)
        decls = [d for tool in config.tools or [] for d in tool.function_declarations or []]
        estimate = request_tokens(system, decls, contents)
        body: dict[str, Any] = {
            "model": model_name(model),
            "messages": to_messages(system, contents),
            "stream": False,
        }
        if decls:
            body["tools"] = to_tools(decls)
        thinking = config.thinking_config
        effort = reasoning_effort(thinking.thinking_level) if thinking is not None else None
        if effort:
            # A server that refuses it answers 400 about "reasoning"; run_chat then asks again
            # without a thinking level, and never sends this model one again.
            body["reasoning_effort"] = effort
        body.update(self._generation(config, estimate))
        response = from_reply(await self._post(body))
        self._check_truncation(model, response, estimate)
        return response

    def _generation(self, config: types.GenerateContentConfig, estimate: int) -> dict[str, Any]:
        """
        The step's generation settings (client.generation) as OpenAI request fields. The output cap is
        kept inside what the context leaves after the request: vLLM refuses a request whose prompt and
        cap together pass its context, where Ollama and llama.cpp just stop there.
        """
        fields: dict[str, Any] = {}
        if config.temperature is not None:
            fields["temperature"] = config.temperature
        if config.top_p is not None:
            fields["top_p"] = config.top_p
        if config.max_output_tokens:
            room = max(self.context_tokens - estimate, reply_room(self.context_tokens))
            fields["max_tokens"] = min(config.max_output_tokens, room)
        if config.stop_sequences:
            fields["stop"] = list(config.stop_sequences)
        extra = config.http_options.extra_body if config.http_options is not None else None
        if extra:
            fields.update(extra)
        return fields

    async def warm_up(self, model: str) -> float:
        """
        Ask for one token, so the server loads the model now rather than on the first message, and
        say how long that took. Ollama unloads a model after five minutes unused (OLLAMA_KEEP_ALIVE)
        and loading it again is most of a cold reply's wait.
        """
        body: dict[str, Any] = {
            "model": model_name(model),
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
            "stream": False,
        }
        started = time.monotonic()
        await self._post(body)
        return time.monotonic() - started

    async def _post(self, body: dict) -> dict:
        """
        One request. keep_alive goes with it where set; a server that refuses the field (a 400 that
        names it) is asked again without it, and never sent it again.
        """
        if self.keep_alive is not None and self.url not in _KEEP_ALIVE_REFUSED:
            try:
                return await self._send({**body, "keep_alive": self.keep_alive})
            except genai_errors.APIError as e:
                if e.code != 400 or "keep_alive" not in str(e):
                    raise
                _KEEP_ALIVE_REFUSED.add(self.url)
                log.warning(f"{self.url} refused keep_alive; the server's own setting applies from now on: {e}")
        return await self._send(body)

    async def _send(self, body: dict) -> dict:
        headers = {"content-type": "application/json", **self.headers}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        # trust_env stays off (aiohttp's default): a proxy set for the bot's own traffic has no
        # business between it and a server on the same machine or network.
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.post(self.url, json=body, headers=headers) as resp,
        ):
            text = await resp.text()
            status = resp.status
        try:
            data = json.loads(text) if text else {}
        except ValueError:
            data = None
        if status >= 400:
            raise _error(status, data, text)
        if not isinstance(data, dict):
            raise _error(502, None, f"the server's answer isn't JSON: {text[:200]}")
        # Gateways report a failed upstream inside a 200.
        if "error" in data and not data.get("choices"):
            code = (data["error"] or {}).get("code") if isinstance(data["error"], dict) else None
            raise _error(code if isinstance(code, int) and code >= 400 else 502, data, text)
        return data

    def _check_truncation(self, model: str, response: types.GenerateContentResponse, estimate: int):
        """
        Warn when the server has evidently cut the request, and keep that count out of the estimator.

        A cut request still gets an answer, just one that has forgotten the start of the
        conversation, and its small reported count would teach the estimator that requests are
        smaller than they are, so the next ones would be cut more.
        """
        global _last_truncation_warning
        usage = response.usage_metadata
        reported = usage.prompt_token_count if usage else None
        if not reported or estimate <= 0:
            return
        ratio = reported / estimate
        honest = _honest_ratio.get(model)
        if estimate <= SAFE_TOKENS:
            _honest_ratio[model] = ratio if honest is None else honest + 0.3 * (ratio - honest)
            return
        if ratio >= (honest * CUT_SHARE if honest else UNLEARNED_CUT_RATIO):
            return
        usage.prompt_token_count = None
        now = time.monotonic()
        if now - _last_truncation_warning >= TRUNCATION_WARN_EVERY:
            _last_truncation_warning = now
            log.warning(
                f"The local model's server counted {reported} input tokens where about {estimate} were sent, "
                f"so it is probably cutting requests to a context smaller than the provider's context setting "
                f"({self.context_tokens}). For Ollama, set OLLAMA_CONTEXT_LENGTH to at least that on the "
                f"Ollama server, or lower the provider's context."
            )


class LocalLine:
    """
    The local model's own line: at most `limit` turns at once, and at most waiting_per_slot times
    that waiting for a slot. Anyone past that is turned away (LocalBusyError).

    Separate from the cloud queue on purpose. That queue runs one turn at a time for the sake of
    Google's per-minute quota, and a local turn there would hold every Google turn behind it.
    """


    def __init__(self, limit: int = 1):
        self.limit = max(limit, 1)
        self._running = 0
        self._waiting = 0
        self._cond = asyncio.Condition()

    def configure(self, limit: int):
        self.limit = max(limit, 1)

    @property
    def has_room(self) -> bool:
        """A turn sent now would start at once."""
        return self._running < self.limit and not self._waiting

    @property
    def can_wait(self) -> bool:
        """A turn sent now would start, or find a place in the line."""
        return self.has_room or self._waiting < self.limit * overrides.value("waiting_per_slot")

    async def run(self, factory: Callable[[], Awaitable[T]], timeout: float) -> T:
        if not self.can_wait:
            raise LocalBusyError()
        async with self._cond:
            self._waiting += 1
            try:
                await self._cond.wait_for(lambda: self._running < self.limit)
            finally:
                self._waiting -= 1
            self._running += 1
        try:
            return await asyncio.wait_for(factory(), timeout)
        finally:
            async with self._cond:
                self._running -= 1
                self._cond.notify_all()
