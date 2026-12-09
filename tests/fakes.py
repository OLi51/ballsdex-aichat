"""Fake Gemini transport and fake Discord objects, recording what the package does with them."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from asgiref.sync import sync_to_async

from google.genai import errors as genai_errors
from google.genai import types

import aichat.ext.client as client_mod
from aichat.ext.cog import AIChat
from aichat import presets
from aichat.models import AIChatSettings, ChatMessage, DailyUsage, Fact, Provider, Route, Step, Turn

BOT_USER = SimpleNamespace(id=999999999999999999, display_name="TestDex")
ALLOWED = 111111111111111111
OTHER = 222222222222222222


# ---------------- Gemini ----------------


class FakeResponse:
    """
    A response with text or function calls. `usage` = (input, output) tokens adds usage_metadata,
    which real responses carry and the default fake leaves out; `thoughts` adds thinking parts.
    """

    def __init__(self, text=None, calls=None, usage=None, thoughts=()):
        self.text = text
        self.function_calls = calls or None
        parts = [types.Part(text=t, thought=True) for t in thoughts]
        parts += [types.Part.from_function_call(name=c.name, args=c.args) for c in (calls or [])]
        if not calls:
            parts.append(types.Part.from_text(text=text or ""))
        content = types.Content(role="model", parts=parts)
        self.candidates = [SimpleNamespace(content=content)]
        if usage is not None:
            self.usage_metadata = types.GenerateContentResponseUsageMetadata(
                prompt_token_count=usage[0], candidates_token_count=usage[1]
            )


def call(name, **args):
    return types.FunctionCall(name=name, args=args)


def err429(per_day: bool):
    quota = "PerDay" if per_day else "PerMinute"
    return genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": f"GenerateRequests{quota}PerProjectPerModel-FreeTier"}],
                    }
                ],
            }
        },
    )


def api_error(code: int, message: str = "error", reason: str | None = None):
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}] if reason else []
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": "X", "details": details}})


class FakeGemini:
    """
    Records every request. `script(model, contents, config, n)` decides each response; it may
    return a response or an exception (raised), or a coroutine producing either.
    """

    def __init__(self, script):
        self.script = script
        self.requests = []  # (model, contents snapshot, config)
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, model, contents, config):
        self.requests.append((model, list(contents), config))
        out = self.script(model, contents, config, len(self.requests))
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, BaseException):
            raise out
        return out

    @property
    def models(self):
        return [model for model, _, _ in self.requests]


def install_gemini(script) -> FakeGemini:
    fake = FakeGemini(script)
    fake.keys = []

    def client(**kwargs):
        fake.keys.append(kwargs.get("api_key"))
        return fake

    client_mod.genai = SimpleNamespace(Client=client)
    return fake


def replies(text="ok"):
    return install_gemini(lambda *a: FakeResponse(text=text))


def texts(contents):
    return [c.parts[0].text for c in contents]


# ---------------- Gemini Decision 1 ----------------


def choice(option, confidence=0.95, others=()):
    """A choice answer as the Decisions API sends it."""
    probabilities = {option: confidence, **{o: (1 - confidence) / max(len(others), 1) for o in others}}
    return {"type": "choice", "choice": option, "confidence": confidence, "probabilities": probabilities}


def noul(p):
    return {"type": "noul", "noul": p, "confidence": max(p, 1 - p)}


def decision(
    lookup="chat",
    confidence=0.95,
    collection_order=("count", 0.95),
    copies_order=("latest", 0.95),
    ordered=0.03,
    named=0.03,
    specials=0.03,
    favorites=0.03,
    everything=0.03,
    input_tokens=321,
):
    """A whole Decisions response body: one answer per question aichat asks."""
    return {
        "answers": {
            "lookup": choice(lookup, confidence, ("other",)),
            "collection_order": choice(*collection_order),
            "copies_order": choice(*copies_order),
            "ordered": noul(ordered),
            "named": noul(named),
            "specials": noul(specials),
            "favorites": noul(favorites),
            "everything": noul(everything),
        },
        "usage": {"total_input_tokens": input_tokens},
    }


class JsonServer:
    """
    A local HTTP server answering JSON POSTs: the Decisions endpoint, reached through the real
    google-genai client, or an OpenAI-compatible chat server, reached through the real LocalClient.

    `script(n, body)` returns the response body (status 200), a (status, body) pair, or ("hang",
    seconds). Every request is kept as (path, headers, JSON body), so a test sees exactly what the
    SDK sent.
    """

    def __init__(self, script):
        self.script = script
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                server.requests.append((self.path, dict(self.headers), body))
                out = server.script(len(server.requests), body)
                status = 200
                if isinstance(out, tuple) and out[0] == "hang":
                    time.sleep(out[1])
                    out = {}
                elif isinstance(out, tuple):
                    status, out = out
                data = json.dumps(out).encode()
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def bodies(self):
        return [body for _, _, body in self.requests]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


DecisionServer = JsonServer


def quota_error(per_day: bool):
    quota = "PerDay" if per_day else "PerMinute"
    return {
        "error": {
            "code": 429,
            "message": "Quota exceeded",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": f"DecisionRequests{quota}PerProjectPerModel-FreeTier"}],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "20s"},
            ],
        }
    }


# ---------------- OpenAI-compatible server (the local model) ----------------


def completion(text=None, calls=(), usage=None):
    """
    A chat completion as an OpenAI-compatible server sends it. `calls` are (id, name, arguments),
    arguments as the JSON string servers send; `usage` = (prompt, completion) tokens.
    """
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}
            for id, name, arguments in calls
        ]
    out = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
    }
    if usage is not None:
        out["usage"] = {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)}
    return out


# ---------------- Discord ----------------


_message_ids = iter(range(10**17, 2 * 10**17))


class SentMessage(SimpleNamespace):
    """A message as Discord returns it from a send: what a reply can point at, and what gets edited."""

    async def edit(self, **kwargs):
        self.edits.append(kwargs)
        if "content" in kwargs:
            self.content = kwargs["content"] or ""


def sent_message(content, author=BOT_USER, **kwargs):
    return SentMessage(
        id=next(_message_ids),
        author=author,
        content=content or "",
        mentions=[],
        role_mentions=[],
        channel_mentions=[],
        edits=[],
        kwargs=kwargs,
    )


class FakeChannel:
    def __init__(self, id=ALLOWED):
        self.id = id
        self.sent = []  # (content, kwargs)
        self.messages = []  # what each send returned

    async def send(self, content=None, **kwargs):
        self.sent.append((content, kwargs))
        message = sent_message(content, **kwargs)
        self.messages.append(message)
        return message

    def typing(self):
        return _NullAsync()

    @property
    def texts(self):
        return [content for content, _ in self.sent]


class _NullAsync:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeUser:
    bot = False

    def __init__(self, id, name):
        self.id = id
        self.display_name = name


class FakeMessage:
    def __init__(
        self,
        author,
        channel,
        content,
        *,
        guild=True,
        mention_bot=True,
        mentions=(),
        roles=(),
        channels=(),
        reply_to=None,
    ):
        self.reference = SimpleNamespace(resolved=reply_to) if reply_to is not None else None
        self.author = author
        self.channel = channel
        self.content = f"<@{BOT_USER.id}> {content}" if mention_bot else content
        self.mentions = ([BOT_USER] if mention_bot else []) + list(mentions)
        self.role_mentions = list(roles)
        self.channel_mentions = list(channels)
        self.guild = SimpleNamespace(id=1) if guild else None
        self.reactions = []

    async def add_reaction(self, emoji):
        self.reactions.append(emoji)

    async def remove_reaction(self, emoji, member):
        self.reactions.remove(emoji)

    def to_reference(self, fail_if_not_exists=True):
        return SimpleNamespace(message=self, fail_if_not_exists=fail_if_not_exists)


class FakeInteraction:
    """Records the response/followup sequence exactly as the cog issues it."""

    def __init__(self, user, channel_id=ALLOWED, *, guild_id=1, guild=None):
        self.user = user
        self.channel_id = channel_id
        self.guild_id = guild_id
        self.guild = guild
        self.log = []
        outer = self

        class _Response:
            async def defer(self, thinking=False, ephemeral=False):
                outer.log.append(("defer", {"thinking": thinking, "ephemeral": ephemeral}))

            async def send_message(self, content=None, ephemeral=False, **kwargs):
                outer.log.append(("response", {"content": content, "ephemeral": ephemeral}))

        class _Followup:
            async def send(self, content=None, ephemeral=False, **kwargs):
                outer.log.append(("followup", {"content": content, "ephemeral": ephemeral, **kwargs}))
                return sent_message(content, **kwargs) if kwargs.get("wait") else None

        self.response = _Response()
        self.followup = _Followup()


# ---------------- setup ----------------


class FakeBot:
    user = BOT_USER

    def get_user(self, user_id):
        return None


async def make_cog(**settings) -> AIChat:
    """
    A cog over an empty database and a settings row; defaults make every limit a non-issue.

    Takes 1.x-style settings too (profile, api_key, local_mode and the rest of presets.LEGACY_FIELDS),
    made into providers and steps exactly as migration 0019 makes a 1.x row (presets.from_1x).
    The custom profile by default, so a test names its own models ("primary", "fallback") and rate;
    tests of the built-in presets pass profile="gemini" or "gemma".
    """
    for model in (ChatMessage, DailyUsage, AIChatSettings, Step, Route, Provider, Fact, Turn):
        await model.objects.all().adelete()
    legacy = dict(profile="custom", api_key="k", model="primary", fallback_models="fallback", requests_per_minute=60000)
    values = dict(enabled=True, user_cooldown_seconds=0, daily_request_budget=0)
    for name, value in settings.items():
        (legacy if name in presets.LEGACY_FIELDS else values)[name] = value
    await AIChatSettings.objects.acreate(**values)
    await sync_to_async(presets.write_setup)(
        presets.from_1x(legacy), Provider=Provider, Route=Route, Step=Step, Fact=Fact
    )
    return AIChat(FakeBot())


def lane_profile_of(config=None, **legacy):
    """
    The profile of a 1.x-style setup's first lane, without the database: what a turn on it runs under.
    """
    from aichat.ext.routing import ProviderInfo, lane_profile

    setup = presets.from_1x(legacy)
    first = setup.steps[0].provider
    spec = next(p for p in setup.providers if p.name == first)
    provider = Provider(
        name=spec.name,
        kind=spec.kind,
        base_url=spec.base_url,
        api_key=spec.api_key,
        timeout_seconds=spec.timeout_seconds,
        max_concurrent=spec.max_concurrent,
        context_tokens=spec.context_tokens,
    )
    steps = [
        Step(
            provider=provider,
            model=s.model,
            requests_per_minute=s.requests_per_minute,
            tokens_per_minute=s.tokens_per_minute,
            requests_per_day=s.requests_per_day,
            settings=s.settings,
        )
        for s in setup.steps
        if s.provider == first
    ]
    return lane_profile(ProviderInfo.of(provider), steps, config or AIChatSettings())


async def stored(channel_id=ALLOWED):
    return [
        (row.role, row.content)
        async for row in ChatMessage.objects.filter(channel_id=channel_id).order_by("created_at", "pk")
    ]


async def say(cog, user, text, channel=None, **kwargs):
    channel = channel or FakeChannel()
    message = FakeMessage(user, channel, text, **kwargs)
    await cog.on_message(message)
    return message


# ---------------- a local HTTP server (media providers, outside lookups) ----------------


class MediaServer:
    """
    A local HTTP server answering GET and POST. `script(method, path, query, body, headers)` returns
    bytes, a dict (sent as JSON), or (status, either). Each request is kept as (method, path, query,
    body, headers), the body parsed as JSON when it is.
    """

    def __init__(self, script):
        self.script = script
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, method):
                parts = urlsplit(self.path)
                length = int(self.headers.get("content-length", 0))
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode()
                query = {k: v[0] for k, v in parse_qs(parts.query).items()}
                headers = {k.lower(): v for k, v in self.headers.items()}
                server.requests.append((method, parts.path, query, body, headers))
                out = server.script(method, parts.path, query, body, headers)
                status = 200
                if isinstance(out, tuple):
                    status, out = out
                if isinstance(out, (dict, list)):
                    data, content_type = json.dumps(out).encode(), "application/json"
                else:
                    data, content_type = out, "application/octet-stream"
                self.send_response(status)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._answer("GET")

            def do_POST(self):
                self._answer("POST")

            def do_PUT(self):
                self._answer("PUT")

            def do_PATCH(self):
                self._answer("PATCH")

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
