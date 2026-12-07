"""Fake Gemini transport and fake Discord objects, recording what the package does with them."""

import asyncio
from types import SimpleNamespace

from google.genai import errors as genai_errors
from google.genai import types

import aichat.ext.client as client_mod
from aichat.ext.cog import AIChat
from aichat.models import AIChatSettings, ChatMessage, DailyUsage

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
    client_mod.genai = SimpleNamespace(Client=lambda **kwargs: fake)
    return fake


def replies(text="ok"):
    return install_gemini(lambda *a: FakeResponse(text=text))


def texts(contents):
    return [c.parts[0].text for c in contents]


# ---------------- Discord ----------------


class FakeChannel:
    def __init__(self, id=ALLOWED):
        self.id = id
        self.sent = []  # (content, kwargs)

    async def send(self, content=None, **kwargs):
        self.sent.append((content, kwargs))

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
    def __init__(self, author, channel, content, *, guild=True, mention_bot=True, mentions=(), roles=(), channels=()):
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

    The custom profile by default, so a test names its own models ("primary", "fallback") and
    rate; tests of the built-in profiles pass profile="gemini" or "gemma".
    """
    await ChatMessage.objects.all().adelete()
    await DailyUsage.objects.all().adelete()
    await AIChatSettings.objects.all().adelete()
    values = dict(
        enabled=True,
        profile="custom",
        api_key="k",
        model="primary",
        fallback_models="fallback",
        requests_per_minute=60000,
        user_cooldown_seconds=0,
        daily_request_budget=0,
    )
    values.update(settings)
    await AIChatSettings.objects.acreate(**values)
    return AIChat(FakeBot())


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
