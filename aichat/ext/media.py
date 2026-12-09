"""
Generated media (2.0.0): pictures, songs and speech, from the Image, Song and Speech routes.

People ask for them in chat, through any of the four ways in. When a media route is on and has a step
that can answer, the chat model gets its tool (make_image, make_song, say_aloud) and calls it when
someone asks. The call checks the route's guards (MediaDesk.ask) and queues one job for the turn; the
job runs once the reply is out, in its provider's own line (MediaLine), and the file follows in a
message of its own: "Working on it…", edited into the file when it is ready.

Backends (make):
- OpenAI-compatible: POST {base}/images/generations (base64, or a URL to fetch) and
  POST {base}/audio/speech (the file itself), as LocalAI, Kokoro-FastAPI and the hosted APIs answer.
- ComfyUI: the step's workflow, in ComfyUI's API format, with {prompt} and the rest filled in; queued
  with POST /prompt, watched through GET /history/{id}, fetched with GET /view.
- Custom HTTP: the provider's method, URL and body template; the file at its result path.
- Google: generate_content asking for an image or audio back (an Imagen model: generate_images). Raw
  PCM audio, as Google's speech models send it, is wrapped as a WAV file.

Freeing the GPU (a route's free_gpu, on by default): before a job, the chat models on a server of the
same machine are unloaded (Ollama's keep_alive 0), and after a ComfyUI job ComfyUI lets go of its own
models (POST /free), so a home graphics card never has to hold both.
"""

import asyncio
import base64
import io
import json
import logging
import math
import random
import re
import time
import uuid
import wave
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
from urllib.parse import quote, urlencode, urlsplit

import aiohttp  # always there: discord.py depends on it
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from .. import overrides
from ..presets import COMFYUI, CUSTOM_HTTP, GOOGLE, IMAGE, KIND_CAPABILITIES, OPENAI, ROUND_ROBIN, SONG, SPEECH
from ..presets import paced
from .quota import UserCooldown, model_name, quota_day_start
from .routing import ProviderInfo, rotate

log = logging.getLogger("ballsdex.packages.aichat")

MEDIA = (IMAGE, SONG, SPEECH)

# Said in place of the file when every step fails and the route has no message of its own.
FAIL_MESSAGE = "Couldn't make that right now."
# The defaults; Advanced's Messages and touches can change both.
BUSY_MESSAGE = overrides.MESSAGES["media_busy"][1]
WORKING_MESSAGE = overrides.MESSAGES["media_working"][1]

# A prompt with one of these (as the start of a word) is refused, on top of the route's own list.
BUILT_IN_BLOCKED = (
    "nsfw",
    "nude",
    "naked",
    "porn",
    "hentai",
    "explicit",
    "sexual",
    "rape",
    "gore",
    "loli",
    "shota",
)

# Discord's upload limit without boosts, in DMs too.
MAX_FILE_BYTES = 10 * 1024 * 1024

# Step settings left out: what a step makes.
IMAGE_SIZE = "1024x1024"
IMAGE_STEPS = 20
SONG_SECONDS = 60
SPEECH_SECONDS = 30
SPEED = 1.0
VOICES = {GOOGLE: "Kore", OPENAI: "alloy"}
FORMATS = {IMAGE: "png", SONG: "flac", SPEECH: "mp3"}
# About how many characters are read aloud in a second: speech is kept to its longest length by this.
CHARS_PER_SECOND = 15
# The shortest song asked for.
SHORTEST_SONG = 5

# How long a job takes, guessed until one has run: where a line's wait estimate starts.
FIRST_GUESS_SECONDS = {IMAGE: 30.0, SONG: 120.0, SPEECH: 10.0}
COMFY_POLL_SECONDS = 1.0
# Unloading a chat model, or telling ComfyUI to free its memory, gets this long.
FREE_TIMEOUT = 10.0

# Addresses that all mean this machine, from the bot's container or beside it.
_THIS_MACHINE = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


class MediaError(Exception):
    """A provider couldn't make the file; the message says why, briefly."""


class MediaBusyError(Exception):
    """A job waited in its provider's line for as long as the route allows."""


@dataclass(frozen=True)
class MediaStep:
    provider: ProviderInfo
    model: str
    usage_key: str
    requests_per_day: int = 0
    settings: dict = field(default_factory=dict, compare=False)

    @classmethod
    def of(cls, step) -> "MediaStep":
        return cls(
            provider=ProviderInfo.of(step.provider),
            model=step.model,
            usage_key=step.usage_key,
            requests_per_day=step.requests_per_day,
            settings=dict(step.settings or {}),
        )


@dataclass
class MediaRoute:
    """A media route as one turn sees it: its working steps and its guards."""

    capability: str
    steps: list[MediaStep]
    pattern: str = "priority"
    per_person_daily: int = 0
    bot_daily: int = 0
    cooldown_seconds: int = 0
    max_wait_seconds: int = 0
    who: str = "everyone"
    blocked_words: tuple[str, ...] = ()
    free_gpu: bool = True
    working_message: bool = True
    fail_message: str = ""

    @classmethod
    def of(cls, route, steps: list[MediaStep]) -> "MediaRoute":
        words = tuple(w.strip().lower() for w in (route.blocked_words or "").splitlines() if w.strip())
        return cls(
            capability=route.capability,
            steps=steps,
            pattern=route.pattern,
            per_person_daily=route.per_person_daily,
            bot_daily=route.bot_daily,
            cooldown_seconds=route.cooldown_seconds,
            max_wait_seconds=route.max_wait_seconds,
            who=route.who,
            blocked_words=words,
            free_gpu=route.free_gpu,
            working_message=route.working_message,
            fail_message=(route.fail_message or "").strip(),
        )

    def blocked(self, *texts: str) -> str | None:
        """The first blocked word in `texts` (built-in or the route's own), or None."""
        text = " ".join(" ".join((t or "").lower().split()) for t in texts)
        for word in BUILT_IN_BLOCKED + self.blocked_words:
            if re.search(r"(^|\W)" + re.escape(word), text):
                return word
        return None


async def load_media_routes() -> dict[str, MediaRoute]:
    """The media routes that are on and have a step whose provider can make what they make."""
    from ..models import Route

    routes: dict[str, MediaRoute] = {}
    async for route in Route.objects.filter(enabled=True, capability__in=MEDIA):
        kinds = [kind for kind, can in KIND_CAPABILITIES.items() if route.capability in can]
        steps = [
            MediaStep.of(step)
            async for step in route.steps.filter(enabled=True, provider__kind__in=kinds)
            .select_related("provider")
            .order_by("position", "pk")
        ]
        if steps:
            routes[route.capability] = MediaRoute.of(route, steps)
    return routes


@dataclass
class MediaJob:
    route: MediaRoute
    args: dict
    author_id: int

    @property
    def capability(self) -> str:
        return self.route.capability


@dataclass
class MediaFile:
    data: bytes
    filename: str


@dataclass
class MediaOutcome:
    file: MediaFile | None = None
    answered_by: str = ""
    # [usage key, reason] for each step that failed.
    failures: list[tuple[str, str]] = field(default_factory=list)
    requests: int = 0

    @property
    def busy(self) -> bool:
        return bool(self.failures) and all(reason == "busy" for _, reason in self.failures)


# ---------------- filling templates ----------------

_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")


def fill(template: Any, values: dict) -> Any:
    """
    A JSON template with its placeholders filled. A string that is only a placeholder becomes the
    value itself, so {seed} stays a number; one inside longer text becomes text. Unknown {names}
    stay as they are, since a workflow may hold braces of its own.
    """
    if isinstance(template, dict):
        return {key: fill(value, values) for key, value in template.items()}
    if isinstance(template, list):
        return [fill(value, values) for value in template]
    if isinstance(template, str):
        whole = _PLACEHOLDER_RE.fullmatch(template)
        if whole and whole.group(1) in values:
            return values[whole.group(1)]
        return fill_text(template, values)
    return template


def fill_text(text: str, values: dict, escape: Callable[[str], str] = str) -> str:
    def one(match: re.Match) -> str:
        name = match.group(1)
        return escape(str(values[name])) if name in values else match.group(0)

    return _PLACEHOLDER_RE.sub(one, text)


def at_path(data: Any, path: str) -> Any:
    """The value at a dotted path, such as data.0.b64_json: a number picks from a list."""
    for part in (p for p in path.split(".") if p):
        if isinstance(data, list):
            try:
                data = data[int(part)]
                continue
            except (ValueError, IndexError):
                pass
        elif isinstance(data, dict) and part in data:
            data = data[part]
            continue
        raise MediaError(f"nothing at {path!r} in the answer")
    return data


def _setting(settings: dict, name: str, default, cast=None):
    """A step setting, cast like its default; a value that won't cast warns and gives the default."""
    value = settings.get(name)
    if value is None or value == "":
        return default
    try:
        return (cast or type(default))(value)
    except (TypeError, ValueError):
        log.warning(f"A media step's {name} setting isn't usable ({value!r}); using {default!r}")
        return default


def _size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[x×*]\s*(\d+)\s*", str(text))
    if not match:
        log.warning(f"A media step's size setting isn't WIDTHxHEIGHT ({text!r}); using {IMAGE_SIZE}")
        return _size(IMAGE_SIZE)
    return int(match.group(1)), int(match.group(2))


def placeholder_values(step: MediaStep, capability: str, args: dict) -> dict:
    """What a template's placeholders are filled with, for this step and what was asked."""
    s = step.settings
    width, height = _size(s.get("size") or IMAGE_SIZE)
    prompt = " ".join(str(args.get("prompt") or args.get("text") or "").split())
    text = str(args.get("text") or args.get("prompt") or "").strip()
    lyrics = str(args.get("lyrics") or "").strip()
    seconds = 0
    if capability == SONG:
        longest = max(_setting(s, "max_seconds", SONG_SECONDS, int), SHORTEST_SONG)
        try:
            seconds = int(float(args.get("seconds") or longest))
        except (TypeError, ValueError):
            seconds = longest
        seconds = max(SHORTEST_SONG, min(seconds, longest))
        if s.get("lyrics") is False or str(s.get("lyrics")).lower() in ("false", "0", "no", "off"):
            lyrics = ""
        lyrics = lyrics or str(s.get("instrumental") or "")
    elif capability == SPEECH:
        longest = max(_setting(s, "max_seconds", SPEECH_SECONDS, int), 1)
        seconds = longest
        if len(text) > longest * CHARS_PER_SECOND:
            text = text[: longest * CHARS_PER_SECOND].rsplit(" ", 1)[0]
    return {
        "prompt": prompt,
        "text": text,
        "lyrics": lyrics,
        "negative": str(s.get("negative") or ""),
        "seed": random.randrange(2**31),
        "width": width,
        "height": height,
        "size": f"{width}x{height}",
        "steps": _setting(s, "steps", IMAGE_STEPS, int),
        "seconds": seconds,
        "voice": str(s.get("voice") or VOICES.get(step.provider.kind, VOICES[OPENAI])),
        "speed": _setting(s, "speed", SPEED, float),
        "format": str(s.get("format") or FORMATS[capability]),
        "model": step.model,
    }


def _extra(step: MediaStep) -> dict:
    extra = step.settings.get("extra")
    return extra if isinstance(extra, dict) else {}


# ---------------- files ----------------

_MIME_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/ogg": "ogg",
    "audio/opus": "opus",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/aac": "aac",
    "audio/mp4": "m4a",
}


def extension(data: bytes, content_type: str = "", fallback: str = "bin") -> str:
    """The file's extension: from its first bytes, else its content type, else the fallback."""
    head = data[:12]
    if head.startswith(b"\x89PNG"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head.startswith(b"GIF8"):
        return "gif"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return "wav"
    if head.startswith(b"fLaC"):
        return "flac"
    if head.startswith(b"OggS"):
        return "ogg"
    if head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    mime = content_type.split(";", 1)[0].strip().lower()
    return _MIME_EXTENSIONS.get(mime, fallback)


def wav_from_pcm(pcm: bytes, rate: int = 24_000, channels: int = 1, width: int = 2) -> bytes:
    """Raw 16-bit PCM, as Google's speech models send it, as a WAV file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return out.getvalue()


def _pcm_rate(mime: str) -> int:
    match = re.search(r"rate=(\d+)", mime)
    return int(match.group(1)) if match else 24_000


def _from_base64(value: str) -> bytes:
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    try:
        return base64.b64decode(value)
    except ValueError as e:
        raise MediaError(f"the answer's file isn't base64 ({e})") from None


def same_machine(a: str, b: str) -> bool:
    """Both addresses are one host, or both this machine (localhost, Docker's name for the host)."""
    host_a = (urlsplit(a).hostname or "").lower()
    host_b = (urlsplit(b).hostname or "").lower()
    if not host_a or not host_b:
        return False
    return host_a == host_b or (host_a in _THIS_MACHINE and host_b in _THIS_MACHINE)


# ---------------- HTTP ----------------


class _Http:
    """One job's HTTP session. The provider's key and headers go only to the provider's own host."""

    def __init__(self, provider: ProviderInfo):
        self.provider = provider
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "_Http":
        # trust_env stays off (aiohttp's default): a proxy set for the bot's own traffic has no
        # business seeing requests to a server of the owner's own.
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.provider.timeout))
        return self

    async def __aexit__(self, *exc):
        if self._session is not None:
            await self._session.close()

    def _headers(self, url: str) -> dict:
        if (urlsplit(url).hostname or "") != (urlsplit(self.provider.base_url).hostname or ""):
            return {}
        headers = dict(self.provider.headers)
        if self.provider.api_key and not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {self.provider.api_key}"
        return headers

    async def call(self, method: str, url: str, *, body: Any = None, raw: bytes | None = None) -> tuple[bytes, str]:
        assert self._session is not None
        kwargs: dict[str, Any] = {"headers": self._headers(url)}
        if body is not None:
            kwargs["json"] = body
        elif raw is not None:
            kwargs["data"] = raw
        try:
            async with self._session.request(method, url, **kwargs) as response:
                data = await response.read()
                if response.status >= 400:
                    said = " ".join(data[:300].decode("utf-8", "replace").split())
                    raise MediaError(f"HTTP {response.status}: {said}")
                return data, response.headers.get("content-type", "")
        except aiohttp.ClientError as e:
            raise MediaError(f"couldn't reach {urlsplit(url).netloc} ({type(e).__name__})") from None

    async def json(self, method: str, url: str, body: Any = None) -> Any:
        data, _ = await self.call(method, url, body=body)
        try:
            return json.loads(data)
        except ValueError:
            raise MediaError("the answer isn't JSON") from None


# ---------------- backends ----------------


async def make(step: MediaStep, capability: str, args: dict) -> MediaFile:
    """One file from one step. Raises MediaError (or the SDK's own error) when it can't."""
    kind = step.provider.kind
    if capability not in KIND_CAPABILITIES.get(kind, ()):
        raise MediaError(f"a {kind} provider can't make {capability}")
    if kind == OPENAI:
        return await _openai(step, capability, args)
    if kind == COMFYUI:
        return await _comfyui(step, capability, args)
    if kind == CUSTOM_HTTP:
        return await _custom_http(step, capability, args)
    return await _google(step, capability, args)


async def _openai(step: MediaStep, capability: str, args: dict) -> MediaFile:
    base = step.provider.base_url.rstrip("/")
    v = placeholder_values(step, capability, args)
    async with _Http(step.provider) as http:
        if capability == IMAGE:
            body = {
                "model": step.model,
                "prompt": v["prompt"],
                "n": 1,
                "size": v["size"],
                "response_format": "b64_json",
                **_extra(step),
            }
            answer = await http.json("POST", f"{base}/images/generations", body)
            item = at_path(answer, "data.0")
            if isinstance(item, dict) and item.get("b64_json"):
                data, content_type = _from_base64(item["b64_json"]), ""
            elif isinstance(item, dict) and item.get("url"):
                data, content_type = await http.call("GET", item["url"])
            else:
                raise MediaError("the answer had no image")
            return MediaFile(data, f"image.{extension(data, content_type, FORMATS[IMAGE])}")
        body = {
            "model": step.model,
            "input": v["text"],
            "voice": v["voice"],
            "speed": v["speed"],
            "response_format": v["format"],
            **_extra(step),
        }
        data, content_type = await http.call("POST", f"{base}/audio/speech", body=body)
        return MediaFile(data, f"speech.{extension(data, content_type, v['format'])}")


def _workflow(step: MediaStep) -> dict:
    workflow = step.settings.get("workflow")
    if isinstance(workflow, str) and workflow.strip():
        try:
            workflow = json.loads(workflow)
        except ValueError as e:
            raise MediaError(f"the step's ComfyUI workflow isn't JSON ({e})") from None
    if not isinstance(workflow, dict) or not workflow:
        raise MediaError("the step has no ComfyUI workflow (API format)")
    return workflow


def _comfy_file(outputs: dict) -> dict | None:
    """The first file a finished workflow saved: a saved one before a preview."""
    found = []
    for output in outputs.values():
        if not isinstance(output, dict):
            continue
        for key in ("images", "audio", "gifs", "videos"):
            found += [f for f in output.get(key) or [] if isinstance(f, dict) and f.get("filename")]
    found.sort(key=lambda f: f.get("type") != "output")
    return found[0] if found else None


def _comfy_error(status: dict) -> str:
    for message in status.get("messages") or []:
        if isinstance(message, list) and len(message) == 2 and message[0] == "execution_error":
            detail = message[1] or {}
            return f"ComfyUI: {detail.get('node_type', 'a node')} failed: {detail.get('exception_message', '')}".strip()
    return "ComfyUI couldn't run the workflow"


async def _comfyui(step: MediaStep, capability: str, args: dict) -> MediaFile:
    base = step.provider.base_url.rstrip("/")
    prompt = fill(_workflow(step), placeholder_values(step, capability, args))
    async with _Http(step.provider) as http:
        queued = await http.json("POST", f"{base}/prompt", {"prompt": prompt, "client_id": uuid.uuid4().hex})
        prompt_id = queued.get("prompt_id") if isinstance(queued, dict) else None
        if not prompt_id:
            raise MediaError(f"ComfyUI didn't take the workflow: {str(queued)[:200]}")
        try:
            while True:
                history = await http.json("GET", f"{base}/history/{prompt_id}")
                entry = history.get(prompt_id) if isinstance(history, dict) else None
                if entry:
                    status = entry.get("status") or {}
                    if status.get("status_str") == "error":
                        raise MediaError(_comfy_error(status))
                    found = _comfy_file(entry.get("outputs") or {})
                    if found:
                        break
                    if status.get("completed"):
                        raise MediaError("the workflow finished without saving a file")
                await asyncio.sleep(COMFY_POLL_SECONDS)
        except asyncio.CancelledError:
            # The job ran out of time: take it out of ComfyUI's queue, or stop it if it has started,
            # so it doesn't hold the graphics card for nobody.
            await asyncio.shield(_comfy_cancel(step.provider, prompt_id))
            raise
        where = {"filename": found["filename"], "subfolder": found.get("subfolder", ""), "type": found.get("type")}
        query = urlencode({key: value or ("output" if key == "type" else "") for key, value in where.items()})
        data, content_type = await http.call("GET", f"{base}/view?{query}")
    fallback = found["filename"].rsplit(".", 1)[-1] if "." in found["filename"] else FORMATS[capability]
    return MediaFile(data, f"{capability}.{extension(data, content_type, fallback)}")


async def _comfy_cancel(provider: ProviderInfo, prompt_id: str):
    base = provider.base_url.rstrip("/")
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=FREE_TIMEOUT)) as session:
            async with session.post(f"{base}/queue", json={"delete": [prompt_id]}):
                pass
            async with session.post(f"{base}/interrupt", json={"prompt_id": prompt_id}):
                pass
    except Exception as e:
        log.debug(f"Couldn't cancel ComfyUI job {prompt_id}: {e!r}")


async def _custom_http(step: MediaStep, capability: str, args: dict) -> MediaFile:
    p = step.provider
    v = placeholder_values(step, capability, args)
    url = fill_text(p.base_url, v, escape=lambda value: quote(value, safe=""))
    body = raw = None
    template = (p.body_template or "").strip()
    if p.http_method.upper() != "GET" and template:
        try:
            parsed = json.loads(template)
        except ValueError:
            raw = fill_text(template, v).encode("utf-8")
        else:
            body = fill(parsed, v)
    async with _Http(p) as http:
        data, content_type = await http.call(p.http_method.upper(), url, body=body, raw=raw)
        if p.result_kind != "body":
            try:
                answer = json.loads(data)
            except ValueError:
                raise MediaError("the answer isn't JSON; set the result type to the whole response") from None
            value = at_path(answer, p.result_path)
            if not isinstance(value, str) or not value:
                raise MediaError(f"{p.result_path or 'the answer'} isn't text")
            if p.result_kind == "url":
                data, content_type = await http.call("GET", value)
            else:
                data, content_type = _from_base64(value), ""
    return MediaFile(data, f"{capability}.{extension(data, content_type, FORMATS[capability])}")


async def _google(step: MediaStep, capability: str, args: dict) -> MediaFile:
    v = placeholder_values(step, capability, args)
    options = types.HttpOptions(timeout=int(step.provider.timeout * 1000), extra_body=_extra(step) or None)
    client = genai.Client(api_key=step.provider.api_key, http_options=options)
    if capability == IMAGE and step.model.startswith("imagen"):
        response = await client.aio.models.generate_images(
            model=step.model, prompt=v["prompt"], config=types.GenerateImagesConfig(number_of_images=1)
        )
        images = response.generated_images or []
        image = images[0].image if images else None
        if image is None or not image.image_bytes:
            raise MediaError("the answer had no image")
        data = image.image_bytes
        return MediaFile(data, f"image.{extension(data, image.mime_type or '', 'png')}")

    if capability == IMAGE:
        want, contents = "image/", v["prompt"]
        config = types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"])
    elif capability == SPEECH:
        want, contents = "audio/", v["text"]
        voice = types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=v["voice"]))
        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"], speech_config=types.SpeechConfig(voice_config=voice)
        )
    else:
        want = "audio/"
        contents = f"{v['prompt']}\n\nAbout {v['seconds']} seconds long."
        if v["lyrics"]:
            contents += f"\n\nLyrics:\n{v['lyrics']}"
        config = types.GenerateContentConfig(response_modalities=["AUDIO"])
    response = await client.aio.models.generate_content(model=step.model, contents=contents, config=config)
    for candidate in response.candidates or []:
        for part in (candidate.content.parts if candidate.content else None) or []:
            blob = part.inline_data
            if not blob or not blob.data or not (blob.mime_type or "").startswith(want):
                continue
            data, mime = blob.data, blob.mime_type or ""
            if "l16" in mime.lower() or "pcm" in mime.lower():
                data, mime = wav_from_pcm(data, rate=_pcm_rate(mime)), "audio/wav"
            name = "image" if capability == IMAGE else capability
            return MediaFile(data, f"{name}.{extension(data, mime, FORMATS[capability])}")
    raise MediaError(f"the answer had no {'image' if capability == IMAGE else 'audio'}")


def failure(exc: BaseException) -> str:
    """A failed step's reason, short, for the turn's record."""
    if isinstance(exc, MediaBusyError):
        return "busy"
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(exc, MediaError):
        return str(exc)[:160]
    if isinstance(exc, genai_errors.APIError):
        return f"error {exc.code}: {(exc.message or '')[:120]}"
    return type(exc).__name__


# ---------------- freeing the GPU ----------------


async def unload_chat_models(chat_models: list[tuple[ProviderInfo, list[str]]], media: ProviderInfo):
    """
    Unload the chat models served on the same machine as `media` (Ollama: keep_alive 0), so the
    media job has the graphics card. A server that isn't Ollama answers 404, which is let be.
    """
    for provider, models in chat_models:
        if provider.google or not provider.own_server or not same_machine(provider.base_url, media.base_url):
            continue
        root = re.sub(r"/v1/?$", "", provider.base_url.rstrip("/"))
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=FREE_TIMEOUT)) as session:
                for model in models:
                    body = {"model": model_name(model), "keep_alive": 0}
                    async with session.post(f"{root}/api/generate", json=body) as response:
                        if response.status < 400:
                            log.info(f"Unloaded {model_name(model)} from {provider.name} to make room for a media job")
        except Exception as e:
            log.debug(f"Couldn't unload the chat models on {provider.name}: {e!r}")


async def free_comfyui(provider: ProviderInfo):
    """ComfyUI lets go of its models, so the chat model can load again."""
    base = provider.base_url.rstrip("/")
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=FREE_TIMEOUT)) as session:
            async with session.post(f"{base}/free", json={"unload_models": True, "free_memory": True}):
                pass
    except Exception as e:
        log.debug(f"Couldn't ask ComfyUI ({provider.name}) to free its memory: {e!r}")


# ---------------- lines and guards ----------------


class MediaLine:
    """
    One provider's media jobs: at most `limit` at once. A job that would wait longer than its route
    allows gives up (MediaBusyError). How long a job takes is learned as they run, for the estimate
    the guards check before a job is even queued.
    """

    def __init__(self, limit: int = 1, guess: float = 30.0):
        self.limit = max(limit, 1)
        self.seconds = guess
        self._running = 0
        self._waiting = 0
        self._cond = asyncio.Condition()

    def configure(self, limit: int):
        self.limit = max(limit, 1)

    @property
    def has_room(self) -> bool:
        return self._running < self.limit and not self._waiting

    def wait_estimate(self) -> float:
        """About how long a job queued now would wait before it starts."""
        ahead = self._running + self._waiting
        if ahead < self.limit:
            return 0.0
        return (ahead - self.limit + 1) * self.seconds / self.limit

    async def run(self, factory: Callable[[], Awaitable[Any]], wait_timeout: float | None, job_timeout: float):
        async with self._cond:
            self._waiting += 1
            try:
                async with asyncio.timeout(wait_timeout or None):
                    await self._cond.wait_for(lambda: self._running < self.limit)
            except TimeoutError:
                raise MediaBusyError() from None
            finally:
                self._waiting -= 1
            self._running += 1
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(factory(), job_timeout)
        finally:
            async with self._cond:
                self._running -= 1
                self._cond.notify_all()
        self.seconds = 0.7 * self.seconds + 0.3 * (time.monotonic() - started)
        return result


async def made_today(capability: str, author_id: int) -> tuple[int, int]:
    """Files of this kind made today (Pacific): by this person, and by the whole bot."""
    from ..models import Turn

    made = Turn.objects.filter(capability=capability, outcome=Turn.Outcome.DONE, created_at__gte=quota_day_start())
    return await made.filter(author_id=author_id).acount(), await made.acount()


class MediaDesk:
    """
    What the cog keeps for generated media: a cooldown per kind, the jobs asked for and not yet done,
    a line per provider, and the jobs running now.
    """

    def __init__(self):
        self._cooldowns: dict[str, UserCooldown] = {}
        self._lines: dict[str, MediaLine] = {}
        # Jobs asked for and not done, by kind and by (kind, person): they count toward the day's
        # limits before their record is written.
        self._pending: Counter = Counter()
        self._turns: Counter = Counter()
        self.tasks: set[asyncio.Task] = set()

    def line(self, provider: ProviderInfo, capability: str = IMAGE) -> MediaLine:
        line = self._lines.get(provider.name)
        if line is None:
            line = self._lines[provider.name] = MediaLine(guess=FIRST_GUESS_SECONDS.get(capability, 30.0))
        line.configure(provider.max_concurrent)
        return line

    def cooldown(self, route: MediaRoute) -> UserCooldown:
        cooldown = self._cooldowns.setdefault(route.capability, UserCooldown())
        cooldown.seconds = route.cooldown_seconds
        return cooldown

    def wait_estimate(self, route: MediaRoute) -> float:
        return min(self.line(step.provider, route.capability).wait_estimate() for step in route.steps)

    async def ask(self, route: MediaRoute, author_id: int, args: dict, queued: list[MediaJob]) -> dict:
        """
        A media tool call's answer: the job queued on the turn's list (`queued`), or why not, for the
        model to pass on. One job of a kind per turn: a model that asks twice, or a second model
        trying the turn after the first failed, finds the one already asked for.
        """
        capability = route.capability
        if any(job.capability == capability for job in queued):
            return {"started": True, "note": "Already asked for; it follows your reply."}
        texts = [str(args.get(key) or "") for key in ("prompt", "lyrics", "text")]
        if not any(text.strip() for text in texts):
            return {"error": "Nothing was said to make. Ask what they'd like."}
        if route.blocked(*texts):
            return {"error": "That has a word this server doesn't allow in requests. Say so, without repeating it."}
        wait = self.cooldown(route).retry_after(author_id)
        if wait > 0:
            return {"error": f"They can ask for another in {math.ceil(wait)} seconds."}
        mine, everyone = await made_today(capability, author_id)
        mine += self._pending[(capability, author_id)]
        everyone += self._pending[capability]
        if route.per_person_daily and mine >= route.per_person_daily:
            return {"error": f"They've had today's {route.per_person_daily}; more tomorrow."}
        if route.bot_daily and everyone >= route.bot_daily:
            return {"error": "The bot has made all it may today; more tomorrow."}
        if route.max_wait_seconds and self.wait_estimate(route) > route.max_wait_seconds:
            return {"error": BUSY_MESSAGE}
        self.cooldown(route).stamp(author_id)
        self._pending[capability] += 1
        self._pending[(capability, author_id)] += 1
        queued.append(MediaJob(route=route, args=dict(args), author_id=author_id))
        return {
            "started": True,
            "note": "It will be posted right after your reply. Say briefly that it's on its way; don't "
            "describe it as finished.",
        }

    def drop(self, job: MediaJob):
        """The job is done, or will never run: it no longer counts as asked for."""
        for key in (job.capability, (job.capability, job.author_id)):
            self._pending[key] = max(self._pending[key] - 1, 0)

    def steps(self, route: MediaRoute) -> list[MediaStep]:
        """The route's steps in the order this job tries them (Priority: those with room first)."""
        steps = list(route.steps)
        if route.pattern == ROUND_ROBIN:
            self._turns[route.capability] += 1
            steps = rotate(steps, self._turns[route.capability])
        return sorted(steps, key=lambda step: not self.line(step.provider, route.capability).has_room)

    async def produce(
        self,
        job: MediaJob,
        *,
        chat_models: list[tuple[ProviderInfo, list[str]]] = (),
        on_request: Callable[[str], Awaitable[None]] | None = None,
        used: Callable[[str], int] | None = None,
        daily_stop_percent: int = 100,
    ) -> MediaOutcome:
        """
        The job's file, from the first step that can make it. A step past its daily limit is
        skipped; one that is busy, fails or runs out of time passes the job to the next. A Google
        step's request goes to `on_request` (Daily usage), and its daily limit is Google's, with the
        daily stop below it. The caller drops the job (drop) once it is posted or given up on.
        """
        route = job.route
        outcome = MediaOutcome()
        for step in self.steps(route):
            limit = step.requests_per_day
            if step.provider.google:
                limit = paced(limit, daily_stop_percent)
            if limit and used is not None and used(step.usage_key) >= limit:
                outcome.failures.append((step.usage_key, "daily limit"))
                continue

            async def attempt(step=step):
                if route.free_gpu and step.provider.own_server:
                    await unload_chat_models(list(chat_models), step.provider)
                outcome.requests += 1
                if step.provider.google and on_request is not None:
                    await on_request(step.usage_key)
                try:
                    return await make(step, route.capability, job.args)
                finally:
                    if route.free_gpu and step.provider.kind == COMFYUI:
                        await asyncio.shield(free_comfyui(step.provider))

            line = self.line(step.provider, route.capability)
            try:
                file = await line.run(attempt, route.max_wait_seconds or None, step.provider.timeout)
            except Exception as e:
                reason = failure(e)
                outcome.failures.append((step.usage_key, reason))
                log.warning(f"{step.usage_key} couldn't make the {route.capability}: {reason}")
                continue
            if len(file.data) > MAX_FILE_BYTES:
                reason = f"file too big ({len(file.data) / 1024 / 1024:.1f} MB)"
                outcome.failures.append((step.usage_key, reason))
                log.warning(f"{step.usage_key} made a {route.capability} Discord won't take: {reason}")
                continue
            outcome.file = file
            outcome.answered_by = step.usage_key
            return outcome
        return outcome
