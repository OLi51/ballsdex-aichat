"""
Find (2.0.0): media servers already running on this machine, and the steps that would use them, for
the admin page's one-click Image, Song and Speech routes.

Find looks at Docker's name for the host and at localhost, on each server's usual port, and at any
address the owner types:
- ComfyUI (8188): GET /object_info lists its nodes and models. A Stable Diffusion checkpoint gives an
  Image step with a ready workflow; ACE-Step's nodes and checkpoint give a Song step.
- Kokoro-FastAPI (8880): GET /v1/audio/voices gives a Speech step.
- LocalAI (8080): GET /v1/models; a model named for pictures or speech gives that step.

Nothing is downloaded or installed: Find only offers what is already there.

No Django or discord imports, so the admin page can use it; the model classes are passed in, as
presets.write_setup takes them.
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import aiohttp

from .presets import COMFYUI, IMAGE, OPENAI, SONG, SPEECH, ProviderSpec, StepSpec

log = logging.getLogger("ballsdex.packages.aichat")

# Docker's name for the host first: from the bot's or the admin page's container, that is where a
# server of the owner's own runs. localhost is for a bot run straight on the machine.
HOSTS = ("host.docker.internal", "localhost")
_THIS_MACHINE = {"host.docker.internal", "localhost", "127.0.0.1", "::1"}
COMFYUI_PORT = 8188
KOKORO_PORT = 8880
LOCALAI_PORT = 8080
PROBE_SECONDS = 3.0

NEGATIVE = "blurry, low quality, deformed, text, watermark"
# Image models on LocalAI, by name.
_IMAGE_NAMES = re.compile(r"stable|sdxl|\bsd|flux|dreamshaper|diffusion|dall", re.I)
_SPEECH_NAMES = re.compile(r"tts|piper|kokoro|bark|voice|speech", re.I)

_SD_NODES = ("CheckpointLoaderSimple", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage")
_ACE_NODES = (
    "CheckpointLoaderSimple",
    "TextEncodeAceStepAudio",
    "EmptyAceStepLatentAudio",
    "ModelSamplingSD3",
    "ConditioningZeroOut",
    "KSampler",
    "VAEDecodeAudio",
)


@dataclass
class Suggestion:
    """A step Find can add in one click, with the provider it needs."""

    capability: str
    provider: ProviderSpec
    step: StepSpec
    note: str = ""


@dataclass
class FindResult:
    suggestions: list[Suggestion] = field(default_factory=list)
    # What was looked at and what answered, for the admin page.
    looked: list[str] = field(default_factory=list)
    found: list[str] = field(default_factory=list)


# ---------------- ComfyUI workflows (API format) ----------------


def image_workflow(checkpoint: str) -> dict:
    """Stable Diffusion, text to image: {prompt}, {negative}, {width}, {height}, {steps}, {seed}."""
    return {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": "{width}", "height": "{height}", "batch_size": 1}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "{prompt}", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "{negative}", "clip": ["4", 1]}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": "{seed}",
                "steps": "{steps}",
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "aichat", "images": ["8", 0]}},
    }


def song_workflow(checkpoint: str, save: str = "SaveAudio") -> dict:
    """ACE-Step, text to song: {prompt} (the style tags), {lyrics}, {seconds}, {steps}, {seed}."""
    saved = {"audio": ["7", 0], "filename_prefix": "audio/aichat"}
    if save == "SaveAudioMP3":
        saved["quality"] = "V0"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {
            "class_type": "TextEncodeAceStepAudio",
            "inputs": {"clip": ["1", 1], "tags": "{prompt}", "lyrics": "{lyrics}", "lyrics_strength": 0.99},
        },
        "3": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        "4": {"class_type": "EmptyAceStepLatentAudio", "inputs": {"seconds": "{seconds}", "batch_size": 1}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 5.0}},
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": "{seed}",
                "steps": "{steps}",
                "cfg": 5.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["5", 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
            },
        },
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": save, "inputs": saved},
    }


def _choices(info: dict, node: str, name: str) -> list[str]:
    """A ComfyUI node input's choices, from /object_info (old and new list formats)."""
    try:
        spec = info[node]["input"]["required"][name]
    except (KeyError, TypeError):
        return []
    if spec and isinstance(spec[0], list):
        return [str(c) for c in spec[0]]
    if len(spec) > 1 and spec[0] == "COMBO" and isinstance(spec[1], dict):
        return [str(c) for c in spec[1].get("options") or []]
    return []


def comfyui_suggestions(base_url: str, info: dict, name: str = "comfyui") -> list[Suggestion]:
    """The steps a ComfyUI server can take, from its /object_info."""
    provider = ProviderSpec(name, COMFYUI, base_url=base_url, timeout_seconds=300, warm_up=False)
    checkpoints = _choices(info, "CheckpointLoaderSimple", "ckpt_name")
    out = []
    pictures = sorted(c for c in checkpoints if not re.search(r"ace|audio|song", c, re.I))
    if pictures and all(node in info for node in _SD_NODES):
        checkpoint = pictures[0]
        xl = bool(re.search(r"xl|flux|sd3", checkpoint, re.I))
        settings = {
            "size": "1024x1024" if xl else "512x512",
            "steps": 25 if xl else 20,
            "negative": NEGATIVE,
            "workflow": image_workflow(checkpoint),
        }
        out.append(
            Suggestion(IMAGE, provider, StepSpec(name, checkpoint, settings=settings), f"ComfyUI with {checkpoint}")
        )
    songs = sorted(c for c in checkpoints if re.search(r"ace", c, re.I))
    if songs and all(node in info for node in _ACE_NODES) and ("SaveAudio" in info or "SaveAudioMP3" in info):
        save = "SaveAudioMP3" if "SaveAudioMP3" in info else "SaveAudio"
        settings = {
            "max_seconds": 60,
            "lyrics": True,
            "instrumental": "[inst]",
            "steps": 50,
            "workflow": song_workflow(songs[0], save),
        }
        out.append(Suggestion(SONG, provider, StepSpec(name, songs[0], settings=settings), f"ComfyUI with {songs[0]}"))
    return out


def kokoro_suggestions(base_url: str, voices: dict, name: str = "kokoro") -> list[Suggestion]:
    """A Speech step on Kokoro-FastAPI, from its /v1/audio/voices."""
    names = [str(v) for v in (voices.get("voices") or []) if v]
    if not names:
        return []
    voice = "af_heart" if "af_heart" in names else names[0]
    provider = ProviderSpec(name, OPENAI, base_url=f"{base_url}/v1", timeout_seconds=60, warm_up=False)
    settings = {"voice": voice, "format": "mp3", "max_seconds": 30}
    return [Suggestion(SPEECH, provider, StepSpec(name, "kokoro", settings=settings), f"Kokoro, voice {voice}")]


def localai_suggestions(base_url: str, models: dict, name: str = "localai") -> list[Suggestion]:
    """Image and Speech steps on LocalAI (or any OpenAI-compatible server), from model names."""
    ids = [str(m.get("id")) for m in (models.get("data") or []) if isinstance(m, dict) and m.get("id")]
    provider = ProviderSpec(name, OPENAI, base_url=f"{base_url}/v1", timeout_seconds=120, warm_up=False)
    out = []
    image = next((i for i in ids if _IMAGE_NAMES.search(i)), None)
    if image:
        out.append(Suggestion(IMAGE, provider, StepSpec(name, image, settings={"size": "512x512"}), f"{image}"))
    speech = next((i for i in ids if _SPEECH_NAMES.search(i)), None)
    if speech:
        out.append(Suggestion(SPEECH, provider, StepSpec(name, speech, settings={"max_seconds": 30}), f"{speech}"))
    return out


# ---------------- looking ----------------


async def _get_json(session: aiohttp.ClientSession, url: str):
    try:
        async with session.get(url) as response:
            if response.status >= 400:
                return None
            return json.loads(await response.read())
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError):
        return None


async def find_media(hosts: tuple[str, ...] = HOSTS, also: tuple[str, ...] = ()) -> FindResult:
    """
    Every media step a server here could take. `also`: addresses the owner typed, each asked as all
    three kinds. A server found under two names (both mean this machine) is offered once.
    """
    probes: list[tuple[str, str]] = []
    for host in hosts:
        probes += [
            ("comfyui", f"http://{host}:{COMFYUI_PORT}"),
            ("kokoro", f"http://{host}:{KOKORO_PORT}"),
            ("localai", f"http://{host}:{LOCALAI_PORT}"),
        ]
    for address in also:
        address = address.strip().rstrip("/")
        address = re.sub(r"/v1$", "", address)
        if address:
            probes += [("comfyui", address), ("kokoro", address), ("localai", address)]

    paths = {"comfyui": "/object_info", "kokoro": "/v1/audio/voices", "localai": "/v1/models"}
    result = FindResult()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=PROBE_SECONDS)) as session:
        answers = await asyncio.gather(*(_get_json(session, base + paths[kind]) for kind, base in probes))
    seen: set[str] = set()
    for (kind, base), answer in zip(probes, answers):
        result.looked.append(f"{kind} at {base}")
        if not isinstance(answer, dict):
            continue
        if kind == "comfyui":
            found = comfyui_suggestions(base, answer)
        elif kind == "kokoro":
            found = kokoro_suggestions(base, answer)
        else:
            found = localai_suggestions(base, answer)
        # A server is offered once, as the kind it answered first (Kokoro answers /v1/models too),
        # and this machine's port once under whichever of its names answered first.
        parts = urlsplit(base)
        key = str(parts.port) if (parts.hostname or "") in _THIS_MACHINE else base
        if not found or key in seen:
            continue
        seen.add(key)
        result.found.append(f"{kind} at {base}")
        result.suggestions += found
    return result


def add_suggestion(suggestion: Suggestion, *, Provider, Route, Step):
    """
    One click: the provider (reused when one already has that address and kind), the step at the end
    of its route, and the route turned on. The model classes are passed in.
    """
    spec = suggestion.provider
    provider = Provider.objects.filter(kind=spec.kind, base_url=spec.base_url).first()
    if provider is None:
        name, n = spec.name, 2
        while Provider.objects.filter(name=name).exists():
            name, n = f"{spec.name}{n}", n + 1
        provider = Provider.objects.create(
            name=name,
            kind=spec.kind,
            base_url=spec.base_url,
            timeout_seconds=spec.timeout_seconds,
            warm_up=spec.warm_up,
        )
    route, _ = Route.objects.get_or_create(capability=suggestion.capability)
    last = route.steps.order_by("-position").values_list("position", flat=True).first()
    step = Step.objects.create(
        route=route,
        position=0 if last is None else last + 1,
        provider=provider,
        model=suggestion.step.model,
        settings=suggestion.step.settings,
    )
    if not route.enabled:
        route.enabled = True
        route.save(update_fields=("enabled",))
    return step
