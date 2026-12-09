"""
The admin page's Check buttons (2.0.0): what each provider answers, asked from the admin panel's own
container. Plain sync code for a Django view: urllib, and google-genai's sync client for Google.

A key goes only to its own provider: redirects are not followed, so it never reaches another host.

No Django or discord imports.
"""

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .addresses import is_own_server, resolve_secret
from .discover import _choices
from .presets import COMFYUI, CUSTOM_HTTP, GOOGLE, IMAGE, OPENAI, SONG, SPEECH

log = logging.getLogger("ballsdex.packages.aichat")

TIMEOUT = 10.0
MAX_BYTES = 4 * 1024 * 1024
# The context test sends about this share of the provider's context, and calls a count under CUT_SHARE
# of what was sent a cut (no tokenizer is that far off).
TEST_SHARE = 0.8
CUT_SHARE = 0.6
FILLER = "The quick brown fox jumps over the lazy dog while seven wizards quietly judge the boxing match. "

# Google's media models, by name.
GOOGLE_MEDIA = {IMAGE: re.compile(r"imagen|image"), SPEECH: re.compile(r"tts"), SONG: re.compile(r"lyria|music")}


@dataclass
class Result:
    ok: bool
    summary: str
    models: list[str] = field(default_factory=list)
    # The context the server runs the model with, in tokens, when it says.
    context: int | None = None
    # Ollama: the models loaded right now.
    loaded: list[str] | None = None
    notes: list[str] = field(default_factory=list)

    def dumps(self) -> str:
        return json.dumps(asdict(self))


def loads(text: str) -> Result | None:
    """A stored check result (Provider.check_result), or None when there is none or it can't be read."""
    try:
        data = json.loads(text or "")
        return Result(**{k: data[k] for k in Result.__dataclass_fields__ if k in data})
    except (ValueError, TypeError, KeyError):
        return None


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirects)


def request(
    url: str, *, body: Any = None, headers: dict | None = None, timeout: float = TIMEOUT
) -> tuple[int, bytes]:
    """GET, or POST when there is a body (as JSON): the status and the answer. Raises URLError/OSError."""
    data = json.dumps(body).encode() if body is not None else None
    sent = dict(headers or {})
    if data is not None:
        sent["content-type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=sent, method="POST" if data is not None else "GET")
    try:
        with _OPENER.open(req, timeout=timeout) as response:
            return response.status, response.read(MAX_BYTES)
    except urllib.error.HTTPError as e:
        return e.code, e.read(65_536) if e.fp else b""


def _json(data: bytes) -> Any:
    try:
        return json.loads(data)
    except ValueError:
        return None


def _why(e: BaseException) -> str:
    reason = getattr(e, "reason", None) or e
    return f"{type(reason).__name__}: {reason}" if str(reason) else type(reason).__name__


def _headers(provider) -> dict:
    headers = {str(k): resolve_secret(str(v)) for k, v in (getattr(provider, "headers", None) or {}).items()}
    key = resolve_secret(getattr(provider, "api_key", "") or "")
    if key:
        headers.setdefault("Authorization", f"Bearer {key}")
    return headers


def ollama_root(base_url: str) -> str:
    """The server's own address from an OpenAI-compatible one: Ollama's API is beside /v1."""
    base = base_url.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def _origin(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc, "/", "", ""))


# ---------------- each kind ----------------


def google_models(key: str) -> list[str]:
    """The models a Google key reaches, by name. Raises what google-genai raises."""
    from google import genai

    client = genai.Client(api_key=key)
    names = []
    for model in client.models.list(config={"page_size": 1000}):
        name = (model.name or "").removeprefix("models/")
        actions = model.supported_actions or []
        if name and ("generateContent" in actions or "predict" in actions or name.startswith("imagen")):
            names.append(name)
    return sorted(set(names))


def check_google(provider) -> Result:
    key = resolve_secret(provider.api_key)
    if not key:
        return Result(False, "No key. Paste one from AI Studio, or a reference such as env:GEMINI_API_KEY.")
    try:
        models = google_models(key)
    except Exception as e:
        return Result(False, f"Google refused the key: {_why(e)}")
    notes = [
        "Whether the key is on the free tier isn't something Google's API says; AI Studio's API keys page shows "
        "it, and each step's limits here are the free tier's."
    ]
    for capability, pattern in GOOGLE_MEDIA.items():
        found = [m for m in models if pattern.search(m)]
        if found:
            notes.append(f"{capability.capitalize()}: {', '.join(found[:6])}.")
    return Result(True, f"The key works: it reaches {len(models)} models.", models=models, notes=notes)


def check_openai(provider) -> Result:
    base = provider.base_url.rstrip("/")
    try:
        status, data = request(base + "/models", headers=_headers(provider))
    except (urllib.error.URLError, OSError) as e:
        hint = ""
        if "localhost" in base or "127.0.0.1" in base:
            hint = " From the bot's Docker containers, this machine is host.docker.internal, not localhost."
        return Result(False, f"Couldn't reach {base}/models ({_why(e)}).{hint}")
    listed = _json(data)
    if status != 200 or not isinstance(listed, dict):
        why = ": not an OpenAI-compatible list" if status == 200 else ""
        return Result(False, f"{base}/models answered {status}{why}.")
    models = sorted(str(m.get("id")) for m in listed.get("data") or [] if isinstance(m, dict) and m.get("id"))
    result = Result(True, f"It answers: {len(models)} models.", models=models)
    if not models:
        result.notes.append("It lists no models. On Ollama: ollama pull gemma4:e4b (or the model you want).")

    if is_own_server(base):
        # Ollama tells which models are loaded now, and with what context.
        try:
            status, data = request(ollama_root(base) + "/api/ps", timeout=3)
        except (urllib.error.URLError, OSError):
            status = 0
        running = _json(data) if status == 200 else None
        if isinstance(running, dict):
            loaded = running.get("models") or []
            result.loaded = [str(m.get("name") or m.get("model")) for m in loaded if isinstance(m, dict)]
            contexts = [int(m["context_length"]) for m in loaded if isinstance(m, dict) and m.get("context_length")]
            if contexts:
                result.context = min(contexts)
    if result.context and result.context != provider.context_tokens:
        if result.context < provider.context_tokens:
            result.notes.append(
                f"The server runs {result.context:,} tokens of context; this provider is set to "
                f"{provider.context_tokens:,}, so long turns get cut. Set OLLAMA_CONTEXT_LENGTH on the server to "
                f"{provider.context_tokens:,}, or lower Context here to {result.context:,}."
            )
        else:
            result.notes.append(
                f"The server runs {result.context:,} tokens of context; this provider is set to "
                f"{provider.context_tokens:,}. Raising Context here to match lets turns keep more."
            )
    return result


def check_comfyui(provider) -> Result:
    root = provider.base_url.rstrip("/")
    headers = _headers(provider)
    try:
        status, data = request(root + "/system_stats", headers=headers)
    except (urllib.error.URLError, OSError) as e:
        return Result(False, f"Couldn't reach {root} ({_why(e)}). ComfyUI listens on 8188 unless told otherwise.")
    stats = _json(data)
    if status != 200 or not isinstance(stats, dict):
        return Result(False, f"{root}/system_stats answered {status}: is this ComfyUI?")
    version = (stats.get("system") or {}).get("comfyui_version") or "?"
    summary = f"ComfyUI {version} answers."
    devices = [d for d in stats.get("devices") or [] if isinstance(d, dict)]
    if devices and devices[0].get("vram_total"):
        total, free = devices[0].get("vram_total") or 0, devices[0].get("vram_free") or 0
        name = str(devices[0].get("name") or "GPU").split(":")[-1].strip()
        summary += f" {name}: {free / 2**30:.1f} of {total / 2**30:.1f} GiB free."
    try:
        status, data = request(root + "/object_info/CheckpointLoaderSimple", headers=headers)
    except (urllib.error.URLError, OSError):
        status = 0
    info = _json(data) if status == 200 else None
    checkpoints = _choices(info or {}, "CheckpointLoaderSimple", "ckpt_name") if isinstance(info, dict) else []
    result = Result(True, summary, models=checkpoints)
    if not checkpoints:
        result.notes.append("No checkpoints in ComfyUI's models/checkpoints: an Image or Song step needs one.")
    return result


def check_custom_http(provider) -> Result:
    origin = _origin(provider.base_url.replace("{", "").replace("}", ""))
    try:
        status, _ = request(origin, timeout=5)
    except (urllib.error.URLError, OSError) as e:
        return Result(False, f"Couldn't reach {origin} ({_why(e)}).")
    return Result(
        True,
        f"{origin} answers ({status}). A Custom HTTP step is only tried for real when it makes a file.",
    )


CHECKS = {GOOGLE: check_google, OPENAI: check_openai, COMFYUI: check_comfyui, CUSTOM_HTTP: check_custom_http}


def check(provider) -> Result:
    checker = CHECKS.get(provider.kind)
    if checker is None:
        return Result(False, f"Unknown kind {provider.kind!r}.")
    try:
        return checker(provider)
    except Exception as e:  # a check must never break the admin page
        log.warning(f"Checking {getattr(provider, 'name', '?')} failed: {e!r}")
        return Result(False, f"The check itself failed: {_why(e)}")


def context_test(provider, model: str) -> Result:
    """
    Whether the server keeps a request as big as this provider's context allows: one request of about
    TEST_SHARE of the context, asking for one token back. Ollama keeps the system prompt and the latest
    message and drops the rest when its own context is smaller, without an error; the count it reports
    shows it. Loading the model first may take a while.
    """
    base = provider.base_url.rstrip("/")
    sent = int(provider.context_tokens * TEST_SHARE)
    words = FILLER * (sent * 4 // len(FILLER) + 1)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": words[: sent * 4] + "\nReply with OK."}],
        "max_tokens": 1,
        "stream": False,
    }
    try:
        status, data = request(base + "/chat/completions", body=body, headers=_headers(provider),
                               timeout=max(provider.timeout_seconds, 30))
    except (urllib.error.URLError, OSError) as e:
        return Result(False, f"Couldn't reach {base} ({_why(e)}).")
    answer = _json(data)
    if status != 200 or not isinstance(answer, dict):
        return Result(False, f"{model} answered {status}.")
    counted = int(((answer.get("usage") or {}).get("prompt_tokens")) or 0)
    if not counted:
        return Result(True, "The server doesn't say how many tokens it took, so a cut can't be seen from here.")
    if counted < sent * CUT_SHARE:
        return Result(
            False,
            f"Cut: about {sent:,} tokens were sent and the server kept {counted:,}. It runs a smaller context "
            f"than the {provider.context_tokens:,} set here: set OLLAMA_CONTEXT_LENGTH on the server to at least "
            f"{provider.context_tokens:,}, or lower Context here.",
            context=counted,
        )
    return Result(True, f"No cut: about {sent:,} tokens were sent and the server counted {counted:,}.")
