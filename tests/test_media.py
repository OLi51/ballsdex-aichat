"""2.0.0: pictures, songs and speech, asked for in chat and made after the reply."""

import asyncio
import base64
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from asgiref.sync import sync_to_async
from fakes import FakeChannel, FakeInteraction, FakeResponse, FakeUser, api_error, call, install_gemini, make_cog, say
from google.genai import types

import aichat.ext.media as media_mod
from aichat import discover
from aichat.ext.client import run_chat
from aichat.ext.decide import Plan
from aichat.ext.media import (
    CHARS_PER_SECOND,
    FAIL_MESSAGE,
    SPEECH_SECONDS,
    WORKING_MESSAGE,
    MediaBusyError,
    MediaDesk,
    MediaError,
    MediaJob,
    MediaLine,
    MediaRoute,
    MediaStep,
    at_path,
    extension,
    fill,
    make,
    placeholder_values,
    unload_chat_models,
    wav_from_pcm,
)
from aichat.ext.routing import ProviderInfo
from aichat.ext.tools import build_tools, choose_tools
from aichat.models import Provider, Route, Step, Turn
from aichat.presets import COMFYUI, CUSTOM_HTTP, GOOGLE, IMAGE, OPENAI, SONG, SPEECH

ALICE = FakeUser(1, "alice")
BOB = FakeUser(2, "bob")

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
MP3 = b"ID3" + b"0" * 32
FLAC = b"fLaC" + b"0" * 32


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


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

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def servers():
    made = []

    def start(script):
        server = MediaServer(script)
        made.append(server)
        return server

    yield start
    for server in made:
        server.close()


def info(kind, url="", name=None, **fields):
    return ProviderInfo(pk=1, name=name or kind, kind=kind, base_url=url, timeout=fields.pop("timeout", 10.0), **fields)


def step(provider, model="m", requests_per_day=0, **settings):
    key = model if provider.google else f"{provider.name}:{model}"
    return MediaStep(
        provider=provider, model=model, usage_key=key, requests_per_day=requests_per_day, settings=settings
    )


def route(capability=IMAGE, steps=None, **fields):
    return MediaRoute(capability=capability, steps=steps or [step(info(OPENAI, "http://127.0.0.1:9/v1"))], **fields)


# ---------------- templates and files ----------------


def test_a_lone_placeholder_keeps_its_type():
    template = {"a": "{seed}", "b": "a {prompt}!", "c": ["{width}"], "d": "{unknown}", "e": 3, "f": {"g": "{prompt}"}}
    out = fill(template, {"seed": 7, "prompt": "cat", "width": 512})
    assert out == {"a": 7, "b": "a cat!", "c": [512], "d": "{unknown}", "e": 3, "f": {"g": "cat"}}


def test_a_dotted_path_reads_dicts_and_lists():
    assert at_path({"data": [{"b64_json": "x"}]}, "data.0.b64_json") == "x"
    with pytest.raises(MediaError):
        at_path({"data": []}, "data.0")
    with pytest.raises(MediaError):
        at_path({"data": {}}, "data.url")


def test_a_files_kind_comes_from_its_bytes_then_its_type():
    assert extension(PNG) == "png"
    assert extension(MP3) == "mp3"
    assert extension(FLAC) == "flac"
    assert extension(b"xx", "audio/ogg; codecs=opus") == "ogg"
    assert extension(b"xx", "", "flac") == "flac"
    with wave.open(io.BytesIO(wav_from_pcm(b"\0\0" * 2400))) as wav:
        assert (wav.getframerate(), wav.getnframes(), wav.getnchannels()) == (24_000, 2400, 1)


def test_songs_and_speech_keep_to_their_longest_length():
    song = step(info(COMFYUI, "http://x"), max_seconds=30, lyrics=False, instrumental="[inst]")
    values = placeholder_values(song, SONG, {"prompt": "rock", "lyrics": "la la", "seconds": 90})
    assert (values["seconds"], values["lyrics"], values["prompt"]) == (30, "[inst]", "rock")
    assert placeholder_values(song, SONG, {"prompt": "rock", "seconds": "x"})["seconds"] == 30
    with_lyrics = step(info(COMFYUI, "http://x"))
    assert placeholder_values(with_lyrics, SONG, {"prompt": "rock", "lyrics": "la la"})["lyrics"] == "la la"

    speech = placeholder_values(step(info(OPENAI, "http://x")), SPEECH, {"text": "word " * 300})
    assert len(speech["text"]) <= SPEECH_SECONDS * CHARS_PER_SECOND
    assert speech["voice"] == "alloy"


def test_a_bad_setting_falls_back_to_the_default():
    values = placeholder_values(step(info(COMFYUI, "http://x"), size="big", steps="many"), IMAGE, {"prompt": "x"})
    assert (values["width"], values["height"], values["steps"]) == (1024, 1024, 20)


# ---------------- backends ----------------


async def test_an_openai_compatible_picture(servers):
    server = servers(lambda *a: {"data": [{"b64_json": b64(PNG)}]})
    provider = info(OPENAI, server.url + "/v1", api_key="sk-test")
    file = await make(step(provider, "sd", size="512x512", extra={"quality": "hd"}), IMAGE, {"prompt": "a cat"})
    assert (file.data, file.filename) == (PNG, "image.png")
    method, path, _, body, headers = server.requests[0]
    assert (method, path) == ("POST", "/v1/images/generations")
    assert body == {"model": "sd", "prompt": "a cat", "n": 1, "size": "512x512", "response_format": "b64_json",
                    "quality": "hd"}
    assert headers["authorization"] == "Bearer sk-test"


async def test_a_picture_at_a_url_is_fetched_without_the_key_elsewhere(servers):
    cdn = servers(lambda *a: PNG)
    api = servers(lambda *a: {"data": [{"url": f"{cdn.url}/img.png"}]})
    provider = info(OPENAI, f"http://localhost:{api.port}/v1", api_key="sk-test")
    file = await make(step(provider), IMAGE, {"prompt": "a cat"})
    assert file.data == PNG
    assert api.requests[0][4]["authorization"] == "Bearer sk-test"
    assert "authorization" not in cdn.requests[0][4]


async def test_openai_compatible_speech(servers):
    server = servers(lambda *a: MP3)
    provider = info(OPENAI, server.url + "/v1")
    file = await make(step(provider, "kokoro", voice="af_heart", speed=1.2), SPEECH, {"text": "hello there"})
    assert file.filename == "speech.mp3"
    _, path, _, body, headers = server.requests[0]
    assert path == "/v1/audio/speech"
    assert body == {
        "model": "kokoro", "input": "hello there", "voice": "af_heart", "speed": 1.2, "response_format": "mp3"
    }
    assert "authorization" not in headers


def comfy(outputs=None, error=None, polls_before=1):
    polls = []

    def script(method, path, query, body, headers):
        if path == "/prompt":
            return {"prompt_id": "p1", "number": 1, "node_errors": {}}
        if path == "/history/p1":
            polls.append(1)
            if len(polls) <= polls_before:
                return {}
            if error:
                failed = {"node_type": "KSampler", "exception_message": error}
                messages = [["execution_start", {}], ["execution_error", failed]]
                status = {"status_str": "error", "completed": False, "messages": messages}
                return {"p1": {"status": status, "outputs": {}}}
            return {"p1": {"status": {"status_str": "success", "completed": True}, "outputs": outputs or {}}}
        if path == "/view":
            return PNG
        if path in ("/free", "/queue", "/interrupt"):
            return {}
        return (404, {})

    return script


SAVED = {"9": {"images": [{"filename": "aichat_0001.png", "subfolder": "", "type": "output"}]}}


async def test_comfyui_runs_the_workflow_with_the_prompt_filled_in(servers, monkeypatch):
    monkeypatch.setattr(media_mod, "COMFY_POLL_SECONDS", 0.01)
    server = servers(comfy(SAVED))
    workflow = discover.image_workflow("sd15.safetensors")
    file = await make(
        step(info(COMFYUI, server.url), "sd15", workflow=workflow, size="512x768", steps=12),
        IMAGE,
        {"prompt": "a red fox"},
    )
    assert (file.data, file.filename) == (PNG, "image.png")
    queued = server.requests[0][3]["prompt"]
    assert queued["6"]["inputs"]["text"] == "a red fox"
    assert (queued["5"]["inputs"]["width"], queued["5"]["inputs"]["height"]) == (512, 768)
    assert isinstance(queued["3"]["inputs"]["seed"], int) and queued["3"]["inputs"]["steps"] == 12
    assert queued["4"]["inputs"]["ckpt_name"] == "sd15.safetensors"
    [view] = [r for r in server.requests if r[1] == "/view"]
    assert view[2]["filename"] == "aichat_0001.png" and view[2]["type"] == "output"


async def test_comfyui_says_which_node_failed(servers, monkeypatch):
    monkeypatch.setattr(media_mod, "COMFY_POLL_SECONDS", 0.01)
    server = servers(comfy(error="out of memory"))
    workflow = json.dumps(discover.image_workflow("sd15.safetensors"))
    with pytest.raises(MediaError, match="KSampler failed: out of memory"):
        await make(step(info(COMFYUI, server.url), workflow=workflow), IMAGE, {"prompt": "x"})


async def test_comfyui_without_a_workflow_is_a_clear_error():
    with pytest.raises(MediaError, match="no ComfyUI workflow"):
        await make(step(info(COMFYUI, "http://127.0.0.1:9")), IMAGE, {"prompt": "x"})


async def test_a_song_workflow_gets_its_length_and_lyrics(servers, monkeypatch):
    monkeypatch.setattr(media_mod, "COMFY_POLL_SECONDS", 0.01)
    saved = {"8": {"audio": [{"filename": "aichat_0001.flac", "subfolder": "audio", "type": "output"}]}}
    server = servers(comfy(saved))
    workflow = discover.song_workflow("ace.safetensors")
    settings = {"max_seconds": 60, "instrumental": "[inst]", "steps": 50, "workflow": workflow}
    asked = {"prompt": "lofi, piano", "seconds": 20}
    file = await make(step(info(COMFYUI, server.url), "ace", **settings), SONG, asked)
    queued = server.requests[0][3]["prompt"]
    assert queued["2"]["inputs"]["tags"] == "lofi, piano"
    assert queued["2"]["inputs"]["lyrics"] == "[inst]"
    assert queued["4"]["inputs"]["seconds"] == 20
    assert queued["6"]["inputs"]["steps"] == 50
    # The bytes say PNG here; a real FLAC would be named for what it is.
    assert file.filename == "song.png"


async def test_custom_http_get_with_the_prompt_in_the_address(servers):
    server = servers(lambda *a: PNG)
    provider = info(CUSTOM_HTTP, server.url + "/gen?q={prompt}&w={width}", http_method="GET", result_kind="body")
    file = await make(step(provider), IMAGE, {"prompt": "a cat & a dog"})
    method, path, query, _, _ = server.requests[0]
    assert (method, path, query) == ("GET", "/gen", {"q": "a cat & a dog", "w": "1024"})
    assert file.filename == "image.png"


async def test_custom_http_post_with_a_json_template_and_a_base64_answer(servers):
    server = servers(lambda *a: {"out": {"files": [b64(FLAC)]}})
    provider = info(
        CUSTOM_HTTP,
        server.url + "/song",
        body_template='{"tags": "{prompt}", "len": "{seconds}", "seed": 1}',
        result_path="out.files.0",
        result_kind="base64",
    )
    file = await make(step(provider, "ace"), SONG, {"prompt": "lofi", "seconds": 20})
    assert server.requests[0][3] == {"tags": "lofi", "len": 20, "seed": 1}
    assert (file.data, file.filename) == (FLAC, "song.flac")


async def test_custom_http_with_a_url_answer(servers):
    def script(method, path, *rest):
        return MP3 if path == "/file.mp3" else {"result": {"url": f"{server.url}/file.mp3"}}

    server = servers(script)
    provider = info(CUSTOM_HTTP, server.url + "/tts", body_template="say: {text}", result_path="result.url",
                    result_kind="url")
    file = await make(step(provider), SPEECH, {"text": "hi"})
    assert server.requests[0][3] == "say: hi"
    assert file.filename == "speech.mp3"


class FakeGenai:
    def __init__(self, parts):
        self.parts = parts
        self.requests = []
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, model, contents, config):
        self.requests.append((model, contents, config))
        return SimpleNamespace(candidates=[SimpleNamespace(content=types.Content(role="model", parts=self.parts))])


async def test_google_pictures_and_speech(monkeypatch):
    image = FakeGenai([types.Part(text="here"), types.Part(inline_data=types.Blob(mime_type="image/png", data=PNG))])
    monkeypatch.setattr(media_mod, "genai", SimpleNamespace(Client=lambda **kw: image))
    file = await make(step(info(GOOGLE, api_key="k"), "gemini-image"), IMAGE, {"prompt": "a cat"})
    assert (file.data, file.filename) == (PNG, "image.png")
    assert image.requests[0][2].response_modalities == ["TEXT", "IMAGE"]

    pcm = types.Blob(mime_type="audio/L16;codec=pcm;rate=24000", data=b"\0\0" * 100)
    speech = FakeGenai([types.Part(inline_data=pcm)])
    monkeypatch.setattr(media_mod, "genai", SimpleNamespace(Client=lambda **kw: speech))
    file = await make(step(info(GOOGLE, api_key="k"), "gemini-tts"), SPEECH, {"text": "hello"})
    assert file.filename == "speech.wav"
    with wave.open(io.BytesIO(file.data)) as wav:
        assert wav.getnframes() == 100
    config = speech.requests[0][2]
    assert config.speech_config.voice_config.prebuilt_voice_config.voice_name == "Kore"

    nothing = FakeGenai([types.Part(text="I can't draw")])
    monkeypatch.setattr(media_mod, "genai", SimpleNamespace(Client=lambda **kw: nothing))
    with pytest.raises(MediaError, match="no image"):
        await make(step(info(GOOGLE, api_key="k"), "gemini-image"), IMAGE, {"prompt": "a cat"})


# ---------------- guards, lines and steps ----------------


async def test_the_guards():
    await Turn.objects.all().adelete()
    desk = MediaDesk()
    guarded = route(per_person_daily=2, bot_daily=3, blocked_words=("dragon",))
    jobs = []
    assert "error" in await desk.ask(guarded, 1, {"prompt": "  "}, jobs)
    assert "error" in await desk.ask(guarded, 1, {"prompt": "a NSFW cat"}, jobs)
    assert "error" in await desk.ask(guarded, 1, {"prompt": "a red Dragon"}, jobs)
    assert (await desk.ask(guarded, 1, {"prompt": "a cat"}, jobs))["started"]
    # One of a kind per turn: asking again finds the one already asked for.
    assert (await desk.ask(guarded, 1, {"prompt": "a dog"}, jobs))["started"]
    assert len(jobs) == 1

    # One made today and one asked for: alice has had her two.
    await Turn.objects.acreate(capability=IMAGE, author_id=1, outcome="done")
    await Turn.objects.acreate(capability=IMAGE, author_id=1, outcome="failed")
    await Turn.objects.acreate(capability=SONG, author_id=1, outcome="done")
    refused = await desk.ask(guarded, 1, {"prompt": "a cow"}, [])
    assert "today's 2" in refused["error"]
    # Bob takes the bot's third; after that nobody gets one.
    assert (await desk.ask(guarded, 2, {"prompt": "a cow"}, []))["started"]
    assert "all it may today" in (await desk.ask(guarded, 3, {"prompt": "a cow"}, []))["error"]
    # A job that's done or dropped no longer counts.
    desk.drop(jobs[0])
    assert (await desk.ask(guarded, 1, {"prompt": "a cow"}, []))["started"]


async def test_the_cooldown_is_per_kind():
    await Turn.objects.all().adelete()
    desk = MediaDesk()
    image, song = route(cooldown_seconds=60), route(SONG, cooldown_seconds=60)
    assert (await desk.ask(image, 1, {"prompt": "a cat"}, []))["started"]
    assert "60 seconds" in (await desk.ask(image, 1, {"prompt": "a cat"}, []))["error"]
    assert (await desk.ask(song, 1, {"prompt": "rock"}, []))["started"]
    assert (await desk.ask(image, 2, {"prompt": "a cat"}, []))["started"]


async def test_a_long_line_is_turned_away_before_the_job_is_queued():
    await Turn.objects.all().adelete()
    desk = MediaDesk()
    busy = route(max_wait_seconds=10)
    line = desk.line(busy.steps[0].provider)
    line.seconds, line._running = 100.0, 1
    jobs = []
    assert "Too much" in (await desk.ask(busy, 1, {"prompt": "a cat"}, jobs))["error"]
    assert jobs == []


async def test_a_job_that_waits_too_long_gives_up():
    line = MediaLine(limit=1)
    gate = asyncio.Event()

    async def slow():
        await gate.wait()
        return "made"

    first = asyncio.create_task(line.run(slow, None, 5))
    await asyncio.sleep(0)
    with pytest.raises(MediaBusyError):
        await line.run(lambda: asyncio.sleep(0), 0.05, 5)
    gate.set()
    assert await first == "made"
    assert line.has_room


async def test_a_failing_step_passes_the_job_to_the_next(servers):
    bad = servers(lambda *a: (500, {"error": "boom"}))
    good = servers(lambda *a: MP3)
    steps = [
        step(info(OPENAI, bad.url + "/v1", name="bad"), "a"),
        step(info(OPENAI, good.url + "/v1", name="good"), "b"),
    ]
    outcome = await MediaDesk().produce(MediaJob(route(SPEECH, steps), {"text": "hi"}, 1))
    assert outcome.answered_by == "good:b"
    assert outcome.requests == 2
    [(key, reason)] = outcome.failures
    assert key == "bad:a" and reason.startswith("HTTP 500")


async def test_a_step_past_its_daily_limit_is_skipped(servers):
    good = servers(lambda *a: MP3)
    google = step(info(GOOGLE, api_key="k"), "gemini-tts", requests_per_day=100)
    own = step(info(OPENAI, good.url + "/v1", name="own"), "b", requests_per_day=50)
    sent = []

    async def on_request(key):
        sent.append(key)

    used = {"gemini-tts": 95, "own:b": 3}
    outcome = await MediaDesk().produce(
        MediaJob(route(SPEECH, [google, own]), {"text": "hi"}, 1),
        on_request=on_request,
        used=lambda key: used.get(key, 0),
        daily_stop_percent=95,
    )
    assert outcome.failures == [("gemini-tts", "daily limit")]
    assert outcome.answered_by == "own:b"
    assert sent == []


async def test_the_gpu_is_freed_around_a_comfyui_job(servers, monkeypatch):
    monkeypatch.setattr(media_mod, "COMFY_POLL_SECONDS", 0.01)
    ollama = servers(lambda *a: {})
    server = servers(comfy(SAVED))
    chat = info(OPENAI, f"http://localhost:{ollama.port}/v1", name="local")
    far = info(OPENAI, "https://gateway.example.com/v1", name="far")
    workflow = discover.image_workflow("sd15.safetensors")
    job = MediaJob(route(steps=[step(info(COMFYUI, server.url), workflow=workflow)], free_gpu=True), {"prompt": "x"}, 1)
    outcome = await MediaDesk().produce(job, chat_models=[(chat, ["local:gemma4:e4b"]), (far, ["far:x"])])
    assert outcome.file is not None
    assert [(m, p, b) for m, p, _, b, _ in ollama.requests] == [
        ("POST", "/api/generate", {"model": "gemma4:e4b", "keep_alive": 0})
    ]
    assert ("POST", "/free") in [(m, p) for m, p, *_ in server.requests]


async def test_unloading_leaves_other_machines_alone(servers):
    ollama = servers(lambda *a: {})
    chat = info(OPENAI, f"http://localhost:{ollama.port}/v1", name="local")
    await unload_chat_models([(chat, ["local:gemma4:e4b"])], info(COMFYUI, "http://192.168.1.50:8188"))
    assert ollama.requests == []


# ---------------- tools ----------------


def test_the_media_tools_are_offered_by_kind():
    decls, allowed = build_tools(False, False, media=(IMAGE, SPEECH))
    names = [d.name for d in decls]
    assert "make_image" in names and "say_aloud" in names and "make_song" not in names
    assert {"make_image", "say_aloud"} <= allowed
    assert "make_image" in choose_tools("draw me a cat please", names)
    assert "say_aloud" not in choose_tools("draw me a cat please", names)


async def test_lookup_planning_never_takes_the_media_tools_away():
    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))

    async def plan(**kwargs):
        return Plan(tools=False, reason="nothing to look up")

    async def on_media(kind, args):
        return {"started": True}

    await run_chat(
        api_key="k",
        models=["primary"],
        system_prompt="s",
        history=[types.UserContent(parts=[types.Part.from_text(text="alice: hi")])],
        discord_id=1,
        decider=SimpleNamespace(plan=plan),
        media=(IMAGE,),
        on_media=on_media,
    )
    config = gemini.requests[0][2]
    assert [d.name for t in config.tools for d in t.function_declarations or []] == ["make_image"]


# ---------------- in the cog ----------------


async def media_cog(url, capability=IMAGE, kind=OPENAI, settings=None, **route_fields):
    cog = await make_cog()
    provider = await Provider.objects.acreate(name="art", kind=kind, base_url=url)
    media = await Route.objects.aget(capability=capability)
    media.enabled = True
    for name, value in route_fields.items():
        setattr(media, name, value)
    await media.asave()
    await Step.objects.acreate(route=media, provider=provider, model="sd", settings=settings or {})
    return cog


def draws(prompt="a cat in a hat", text="Here it comes!"):
    def script(model, contents, config, n):
        if n == 1:
            return FakeResponse(calls=[call("make_image", prompt=prompt)])
        return FakeResponse(text=text)

    return install_gemini(script)


def declared(config) -> list[str]:
    return [d.name for t in config.tools or [] for d in t.function_declarations or []]


async def turns():
    return [t async for t in Turn.objects.order_by("created_at", "pk")]


async def made(cog):
    await asyncio.gather(*list(cog.media.tasks))


async def test_a_picture_asked_for_in_chat_follows_the_reply(servers):
    server = servers(lambda *a: {"data": [{"b64_json": b64(PNG)}]})
    cog = await media_cog(server.url + "/v1")
    gemini = draws()
    channel = FakeChannel()
    await say(cog, ALICE, "draw me a cat", channel=channel)
    await made(cog)

    assert "make_image" in declared(gemini.requests[0][2])
    answered = gemini.requests[1][1][-1].parts[0].function_response.response
    assert answered["started"] is True
    assert channel.texts == ["Here it comes!", WORKING_MESSAGE]
    [edit] = channel.messages[1].edits
    assert edit["content"] is None and edit["attachments"][0].filename == "image.png"
    assert server.requests[0][3]["prompt"] == "a cat in a hat"

    chat, image = await turns()
    assert (chat.capability, chat.outcome) == ("chat", "done")
    assert (image.capability, image.outcome, image.answered_by, image.author_id, image.way_in) == (
        "image", "done", "art:sd", ALICE.id, "mention"
    )
    assert image.media == [{"file": "image.png", "bytes": len(PNG)}]
    # A reply to the file is a reply to the AI, but the reply above it stays the channel's latest.
    assert cog._is_ours(channel.messages[1])
    assert cog._last_sent[channel.id] == channel.messages[0].id
    cog.cog_unload()


async def test_without_the_working_message_the_file_comes_on_its_own(servers):
    server = servers(lambda *a: {"data": [{"b64_json": b64(PNG)}]})
    cog = await media_cog(server.url + "/v1", working_message=False)
    draws()
    channel = FakeChannel()
    await say(cog, ALICE, "draw me a cat", channel=channel)
    await made(cog)
    assert channel.texts == ["Here it comes!", None]
    assert channel.sent[1][1]["file"].filename == "image.png"
    cog.cog_unload()


async def test_a_failed_picture_says_so_and_is_recorded(servers):
    server = servers(lambda *a: (500, {"error": "no GPU"}))
    cog = await media_cog(server.url + "/v1")
    draws()
    channel = FakeChannel()
    await say(cog, ALICE, "draw me a cat", channel=channel)
    await made(cog)
    assert channel.messages[1].edits == [{"content": FAIL_MESSAGE}]
    _, image = await turns()
    assert (image.outcome, image.answered_by, image.media) == ("failed", "", [])
    assert image.failures[0][0] == "art:sd" and "500" in image.failures[0][1]
    cog.cog_unload()


async def test_a_route_for_moderators_is_offered_only_to_them(servers):
    server = servers(lambda *a: {"data": [{"b64_json": b64(PNG)}]})
    cog = await media_cog(server.url + "/v1", who=Route.Who.MANAGE_MESSAGES)

    class ModChannel(FakeChannel):
        def permissions_for(self, member):
            return SimpleNamespace(manage_messages=member.id == ALICE.id)

    gemini = install_gemini(lambda *a: FakeResponse(text="ok"))
    await say(cog, BOB, "draw me a cat", channel=ModChannel())
    await say(cog, ALICE, "draw me a cat", channel=ModChannel())
    await say(cog, ALICE, "draw me a cat", channel=ModChannel(), guild=False)
    assert ["make_image" in declared(config) for _, _, config in gemini.requests] == [False, True, False]
    cog.cog_unload()


async def test_a_turn_that_fails_makes_nothing(servers):
    server = servers(lambda *a: {"data": [{"b64_json": b64(PNG)}]})
    cog = await media_cog(server.url + "/v1")

    def script(model, contents, config, n):
        if n == 1:
            return FakeResponse(calls=[call("make_image", prompt="a cat")])
        return api_error(500)

    install_gemini(script)
    channel = FakeChannel()
    await say(cog, ALICE, "draw me a cat", channel=channel)
    await made(cog)
    assert WORKING_MESSAGE not in channel.texts
    assert server.requests == []
    assert not +cog.media._pending
    assert [t.capability for t in await turns()] == ["chat"]
    cog.cog_unload()


async def test_a_picture_by_command(servers):
    server = servers(lambda *a: {"data": [{"b64_json": b64(PNG)}]})
    cog = await media_cog(server.url + "/v1")
    draws()
    interaction = FakeInteraction(BOB)
    await cog.chat.callback(cog, interaction, "draw a dog")
    await made(cog)
    followups = [entry["content"] for kind, entry in interaction.log if kind == "followup"]
    assert followups == ["Here it comes!", WORKING_MESSAGE]
    _, image = await turns()
    assert (image.outcome, image.way_in, image.author_id) == ("done", "command", BOB.id)
    cog.cog_unload()


# ---------------- Find ----------------


def object_info(checkpoints, new_format=False, extra=()):
    nodes = set(discover._SD_NODES) | set(discover._ACE_NODES) | set(extra)
    info = {node: {"input": {"required": {}}} for node in nodes}
    choices = ["COMBO", {"options": checkpoints}] if new_format else [checkpoints]
    info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"] = choices
    return info


def test_comfyui_offers_a_picture_and_a_song_step():
    info = object_info(["v1-5-pruned-emaonly.safetensors", "ace_step_v1_3.5b.safetensors"], extra=("SaveAudioMP3",))
    image, song = discover.comfyui_suggestions("http://host.docker.internal:8188", info)
    assert (image.capability, image.step.model) == (IMAGE, "v1-5-pruned-emaonly.safetensors")
    assert image.step.settings["size"] == "512x512"
    assert image.step.settings["workflow"]["4"]["inputs"]["ckpt_name"] == "v1-5-pruned-emaonly.safetensors"
    assert (song.capability, song.step.model) == (SONG, "ace_step_v1_3.5b.safetensors")
    assert song.step.settings["workflow"]["8"]["class_type"] == "SaveAudioMP3"
    assert image.provider.kind == COMFYUI and image.provider.timeout_seconds == 300


def test_comfyui_reads_the_newer_choice_format_and_needs_the_nodes():
    [image] = discover.comfyui_suggestions("http://x:8188", object_info(["sdxl_base.safetensors"], new_format=True))
    assert image.step.settings["size"] == "1024x1024"
    bare = object_info(["sdxl_base.safetensors"])
    del bare["KSampler"]
    assert discover.comfyui_suggestions("http://x:8188", bare) == []


async def test_find_looks_at_typed_addresses(servers):
    comfy_server = servers(
        lambda m, path, *r: object_info(["sd15.safetensors"]) if path == "/object_info" else (404, {})
    )
    voices = {"voices": ["am_adam", "af_heart"]}
    kokoro = servers(lambda m, path, *r: voices if path == "/v1/audio/voices" else (404, {}))
    result = await discover.find_media(hosts=(), also=(comfy_server.url, kokoro.url + "/v1"))
    kinds = [(s.capability, s.provider.kind, s.provider.base_url) for s in result.suggestions]
    assert kinds == [(IMAGE, COMFYUI, comfy_server.url), (SPEECH, OPENAI, kokoro.url + "/v1")]
    assert result.suggestions[1].step.settings["voice"] == "af_heart"


async def test_one_click_adds_the_step_and_turns_the_route_on():
    await make_cog()
    [suggestion] = discover.comfyui_suggestions("http://host.docker.internal:8188", object_info(["sd15.safetensors"]))
    add = sync_to_async(discover.add_suggestion)
    first = await add(suggestion, Provider=Provider, Route=Route, Step=Step)
    second = await add(suggestion, Provider=Provider, Route=Route, Step=Step)
    assert (first.position, second.position) == (0, 1)
    assert first.provider_id == second.provider_id
    image = await Route.objects.aget(capability=IMAGE)
    assert image.enabled
    routes = await media_mod.load_media_routes()
    assert [s.usage_key for s in routes[IMAGE].steps] == ["comfyui:sd15.safetensors"] * 2
