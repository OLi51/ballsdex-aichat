"""2.0.0: the admin page (page.py, admin.py, templates/admin/aichat/settings.html) and the checks behind it."""

import asyncio
import json

import pytest
from django import forms
from django.contrib.auth.models import User
from django.test import Client
from django.urls import reverse
from fakes import make_cog

from aichat import admin as aichat_admin
from aichat import checks, discover, overrides, presets
from aichat import page as pages
from aichat.models import AIChatSettings, ChatMessage, DailyUsage, Fact, Provider, Route, Status, Step, Turn

KEY = "AIza-0123456789-wxyz"


def url(what: str, *args) -> str:
    return reverse(f"admin:aichat_aichatsettings_{what}", args=args)


def reset():
    for model in (ChatMessage, DailyUsage, AIChatSettings, Step, Route, Provider, Fact, Turn, Status):
        model.objects.all().delete()
    pages.ensure_routes()


@pytest.fixture
def owner():
    reset()
    user = User.objects.filter(username="owner").first() or User.objects.create_superuser("owner", "", "pw")
    client = Client()
    client.force_login(user)
    return client


def google(key=KEY) -> Provider:
    return Provider.objects.create(name="google", kind=presets.GOOGLE, api_key=key)


def chat() -> Route:
    return Route.objects.get(capability=presets.CHAT)


def form_data(page: pages.Page) -> dict:
    """What a browser sends for the page as it is shown, untouched."""
    data = {}

    def add(form):
        for box in form:
            value = box.value()
            if box.field.show_hidden_initial:  # a field whose default is callable, such as JSON's dict
                data[f"initial-{box.html_name}"] = str(box.field.prepare_value(box.initial))
            if isinstance(box.field.widget, forms.CheckboxInput):
                if value:
                    data[box.html_name] = "on"
                continue
            data[box.html_name] = "" if value is None else str(value)

    for part in page.parts():
        if hasattr(part, "management_form"):
            add(part.management_form)
            for form in part:
                add(form)
        else:
            add(part)
    return data


def shown(client) -> pages.Page:
    return pages.Page(AIChatSettings.objects.first() or AIChatSettings())


def save(client, data: dict):
    return client.post(url("changelist"), data)


# ---------------- the page ----------------


def test_the_page_shows_setup_until_something_works(owner):
    response = owner.get(url("changelist"))
    assert response.status_code == 200
    html = response.content.decode()
    assert '<button type="button" data-tab="setup">' in html
    assert '<button type="button" data-tab="overview" hidden>' in html
    assert "INVALID{" not in html.split('<div id="aichat"', 1)[1]

    google()
    pages.fill_route(chat(), presets.GEMMA)
    html = owner.get(url("changelist")).content.decode()
    assert '<button type="button" data-tab="setup" hidden>' in html
    assert '<button type="button" data-tab="overview">' in html
    assert "INVALID{" not in html.split('<div id="aichat"', 1)[1]


def test_a_saved_key_is_never_shown_and_an_untouched_save_changes_nothing(owner):
    google()
    pages.fill_route(chat(), presets.GEMMA)
    html = owner.get(url("changelist")).content.decode()
    assert "0123456789" not in html and "ending wxyz" in html

    before = list(chat().steps.values_list("model", "requests_per_minute", "settings"))
    response = save(owner, form_data(shown(owner)) | {"tab": "routing"})
    assert response.status_code == 302 and response["Location"].endswith("#routing")
    assert Provider.objects.get(name="google").api_key == KEY
    assert chat().preset == presets.GEMMA
    assert list(chat().steps.values_list("model", "requests_per_minute", "settings")) == before
    assert AIChatSettings.objects.get().overrides == {}


def test_a_typed_key_replaces_the_saved_one_and_remove_clears_it(owner):
    provider = google()
    data = form_data(shown(owner))
    ids = [k for k, v in data.items() if k.startswith("p-") and k.endswith("-id") and v == str(provider.pk)]
    prefix = ids[0][: -len("-id")]
    save(owner, data | {f"{prefix}-api_key": "AIza-new-key-9999"})
    assert Provider.objects.get(pk=provider.pk).api_key == "AIza-new-key-9999"

    save(owner, form_data(shown(owner)) | {f"{prefix}-remove_key": "on"})
    assert Provider.objects.get(pk=provider.pk).api_key == ""

    save(owner, form_data(shown(owner)) | {f"{prefix}-api_key": "env:GEMINI_API_KEY"})
    html = owner.get(url("changelist")).content.decode()
    assert 'value="env:GEMINI_API_KEY"' in html  # a reference isn't a secret


def test_editing_a_step_makes_the_route_custom_and_picking_a_preset_fills_it(owner):
    google()
    pages.fill_route(chat(), presets.GEMMA)
    save(owner, form_data(shown(owner)) | {"steps-chat-0-requests_per_minute": "10"})
    assert chat().preset == presets.CUSTOM
    assert chat().steps.order_by("position").first().requests_per_minute == 10

    save(owner, form_data(shown(owner)) | {"r-chat-preset": presets.GEMINI})
    route = chat()
    assert route.preset == presets.GEMINI
    assert list(route.steps.order_by("position").values_list("model", flat=True)) == list(presets.GEMINI_MODELS)


def test_step_settings_are_typed_and_the_rest_kept_as_json(owner):
    google()
    pages.fill_route(chat(), presets.GEMMA)
    data = form_data(shown(owner))
    assert json.loads(data["steps-chat-0-s_more"] or "{}") == {}
    assert data["steps-chat-0-s_request_token_cap"] == "12000"
    save(owner, data | {
        "steps-chat-0-s_temperature": "0.7",
        "steps-chat-0-s_stop": "END\r\nSTOP",
        "steps-chat-0-s_thinking": "low",
        "steps-chat-0-s_more": '{"extra": {"min_p": 0.05}}',
    })
    step = chat().steps.order_by("position").first()
    assert step.settings == {
        "temperature": 0.7,
        "stop": ["END", "STOP"],
        "thinking": "low",
        "request_token_cap": 12000,
        "request_timeout": 45,
        "extra": {"min_p": 0.05},
    }

    response = save(owner, form_data(shown(owner)) | {"steps-chat-0-s_more": "{nope"})
    assert response.status_code == 200 and "Not saved: see Routing" in response.content.decode()
    assert chat().steps.order_by("position").first().settings["extra"] == {"min_p": 0.05}


def test_advanced_keeps_only_what_differs_from_the_default(owner):
    save(owner, form_data(shown(owner)) | {"a-reply_share_percent": "30", "s-personality": "One.\r\nTwo."})
    config = AIChatSettings.objects.get()
    assert config.overrides == {"reply_share_percent": 30}
    assert config.personality == "One.\nTwo."
    html = owner.get(url("changelist")).content.decode()
    assert "1 changed" in html

    save(owner, form_data(shown(owner)) | {"a-reply_share_percent": "25"})
    assert AIChatSettings.objects.get().overrides == {}

    response = save(owner, form_data(shown(owner)) | {"a-thinking_levels": "{not json", "s-max_history": "3"})
    assert response.status_code == 200 and "Not saved: see Advanced" in response.content.decode()
    assert AIChatSettings.objects.get().max_history != 3


def test_an_untouched_text_item_with_several_lines_stays_unchanged(owner):
    data = form_data(shown(owner))
    multiline = [name for name, knob in overrides.KNOBS.items() if "\n" in str(knob.default)]
    assert multiline, "a built-in text with several lines is needed for this test"
    # Browsers send \r\n.
    save(owner, data | {f"a-{name}": data[f"a-{name}"].replace("\n", "\r\n") for name in multiline})
    assert AIChatSettings.objects.get().overrides == {}


def test_facts_are_items_on_the_conversation_tab(owner):
    save(owner, form_data(shown(owner)) | {"f-0-title": "Rules", "f-0-text": "Be kind.", "f-0-mode": "asked"})
    fact = Fact.objects.get()
    assert (fact.title, fact.text, fact.mode) == ("Rules", "Be kind.", "asked")
    assert "Facts marked When asked: 1" in owner.get(url("changelist")).content.decode()


# ---------------- Check, setup, presets ----------------


def _ollama(models=("gemma4:e4b",), context=4096, prompt_tokens=None):
    def script(method, path, query, body, headers):
        if path == "/v1/models":
            return {"data": [{"id": m} for m in models]}
        if path == "/api/ps":
            return {"models": [{"name": models[0], "context_length": context}]}
        if path == "/v1/chat/completions":
            return {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": prompt_tokens}}
        return 404, {}

    return script


def test_check_lists_the_models_and_reads_the_context(owner, servers):
    server = servers(_ollama())
    provider = Provider.objects.create(name="ollama", kind=presets.OPENAI, base_url=f"{server.url}/v1",
                                       context_tokens=8192)
    answer = owner.post(url("check", provider.pk)).json()
    assert answer["ok"] and answer["models"] == ["gemma4:e4b"] and answer["context"] == 4096
    assert any("OLLAMA_CONTEXT_LENGTH" in note for note in answer["notes"])
    provider.refresh_from_db()
    assert checks.loads(provider.check_result).models == ["gemma4:e4b"] and provider.checked_at

    assert owner.get(url("live")).json() == {"ollama": ["gemma4:e4b"]}


def test_the_context_test_sees_a_cut(owner, servers):
    server = servers(_ollama(prompt_tokens=900))
    provider = Provider.objects.create(name="ollama", kind=presets.OPENAI, base_url=f"{server.url}/v1",
                                       context_tokens=8192)
    answer = owner.post(url("context", provider.pk), {"model": "gemma4:e4b"}).json()
    assert not answer["ok"] and answer["summary"].startswith("Cut:")
    sent = server.requests[-1][3]
    assert sent["max_tokens"] == 1 and len(sent["messages"][0]["content"]) > 8192 * 0.8 * 3

    server.script = _ollama(prompt_tokens=6600)
    assert owner.post(url("context", provider.pk), {"model": "gemma4:e4b"}).json()["ok"]


def test_a_check_that_cant_reach_the_server_says_so(owner):
    provider = Provider.objects.create(name="ollama", kind=presets.OPENAI, base_url="http://127.0.0.1:9/v1")
    answer = owner.post(url("check", provider.pk)).json()
    assert not answer["ok"] and "Couldn't reach" in answer["summary"]
    assert owner.get(url("check", provider.pk)).status_code == 405


def test_setup_keeps_a_server_or_a_key_only_when_it_answers(owner, servers, monkeypatch):
    server = servers(_ollama())
    response = owner.post(url("setup_local"), {"address": server.url})
    assert response.status_code == 302 and response["Location"].endswith("#setup")
    provider = Provider.objects.get(kind=presets.OPENAI)
    assert provider.base_url == f"{server.url}/v1" and provider.name == "local" and provider.warm_up

    owner.post(url("setup_local"), {"address": "127.0.0.1:9"})
    assert Provider.objects.filter(kind=presets.OPENAI).count() == 1

    def refused(key):
        raise RuntimeError("API key not valid")

    monkeypatch.setattr(checks, "google_models", refused)
    owner.post(url("setup_google"), {"key": "bad"})
    assert not Provider.objects.filter(kind=presets.GOOGLE).exists()

    monkeypatch.setattr(checks, "google_models", lambda key: ["gemini-3.5-flash-lite", "imagen-4.0-generate-001"])
    owner.post(url("setup_google"), {"key": KEY})
    assert Provider.objects.get(kind=presets.GOOGLE).api_key == KEY
    # Something works now: the other tabs show.
    assert '<button type="button" data-tab="setup" hidden>' in owner.get(url("changelist")).content.decode()


def test_presets_fill_a_route_from_the_providers_there_are(owner, servers, monkeypatch):
    answer = owner.post(url("preset", "chat"), {"preset": presets.GEMMA}).json()
    assert "needs a Google provider" in answer["message"] and not chat().steps.exists()

    google()
    owner.post(url("preset", "chat"), {"preset": presets.GEMMA})
    steps = list(chat().steps.order_by("position"))
    assert [s.model for s in steps] == list(presets.GEMMA_MODELS)
    assert (steps[0].requests_per_minute, steps[0].tokens_per_minute, steps[0].requests_per_day) == (30, 16_000, 14_400)

    server = servers(_ollama())
    local = Provider.objects.create(name="ollama", kind=presets.OPENAI, base_url=f"{server.url}/v1")
    owner.post(url("check", local.pk))
    owner.post(url("preset", "chat"), {"preset": presets.CLOUD_FIRST})
    assert [s.model for s in chat().steps.order_by("position")] == [*presets.GEMINI_MODELS, "gemma4:e4b"]

    # Media: Cloud first takes a Google model from the last check, when there is one.
    image = Route.objects.get(capability=presets.IMAGE)
    answer = owner.post(url("preset", "image"), {"preset": presets.CLOUD_FIRST}).json()
    assert "Check google first" in answer["message"]
    monkeypatch.setattr(checks, "google_models", lambda key: ["gemini-3.5-flash-lite", "imagen-4.0-generate-001"])
    owner.post(url("check", Provider.objects.get(name="google").pk))
    owner.post(url("preset", "image"), {"preset": presets.CLOUD_FIRST})
    assert list(image.steps.values_list("model", flat=True)) == ["imagen-4.0-generate-001"]
    assert owner.post(url("preset", "image"), {"preset": "nope"}).status_code == 400


def _comfyui(method, path, query, body, headers):
    if path == "/object_info":
        info = {node: {"input": {"required": {}}} for node in discover._SD_NODES}
        info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"] = [["dreamshaper_8.safetensors"]]
        return info
    return 404, {}


def test_find_offers_what_runs_here_and_add_makes_the_step(owner, servers, monkeypatch):
    monkeypatch.setattr(aichat_admin, "FIND_HOSTS", ())
    server = servers(_comfyui)
    found = owner.post(url("find"), {"address": server.url}).json()
    [offer] = found["suggestions"]
    assert (offer["capability"], offer["model"]) == ("image", "dreamshaper_8.safetensors")

    assert owner.post(url("add"), {"token": offer["token"] + "x"}).status_code == 400
    assert owner.post(url("add"), {"token": offer["token"]}).json()["ok"]
    image = Route.objects.get(capability=presets.IMAGE)
    step = image.steps.get()
    assert image.enabled and step.provider.kind == presets.COMFYUI and step.settings["workflow"]

    nothing = owner.post(url("find"), {"address": "http://127.0.0.1:9"}).json()
    assert nothing["suggestions"] == [] and nothing["looked"]


# ---------------- export, import ----------------


def test_export_leaves_keys_out_and_import_puts_everything_back(owner):
    google()
    pages.fill_route(chat(), presets.GEMMA)
    Fact.objects.create(title="Rules", text="Be kind.")
    save(owner, form_data(shown(owner)) | {"a-reply_share_percent": "30"})
    exported = owner.get(url("export"))
    assert exported["Content-Disposition"].startswith("attachment;")
    assert KEY not in exported.content.decode()
    data = json.loads(exported.content)
    assert data["providers"][0]["has_key"] and data["settings"]["overrides"] == {"reply_share_percent": 30}

    Fact.objects.all().delete()
    chat().steps.all().delete()
    AIChatSettings.objects.update(overrides={}, personality="Changed.")
    response = owner.post(url("import"), {"text": json.dumps(data)})
    assert response.status_code == 302
    assert Fact.objects.get().title == "Rules"
    assert [s.model for s in chat().steps.order_by("position")] == list(presets.GEMMA_MODELS)
    config = AIChatSettings.objects.get()
    assert config.overrides == {"reply_share_percent": 30} and config.personality != "Changed."
    assert Provider.objects.get(name="google").api_key == KEY

    # Anything wrong, and nothing changes.
    data["routes"][0]["steps"][0]["provider"] = "missing"
    data["facts"] = []
    owner.post(url("import"), {"text": json.dumps(data)})
    assert Fact.objects.count() == 1 and chat().steps.count() == 2
    owner.post(url("import"), {"text": "not json"})
    assert Fact.objects.count() == 1


# ---------------- Overview ----------------


def test_the_overview_shows_turns_the_ways_in_and_what_is_set_aside(owner):
    google()
    pages.fill_route(chat(), presets.GEMMA)
    AIChatSettings.objects.create(enabled=True)
    Turn.objects.create(way_in="reply", outcome=Turn.Outcome.DONE, answered_by="gemma-4-31b-it",
                        failures=[["gemma-4-26b-a4b-it", "503"]], requests=2, lookups=["my_collection"])
    Status.objects.create(name="discord", value={"chat_command": "synced", "dm": "received"})
    Status.objects.create(name="aside", value={"gemma-4-26b-a4b-it": "2999-01-01T00:00:00+00:00"})
    html = owner.get(url("changelist")).content.decode()
    assert "synced" in html and "received" in html
    assert "gemma-4-26b-a4b-it: 503" in html and "my_collection" in html
    assert "gemma-4-26b-a4b-it until 2999-01-01" in html
    assert "Chat: on" in html


def test_someone_without_the_change_permission_can_only_look(owner):
    user = User.objects.filter(username="viewer").first() or User.objects.create_user("viewer", "", "pw", is_staff=True)
    client = Client()
    client.force_login(user)
    assert client.get(url("changelist")).status_code == 403
    provider = google()
    assert client.post(url("check", provider.pk)).status_code == 403


# ---------------- what the bot reports ----------------


async def test_the_bot_reports_dms_and_models_set_aside():
    from asgiref.sync import sync_to_async

    await Status.objects.all().adelete()
    cog = await make_cog()
    cog.dm_status = "received"
    for _ in range(200):
        row = await Status.objects.filter(name="discord").afirst()
        if row and row.value.get("dm") == "received":
            break
        await asyncio.sleep(0.01)
    assert row and row.value["dm"] == "received"

    cog.queue("google").limiters.get("primary").set_aside(60)
    config = await AIChatSettings.objects.aget()
    await cog._write_turn(config, capability="chat")
    aside = await Status.objects.aget(name="aside")
    assert list(aside.value) == ["primary"]
    html_rows = await sync_to_async(pages.overview)(config)
    assert html_rows["providers"][0].aside[0][0] == "primary"
    cog.queue("google").stop()


def test_the_page_shows_the_packages_own_version():
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert pages.VERSION == project["project"]["version"]
