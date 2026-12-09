"""
The admin page (2.0.0): every setting on one page, in tabs. This module holds its forms and what it
shows; admin.py has the views, and templates/admin/aichat/settings.html is the page itself.

Tabs: Setup (until something works), Overview, Providers, Routing, Conversation, Lookups, Limits,
Advanced. One Save sends them all. Check, Find, Reset to preset, export and import are buttons of
their own.

No discord or google-genai imports at module level: the admin panel's process loads this.
"""

import datetime
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from django import forms
from django.core.exceptions import ValidationError
from django.db import models as db_models
from django.db import transaction
from django.forms import inlineformset_factory, modelformset_factory

from . import checks, overrides, presets
from .addresses import is_own_server
from .models import AIChatSettings, DailyUsage, Fact, Provider, Route, Status, Step, Turn

VERSION = "2.1.0"
TURNS_SHOWN = 50

try:
    from zoneinfo import ZoneInfo

    _QUOTA_TZ: datetime.tzinfo = ZoneInfo("America/Los_Angeles")
except Exception:  # pragma: no cover - depends on the image having tzdata
    _QUOTA_TZ = datetime.timezone(datetime.timedelta(hours=-8))


def quota_day() -> datetime.date:
    """Today where Google's daily quotas roll over, as Daily usage counts it."""
    return datetime.datetime.now(_QUOTA_TZ).date()


# ---------------- text boxes ----------------


class Text(forms.CharField):
    """A text box whose line ends are read as \\n: browsers send \\r\\n, which would count as a change."""

    def to_python(self, value):
        value = super().to_python(value)
        return value.replace("\r\n", "\n") if isinstance(value, str) else value


def _formfield(db_field, **kwargs):
    if isinstance(db_field, db_models.TextField):
        kwargs.setdefault("form_class", Text)
    return db_field.formfield(**kwargs)


# ---------------- Conversation, Lookups, Limits ----------------

CONVERSATION = (
    "personality",
    "max_history",
    "history_tokens",
    "reply_length",
    "answer_mentions",
    "answer_replies",
    "dm_mode",
    "allowed_channel_ids",
)
LOOKUPS = (
    "allow_commands_lookup",
    "allow_stats_lookup",
    "allow_artwork",
    "allow_special_events",
    "allow_web_search",
    "decide_lookups",
    "decide_threshold",
    "small_context",
    "tool_rounds",
    "rows_default",
    "rows_max",
)
LIMITS = (
    "user_cooldown_seconds",
    "max_wait_seconds",
    "daily_request_budget",
    "backoff_minutes",
    "headroom_percent",
    "daily_stop_percent",
)

SETTINGS_LABELS = {
    "enabled": "On",
    "personality": "Personality",
    "max_history": "History kept per channel, messages",
    "history_tokens": "History sent, tokens",
    "reply_length": "Reply length",
    "answer_mentions": "Answer mentions",
    "answer_replies": "Answer replies to its messages",
    "dm_mode": "DMs",
    "allowed_channel_ids": "Allowed server channels",
    "allow_commands_lookup": "Bot commands",
    "allow_stats_lookup": "Stats and search (global)",
    "allow_artwork": "Artwork (global)",
    "allow_special_events": "Special events (global)",
    "allow_web_search": "Web search (Google only)",
    "decide_lookups": "Lookup planning",
    "decide_threshold": "Planning threshold",
    "small_context": "Small-context mode",
    "tool_rounds": "Lookup rounds",
    "rows_default": "Rows per lookup",
    "rows_max": "Most rows per lookup",
    "user_cooldown_seconds": "Cooldown per person, seconds",
    "max_wait_seconds": "Longest wait in line for chat, seconds",
    "daily_request_budget": "Chat requests per day, all models",
    "backoff_minutes": "Back-off after server errors, minutes",
    "headroom_percent": "Headroom below Google's per-minute limits, %",
    "daily_stop_percent": "Daily stop, % of a Google step's requests a day",
}


class SettingsForm(forms.ModelForm):
    class Meta:
        model = AIChatSettings
        fields = ("enabled",) + CONVERSATION + LOOKUPS + LIMITS
        labels = SETTINGS_LABELS
        formfield_callback = _formfield
        widgets = {
            # The top bar sits above every tab, outside the form it belongs to.
            "enabled": forms.CheckboxInput(attrs={"form": "aichat-main"}),
            "personality": forms.Textarea(attrs={"rows": 8}),
            "allowed_channel_ids": forms.TextInput(attrs={"size": 70}),
        }

    def tab(self, names) -> list:
        return [self[name] for name in names]

    @property
    def conversation(self):
        return self.tab(CONVERSATION)

    @property
    def lookups(self):
        return self.tab(LOOKUPS)

    @property
    def limits(self):
        return self.tab(LIMITS)


# ---------------- Providers ----------------

PROVIDER_FIELDS = (
    "name",
    "kind",
    "base_url",
    "api_key",
    "headers",
    "timeout_seconds",
    "max_concurrent",
    "context_tokens",
    "warm_up",
    "keep_alive",
    "keep_alive_minutes",
    "http_method",
    "body_template",
    "result_path",
    "result_kind",
)
# Fields a provider row shows only for some kinds; the rest show for every kind.
PROVIDER_KINDS = {
    "base_url": (presets.OPENAI, presets.COMFYUI, presets.CUSTOM_HTTP),
    "headers": (presets.OPENAI, presets.COMFYUI, presets.CUSTOM_HTTP),
    "context_tokens": (presets.OPENAI,),
    "warm_up": (presets.OPENAI,),
    "keep_alive": (presets.OPENAI,),
    "keep_alive_minutes": (presets.OPENAI,),
    "http_method": (presets.CUSTOM_HTTP,),
    "body_template": (presets.CUSTOM_HTTP,),
    "result_path": (presets.CUSTOM_HTTP,),
    "result_kind": (presets.CUSTOM_HTTP,),
}
PROVIDER_LABELS = {
    "base_url": "Address",
    "api_key": "Key",
    "headers": "Extra headers (JSON)",
    "timeout_seconds": "Timeout, seconds",
    "max_concurrent": "At most at once",
    "context_tokens": "Context the server runs, tokens",
    "warm_up": "Warm up at start",
    "keep_alive": "Keep the model loaded",
    "keep_alive_minutes": "Minutes",
    "http_method": "Method",
    "body_template": "Body template",
    "result_path": "Where the file is",
    "result_kind": "Result",
}


def is_reference(value: str) -> bool:
    """A key given as where to read it (env:NAME, file:/path), which isn't itself a secret."""
    return value.strip().startswith(("env:", "file:"))


class ProviderForm(forms.ModelForm):
    """
    A provider. A key typed here is never sent back to the page: it shows as its last four
    characters, an empty box keeps it, and Remove the key clears it. An env: or file: reference
    isn't a secret, so it shows as it is.
    """

    remove_key = forms.BooleanField(required=False, label="Remove the key")

    class Meta:
        model = Provider
        fields = PROVIDER_FIELDS
        labels = PROVIDER_LABELS
        formfield_callback = _formfield
        widgets = {
            "base_url": forms.TextInput(attrs={"size": 50}),
            "headers": forms.Textarea(attrs={"rows": 2, "cols": 50}),
            "body_template": forms.Textarea(attrs={"rows": 4, "cols": 50}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        stored = self.instance.api_key if self.instance.pk else ""
        key = self.fields["api_key"]
        if is_reference(stored):
            key.widget = forms.TextInput(attrs={"size": 40, "autocomplete": "off"})
            self.initial["api_key"] = stored
        else:
            key.widget = forms.PasswordInput(render_value=False, attrs={"size": 40, "autocomplete": "new-password"})
            self.initial["api_key"] = ""
            if stored:
                key.widget.attrs["placeholder"] = f"Saved, ending {stored[-4:]}: empty keeps it"
        self.has_key = bool(stored)
        self.rows = [(self[name], " ".join(PROVIDER_KINDS.get(name, ()))) for name in PROVIDER_FIELDS]
        self.result = checks.loads(self.instance.check_result) if self.instance.pk else None

    def clean_name(self):
        name = self.cleaned_data["name"].strip()
        if not name or any(c in name for c in ": /") or name != name.lower():
            raise ValidationError("Lowercase, without spaces, colons or slashes, such as google or ollama.")
        return name

    def clean(self):
        data = super().clean()
        typed = (data.get("api_key") or "").strip()
        if data.get("remove_key"):
            data["api_key"] = ""
        elif not typed:
            data["api_key"] = self.instance.api_key if self.instance.pk else ""
        else:
            data["api_key"] = typed
        return data


ProviderFormSet = modelformset_factory(Provider, form=ProviderForm, extra=1, can_delete=True)


# ---------------- Routing ----------------

ROUTE_FIELDS = (
    "enabled",
    "preset",
    "pattern",
    "then_preset",
    "fail_message",
    "per_person_daily",
    "bot_daily",
    "cooldown_seconds",
    "max_wait_seconds",
    "who",
    "blocked_words",
    "free_gpu",
    "working_message",
)
CHAT_ONLY = ("then_preset",)
MEDIA_ONLY = (
    "enabled",
    "per_person_daily",
    "bot_daily",
    "cooldown_seconds",
    "max_wait_seconds",
    "who",
    "blocked_words",
    "free_gpu",
    "working_message",
)
MEDIA_PRESETS = (presets.LOCAL_ONLY, presets.CLOUD_FIRST, presets.CUSTOM)
MEDIA_PATTERNS = (presets.PRIORITY, presets.ROUND_ROBIN)
ROUTE_LABELS = {
    "enabled": "On",
    "then_preset": "When every step fails, then",
    "fail_message": "Message when it fails",
    "per_person_daily": "Per person per day",
    "bot_daily": "Whole bot per day",
    "cooldown_seconds": "Cooldown per person, seconds",
    "max_wait_seconds": "Longest wait in line, seconds",
    "who": "Who may use it",
    "blocked_words": "Blocked words",
    "free_gpu": "Free the GPU first",
    "working_message": "\"Working on it\" message",
}


class RouteForm(forms.ModelForm):
    class Meta:
        model = Route
        fields = ROUTE_FIELDS
        labels = ROUTE_LABELS
        formfield_callback = _formfield
        widgets = {
            "fail_message": forms.Textarea(attrs={"rows": 2, "cols": 60}),
            "blocked_words": forms.Textarea(attrs={"rows": 3, "cols": 40}),
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        chat = self.instance.capability == presets.CHAT
        for name in MEDIA_ONLY if chat else CHAT_ONLY:
            del self.fields[name]
        if chat:
            self.fields["then_preset"].choices = [("", "Nothing: say the message")] + list(Route.ThenPreset.choices)
        if not chat:
            self.fields["preset"].choices = [c for c in Route.Preset.choices if c[0] in MEDIA_PRESETS]
            self.fields["pattern"].choices = [c for c in Route.Pattern.choices if c[0] in MEDIA_PATTERNS]
            self.fields["fail_message"].help_text = "Empty: \"Couldn't make that right now\"."


THINKING = [
    ("", "Auto"),
    ("none", "As little as it allows"),
    ("minimal", "Minimal"),
    ("low", "Low"),
    ("medium", "Medium"),
    ("high", "High"),
]
SAFETY = [
    ("", "Google's default"),
    ("BLOCK_NONE", "Block none"),
    ("BLOCK_ONLY_HIGH", "Block only high"),
    ("BLOCK_MEDIUM_AND_ABOVE", "Block medium and above"),
    ("BLOCK_LOW_AND_ABOVE", "Block low and above"),
    ("OFF", "Off"),
]
LYRICS = [("", "Allowed"), ("false", "Not allowed")]
SIZE_RE = r"^\d{2,4}x\d{2,4}$"


def _json_box(label: str, help_text: str = "", rows: int = 4) -> Text:
    return Text(required=False, label=label, help_text=help_text, widget=forms.Textarea(attrs={"rows": rows}))


def setting_fields(capability: str) -> list[tuple[str, forms.Field]]:
    """A step's typed settings for one capability, by name, as fresh fields."""
    steps = ("steps", forms.IntegerField(required=False, min_value=1, max_value=200, label="Steps"))
    fmt = ("format", forms.CharField(required=False, label="File format", help_text="Such as png, mp3, flac."))
    longest = ("max_seconds", forms.IntegerField(required=False, min_value=1, max_value=600, label="Longest, seconds"))
    workflow = (
        "workflow",
        _json_box("ComfyUI workflow (JSON)", "API format, with {prompt} and the other placeholders. Empty: built in."),
    )
    if capability == presets.CHAT:
        return [
            ("temperature", forms.FloatField(required=False, min_value=0, max_value=2, label="Temperature")),
            ("top_p", forms.FloatField(required=False, min_value=0, max_value=1, label="Top-p")),
            (
                "max_output_tokens",
                forms.IntegerField(required=False, min_value=1, label="Output cap, tokens",
                                   help_text="Empty: the reply length's."),
            ),
            ("thinking", forms.ChoiceField(required=False, choices=THINKING, label="Thinking")),
            (
                "stop",
                Text(required=False, label="Stop sequences", help_text="One per line, at most 4.",
                     widget=forms.Textarea(attrs={"rows": 2})),
            ),
            ("safety", forms.ChoiceField(required=False, choices=SAFETY, label="Safety (Google)")),
            (
                "request_token_cap",
                forms.IntegerField(required=False, min_value=500, label="Request cap, tokens",
                                   help_text="The most one request may hold. Empty: what the model takes."),
            ),
            ("request_timeout", forms.IntegerField(required=False, min_value=5, label="Request timeout, seconds")),
        ]
    if capability == presets.IMAGE:
        return [
            ("size", forms.RegexField(SIZE_RE, required=False, label="Size", help_text="Such as 1024x1024.")),
            steps,
            ("negative", Text(required=False, label="Negative prompt", widget=forms.Textarea(attrs={"rows": 2}))),
            fmt,
            workflow,
        ]
    if capability == presets.SONG:
        return [
            longest,
            steps,
            ("lyrics", forms.ChoiceField(required=False, choices=LYRICS, label="Lyrics")),
            ("instrumental", forms.CharField(required=False, label="Lyrics when none are given",
                                             help_text="Such as [instrumental].")),
            fmt,
            workflow,
        ]
    return [
        ("voice", forms.CharField(required=False, label="Voice")),
        ("speed", forms.FloatField(required=False, min_value=0.25, max_value=4, label="Speed")),
        longest,
        fmt,
    ]


def _shown(key: str, value: Any) -> Any:
    """A stored step setting as its box shows it."""
    if key == "stop" and isinstance(value, list):
        return "\n".join(str(v) for v in value)
    if key == "workflow" and isinstance(value, (dict, list)):
        return json.dumps(value, indent=2)
    if key == "lyrics":
        return "false" if value is False or str(value).lower() in ("false", "0", "no", "off") else ""
    return value


class StepForm(forms.ModelForm):
    """A step: provider, model and limits in the row; its settings, typed by capability, open below."""

    class Meta:
        model = Step
        fields = ("position", "enabled", "provider", "model", "requests_per_minute", "tokens_per_minute",
                  "requests_per_day")
        labels = {"requests_per_minute": "RPM", "tokens_per_minute": "Input TPM", "requests_per_day": "RPD"}
        widgets = {
            "position": forms.NumberInput(attrs={"style": "width:4em"}),
            "model": forms.TextInput(attrs={"size": 26}),
            "requests_per_minute": forms.NumberInput(attrs={"style": "width:6em"}),
            "tokens_per_minute": forms.NumberInput(attrs={"style": "width:8em"}),
            "requests_per_day": forms.NumberInput(attrs={"style": "width:7em"}),
        }

    def __init__(self, *args, capability: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.capability = capability
        kinds = [k for k, can in presets.KIND_CAPABILITIES.items() if capability in can]
        self.fields["provider"].queryset = Provider.objects.filter(kind__in=kinds).order_by("name")
        self.fields["provider"].label_from_instance = lambda provider: provider.name
        stored = dict(self.instance.settings or {}) if self.instance.pk else {}
        self.setting_keys = []
        for key, box in setting_fields(capability):
            self.fields[f"s_{key}"] = box
            self.setting_keys.append(key)
            if key in stored:
                self.initial[f"s_{key}"] = _shown(key, stored.pop(key))
        self.fields["s_more"] = _json_box(
            "More settings (JSON)",
            "Anything else, by name. \"extra\": fields added to the request body as they are.",
            rows=3,
        )
        self.initial["s_more"] = json.dumps(stored, indent=2) if stored else ""

    @property
    def settings_boxes(self) -> list:
        return [self[f"s_{key}"] for key in self.setting_keys] + [self["s_more"]]

    def clean(self):
        data = super().clean()
        settings: dict[str, Any] = {}
        more = (data.get("s_more") or "").strip()
        if more:
            try:
                parsed = json.loads(more)
            except ValueError as e:
                self.add_error("s_more", f"Not JSON: {e}")
                parsed = {}
            if not isinstance(parsed, dict):
                self.add_error("s_more", 'An object, such as {"extra": {"min_p": 0.05}}.')
                parsed = {}
            settings.update(parsed)
        for key in self.setting_keys:
            value = data.get(f"s_{key}")
            if value in (None, ""):
                continue
            if key == "stop":
                lines = [line for line in value.split("\n") if line]
                value = lines[0] if len(lines) == 1 else lines[:4]
            elif key == "workflow":
                try:
                    value = json.loads(value)
                except ValueError as e:
                    self.add_error(f"s_{key}", f"Not JSON: {e}")
                    continue
                if not isinstance(value, dict):
                    self.add_error(f"s_{key}", "A ComfyUI workflow is an object of nodes.")
                    continue
            elif key == "lyrics":
                value = False
            settings[key] = value
        self.instance.settings = settings
        return data


StepFormSet = inlineformset_factory(Route, Step, form=StepForm, extra=1, can_delete=True)


# ---------------- Conversation: facts ----------------


class FactForm(forms.ModelForm):
    class Meta:
        model = Fact
        fields = ("position", "title", "text", "mode")
        formfield_callback = _formfield
        widgets = {
            "position": forms.NumberInput(attrs={"style": "width:4em"}),
            "title": forms.TextInput(attrs={"size": 24}),
            "text": forms.Textarea(attrs={"rows": 3, "cols": 70}),
        }


FactFormSet = modelformset_factory(Fact, form=FactForm, extra=1, can_delete=True)


# ---------------- Advanced ----------------


def _knob_text(knob: overrides.Knob, value: Any) -> Any:
    """An item's value as its box shows it."""
    if knob.kind == overrides.JSON:
        return json.dumps(value, indent=2)
    return value


def _knob_field(knob: overrides.Knob) -> forms.Field:
    common = dict(required=False, label=knob.label, help_text=knob.help)
    if knob.kind == overrides.BOOL:
        return forms.BooleanField(**common)
    if knob.kind == overrides.INT:
        return forms.IntegerField(**common, widget=forms.NumberInput(attrs={"style": "width:8em"}))
    if knob.kind == overrides.FLOAT:
        return forms.FloatField(**common, widget=forms.NumberInput(attrs={"style": "width:8em", "step": "any"}))
    if knob.kind == overrides.LINE:
        return Text(**common, strip=False, widget=forms.TextInput(attrs={"size": 80}))
    rows = 3 if knob.kind == overrides.TEXT else 6
    return Text(**common, strip=False, widget=forms.Textarea(attrs={"rows": rows, "cols": 90}))


@dataclass
class Item:
    box: Any
    knob: overrides.Knob
    changed: bool
    default: str


class AdvancedForm(forms.Form):
    """
    Every built-in number and text (overrides.KNOBS), showing its value now. A value equal to the
    default is left out of the overrides, so a later version's new default reaches it.
    """

    def __init__(self, *args, config: AIChatSettings, **kwargs):
        super().__init__(*args, **kwargs)
        stored = getattr(config, "overrides", None) or {}
        self.changed_names = set()
        for name, knob in overrides.KNOBS.items():
            box = _knob_field(knob)
            default = _knob_text(knob, knob.default)
            box.widget.attrs["data-default"] = json.dumps(default) if knob.kind == overrides.BOOL else default
            box.widget.attrs["data-knob"] = name
            self.fields[name] = box
            self.initial[name] = _knob_text(knob, overrides.get(config, name))
            if name in stored and overrides.get(config, name) != knob.default:
                self.changed_names.add(name)

    @property
    def groups(self) -> list[tuple[str, list[Item], int]]:
        """Each group's items, and how many of them are changed."""
        found: dict[str, list[Item]] = {group: [] for group in overrides.GROUPS}
        for name, knob in overrides.KNOBS.items():
            default = self.fields[name].widget.attrs["data-default"]
            found.setdefault(knob.group, []).append(Item(self[name], knob, name in self.changed_names, default))
        return [(group, items, sum(i.changed for i in items)) for group, items in found.items() if items]

    def clean(self):
        data = super().clean()
        self.values: dict[str, Any] = {}
        for name, knob in overrides.KNOBS.items():
            if name not in data:
                continue
            raw = data[name]
            if raw is None:  # an emptied number: back to its default
                raw = knob.default
            try:
                self.values[name] = overrides.read(name, raw)
            except overrides.Invalid as e:
                self.add_error(name, str(e))
        return data

    def overrides(self) -> dict[str, Any]:
        """The changed items only, by name."""
        return {name: value for name, value in self.values.items() if value != overrides.KNOBS[name].default}


# ---------------- the whole page ----------------


def ensure_routes() -> list[Route]:
    """The four routes, made if missing (the media ones off, with their guards)."""
    for capability in presets.CAPABILITIES:
        Route.objects.get_or_create(capability=capability, defaults=presets.MEDIA_GUARDS.get(capability, {}))
    order = {capability: n for n, capability in enumerate(presets.CAPABILITIES)}
    return sorted(Route.objects.filter(capability__in=presets.CAPABILITIES), key=lambda r: order[r.capability])


@dataclass
class RoutePanel:
    route: Route
    form: RouteForm
    steps: Any


class Page:
    """Every form on the page, bound to a POST or not."""

    def __init__(self, config: AIChatSettings, data=None):
        self.config = config
        self.settings = SettingsForm(data, instance=config, prefix="s")
        self.providers = ProviderFormSet(data, queryset=Provider.objects.order_by("name"), prefix="p")
        self.routes = [
            RoutePanel(
                route,
                RouteForm(data, instance=route, prefix=f"r-{route.capability}"),
                StepFormSet(
                    data,
                    instance=route,
                    prefix=f"steps-{route.capability}",
                    queryset=Step.objects.filter(route=route).select_related("provider").order_by("position", "pk"),
                    form_kwargs={"capability": route.capability},
                ),
            )
            for route in ensure_routes()
        ]
        self.facts = FactFormSet(data, queryset=Fact.objects.order_by("position", "pk"), prefix="f")
        self.advanced = AdvancedForm(data, config=config, prefix="a")

    def parts(self) -> list:
        found = [self.settings, self.providers, self.facts, self.advanced]
        for panel in self.routes:
            found += [panel.form, panel.steps]
        return found

    def is_valid(self) -> bool:
        return all([part.is_valid() for part in self.parts()])

    def errors_in(self) -> list[str]:
        """The tabs with something to fix, for the message at the top."""
        tabs = []
        if self.settings.errors:
            names = set(self.settings.errors)
            for tab, fields in (("Conversation", CONVERSATION), ("Lookups", LOOKUPS), ("Limits", LIMITS)):
                if names & set(fields):
                    tabs.append(tab)
        if not self.providers.is_valid():
            tabs.append("Providers")
        if any(not (p.form.is_valid() and p.steps.is_valid()) for p in self.routes):
            tabs.append("Routing")
        if not self.facts.is_valid():
            tabs.append("Conversation")
        if self.advanced.errors:
            tabs.append("Advanced")
        return list(dict.fromkeys(tabs))

    def save(self) -> list[str]:
        """Save everything; what else happened, such as a route refilled from its new preset."""
        notes: list[str] = []
        refill: list[Route] = []
        with transaction.atomic():
            config = self.settings.save(commit=False)
            config.overrides = self.advanced.overrides()
            config.save()
            # Steps before providers: a provider deleted here takes its steps with it.
            for panel in self.routes:
                route = panel.form.save()
                panel.steps.save()
                if "preset" in panel.form.changed_data and route.preset != presets.CUSTOM:
                    refill.append(route)
                elif panel.steps.has_changed() and route.preset != presets.CUSTOM:
                    route.preset = presets.CUSTOM
                    route.save(update_fields=("preset",))
                    notes.append(f"{route}: the steps were edited, so its preset is now Custom.")
                renumber(route)
            self.providers.save()
            self.facts.save()
            for route in refill:
                notes.append(fill_route(route))
        return notes


def renumber(route: Route):
    """Positions 0, 1, 2… in the order the steps are in."""
    for position, step in enumerate(route.steps.order_by("position", "pk")):
        if step.position != position:
            Step.objects.filter(pk=step.pk).update(position=position)


# ---------------- presets ----------------


def _local_model(provider: Provider) -> str:
    """The model a local provider answers chat with: its chat step's, else the first its check listed."""
    used = Step.objects.filter(provider=provider, route__capability=presets.CHAT).values_list("model", flat=True)
    if used.first():
        return used.first()
    result = checks.loads(provider.check_result)
    names = [m for m in (result.models if result else []) if "embed" not in m.lower()]
    return names[0] if names else ""


def _chat_preset(preset: str) -> tuple[list[presets.StepSpec], str]:
    google = Provider.objects.filter(kind=presets.GOOGLE).order_by("pk").first()
    local = Provider.objects.filter(kind=presets.OPENAI).order_by("pk").first()
    model = _local_model(local) if local else ""
    specs = presets.preset_steps(
        preset, google=google.name if google else None, local=local.name if local else None, local_model=model
    )
    if preset in (presets.GEMINI, presets.GEMMA, presets.CLOUD_FIRST) and not google:
        return [], "this preset needs a Google provider: add one on Providers, or paste a key on Setup."
    if preset == presets.LOCAL_ONLY and not specs:
        return [], "Local only needs an OpenAI-compatible provider with a model: Check it, so its models are known."
    return specs, ""


def _media_preset(route: Route) -> tuple[list[presets.StepSpec], str]:
    own = [
        presets.StepSpec(s.provider.name, s.model, s.requests_per_minute, s.tokens_per_minute, s.requests_per_day,
                         s.settings)
        for s in route.steps.select_related("provider").order_by("position", "pk")
        if s.provider.kind != presets.GOOGLE
    ]
    if route.preset == presets.LOCAL_ONLY:
        return own, "no local step yet: Find looks for ComfyUI and other media servers on this machine."
    google = Provider.objects.filter(kind=presets.GOOGLE).order_by("pk").first()
    if google is None:
        return [], "Cloud first needs a Google provider."
    result = checks.loads(google.check_result)
    if result is None or not result.ok:
        return [], f"Check {google.name} first, so its {route.capability} models are known."
    found = [m for m in result.models if checks.GOOGLE_MEDIA[route.capability].search(m)]
    if not found:
        return [], (
            f"the last check of {google.name} found no {route.capability} model the key reaches. Local only still "
            f"works."
        )
    return [presets.StepSpec(google.name, found[0])] + own, ""


def fill_route(route: Route, preset: str | None = None) -> str:
    """Fill a route's steps from its preset again (Reset to preset), and say what happened."""
    preset = preset or route.preset
    if preset == presets.CUSTOM:
        return f"{route}: Custom has no steps of its own to reset to."
    route.preset = preset
    specs, why = _chat_preset(preset) if route.capability == presets.CHAT else _media_preset(route)
    if not specs:
        return f"{route}: not changed, {why}"
    providers = {p.name: p for p in Provider.objects.all()}
    with transaction.atomic():
        route.steps.all().delete()
        Step.objects.bulk_create(
            Step(
                route=route,
                position=position,
                provider=providers[spec.provider],
                model=spec.model,
                requests_per_minute=spec.requests_per_minute,
                tokens_per_minute=spec.tokens_per_minute,
                requests_per_day=spec.requests_per_day,
                settings=spec.settings,
            )
            for position, spec in enumerate(specs)
        )
        route.save(update_fields=("preset",))
    return f"{route}: filled from {route.get_preset_display()}, {len(specs)} step{'s' if len(specs) != 1 else ''}."


# ---------------- checks and setup ----------------


def store_check(provider: Provider, result: checks.Result):
    from django.utils import timezone

    provider.check_result = result.dumps()
    provider.checked_at = timezone.now()
    if provider.pk:
        Provider.objects.filter(pk=provider.pk).update(check_result=provider.check_result,
                                                       checked_at=provider.checked_at)
    else:
        provider.save()


def free_name(name: str) -> str:
    found, n = name, 2
    while Provider.objects.filter(name=found).exists():
        found, n = f"{name}{n}", n + 1
    return found


def setup_google(key: str) -> tuple[Provider | None, checks.Result]:
    """Setup's Google key: checked first, and kept only when it works."""
    provider = Provider.objects.filter(kind=presets.GOOGLE).order_by("pk").first()
    if provider is None:
        provider = Provider(name=free_name(presets.GOOGLE_PROVIDER), kind=presets.GOOGLE)
    provider.api_key = key.strip()
    result = checks.check(provider)
    if not result.ok:
        return None, result
    provider.save()
    store_check(provider, result)
    return provider, result


def local_address(typed: str) -> str:
    """An OpenAI-compatible address from what was typed: http:// and /v1 added when missing."""
    address = typed.strip().rstrip("/")
    if address and "://" not in address:
        address = f"http://{address}"
    if address and not address.endswith("/v1"):
        address += "/v1"
    return address


def setup_local(typed: str) -> tuple[Provider | None, checks.Result]:
    """Setup's local server: Find models reads what it lists, and keeps it when it answers."""
    address = local_address(typed)
    if not address:
        return None, checks.Result(False, "Type the server's address, such as host.docker.internal:11434.")
    provider = Provider.objects.filter(kind=presets.OPENAI, base_url=address).first()
    if provider is None:
        own = is_own_server(address)
        provider = Provider(
            name=free_name(presets.LOCAL_PROVIDER),
            kind=presets.OPENAI,
            base_url=address,
            timeout_seconds=120,
            warm_up=own,
            keep_alive=presets.KEEP_MINUTES if own else presets.KEEP_SERVER,
        )
    result = checks.check(provider)
    if not result.ok:
        return None, result
    if result.context and not provider.pk:
        provider.context_tokens = max(result.context, 2048)
    provider.save()
    store_check(provider, result)
    return provider, result


def needs_setup(config: AIChatSettings | None) -> bool:
    """Setup shows instead of the other tabs until something works: a passed check, a step, or an answer."""
    if Step.objects.filter(route__capability=presets.CHAT).exists():
        return False
    if Turn.objects.filter(outcome=Turn.Outcome.DONE).exists():
        return False
    for text in Provider.objects.exclude(check_result="").values_list("check_result", flat=True):
        result = checks.loads(text)
        if result and result.ok:
            return False
    return True


# ---------------- Overview ----------------


@dataclass
class ProviderRow:
    provider: Provider
    result: checks.Result | None
    last_answer: Turn | None = None
    last_error: tuple[Turn, str, str] | None = None
    aside: list[tuple[str, str]] = field(default_factory=list)
    own: bool = False


@dataclass
class RouteRow:
    route: Route
    state: str
    why: str
    steps: int


def _bare(label: str) -> str:
    return label.split(" +", 1)[0].strip()


def _status(name: str) -> tuple[dict, datetime.datetime | None]:
    row = Status.objects.filter(name=name).first()
    return (row.value if row and isinstance(row.value, dict) else {}), (row.updated_at if row else None)


def overview(config: AIChatSettings | None) -> dict:
    from django.utils import timezone

    steps = list(Step.objects.select_related("provider", "route"))
    owner = {step.usage_key: step.provider.name for step in steps}
    turns = list(Turn.objects.all()[:200])
    aside, _ = _status("aside")
    discord, discord_at = _status("discord")
    now = timezone.now()

    rows = []
    for provider in Provider.objects.order_by("name"):
        row = ProviderRow(provider, checks.loads(provider.check_result),
                          own=provider.kind == presets.OPENAI and is_own_server(provider.base_url))
        for turn in turns:
            if row.last_answer is None and owner.get(_bare(turn.answered_by)) == provider.name:
                row.last_answer = turn
            if row.last_error is None:
                for failure in turn.failures or []:
                    if not (isinstance(failure, list) and len(failure) >= 2):
                        continue
                    if owner.get(_bare(str(failure[0]))) == provider.name:
                        row.last_error = (turn, str(failure[0]), str(failure[1]))
                        break
        for model, until in aside.items():
            try:
                when = datetime.datetime.fromisoformat(until)
            except (TypeError, ValueError):
                continue
            if when > now and owner.get(model) == provider.name:
                row.aside.append((model, until))
        rows.append(row)

    route_rows = []
    for route in ensure_routes():
        mine = [s for s in steps if s.route_id == route.pk and s.enabled]
        on = bool(config and config.enabled) if route.capability == presets.CHAT else route.enabled
        if not on:
            why = "aichat is off (the switch at the top)" if route.capability == presets.CHAT else "switched off"
            route_rows.append(RouteRow(route, "off", why, len(mine)))
            continue
        if not mine:
            route_rows.append(RouteRow(route, "failing", "no steps are on", 0))
            continue
        last = next((t for t in turns if t.capability == route.capability), None)
        if last is not None and last.outcome != Turn.Outcome.DONE:
            failed = ", ".join(f"{f[0]} {f[1]}" for f in last.failures or [] if isinstance(f, list) and len(f) >= 2)
            why = f"the last one {last.get_outcome_display().lower()}" + (f": {failed}" if failed else "")
            route_rows.append(RouteRow(route, "failing", why, len(mine)))
        else:
            route_rows.append(RouteRow(route, "on", "answered last time" if last else "no turns yet", len(mine)))

    limits = {step.usage_key: step.requests_per_day for step in steps}
    usage = [
        (row, limits.get(row.model) or 0)
        for row in DailyUsage.objects.filter(date=quota_day()).order_by("model")
    ]
    ways = {
        "/chat": discord.get("chat_command", "not reported yet"),
        "Mentions": "on" if config is None or config.answer_mentions else "off",
        "Replies": "on" if config is None or config.answer_replies else "off",
        "Plain DMs": discord.get("dm", "not reported yet") if (config is None or config.dm_mode == "plain") else "off",
    }
    return {
        "providers": rows,
        "routes": route_rows,
        "ways": ways,
        "ways_at": discord_at,
        "usage": usage,
        "turns": turns[:TURNS_SHOWN],
    }


def live() -> dict[str, list[str] | None]:
    """The models loaded right now on each OpenAI-compatible server here (Ollama's /api/ps)."""
    found: dict[str, list[str] | None] = {}
    for provider in Provider.objects.filter(kind=presets.OPENAI).order_by("name"):
        if not is_own_server(provider.base_url):
            continue
        try:
            status, data = checks.request(checks.ollama_root(provider.base_url) + "/api/ps", timeout=2)
            answer = json.loads(data) if status == 200 else None
        except (OSError, ValueError):
            answer = None
        if isinstance(answer, dict):
            found[provider.name] = [str(m.get("name") or m.get("model")) for m in answer.get("models") or []
                                    if isinstance(m, dict)]
        else:
            found[provider.name] = None
    return found


# ---------------- what the page's scripts need ----------------


def page_data(page: Page) -> dict:
    """Models each provider listed, kinds, Google's free tier: for the step rows' lists and hints."""
    models, kinds = {}, {}
    for provider in Provider.objects.all():
        kinds[str(provider.pk)] = provider.kind
        result = checks.loads(provider.check_result)
        models[str(provider.pk)] = result.models if result else []
    local_chat = Provider.objects.filter(kind=presets.OPENAI, steps__route__capability=presets.CHAT)
    context = [p.context_tokens for p in local_chat]
    return {
        "models": models,
        "kinds": kinds,
        "freeTier": {model: list(limits) for model, limits in presets.GOOGLE_FREE_TIER.items()},
        "charsPerToken": overrides.get(page.config, "chars_per_token_text"),
        "smallestContext": min(context) if context else 0,
    }


# ---------------- export and import ----------------

EXPORT_SETTINGS = ("enabled",) + CONVERSATION + LOOKUPS + LIMITS + ("overrides",)
EXPORT_PROVIDER = tuple(name for name in PROVIDER_FIELDS if name != "api_key")
EXPORT_ROUTE = ROUTE_FIELDS
EXPORT_STEP = ("enabled", "model", "requests_per_minute", "tokens_per_minute", "requests_per_day", "settings")


def export_data(config: AIChatSettings | None) -> dict:
    """Every setting as JSON, keys left out: a header that isn't an env:/file: reference is emptied too."""
    config = config or AIChatSettings()
    providers = []
    for provider in Provider.objects.order_by("name"):
        item = {name: getattr(provider, name) for name in EXPORT_PROVIDER}
        item["headers"] = {
            k: (v if is_reference(str(v)) else "") for k, v in (provider.headers or {}).items()
        }
        item["has_key"] = bool(provider.api_key)
        providers.append(item)
    routes = []
    for route in ensure_routes():
        item = {"capability": route.capability, **{name: getattr(route, name) for name in EXPORT_ROUTE}}
        item["steps"] = [
            {"provider": step.provider.name, **{name: getattr(step, name) for name in EXPORT_STEP}}
            for step in route.steps.select_related("provider").order_by("position", "pk")
        ]
        routes.append(item)
    return {
        "aichat": VERSION,
        "settings": {name: getattr(config, name) for name in EXPORT_SETTINGS},
        "providers": providers,
        "routes": routes,
        "facts": [
            {"title": f.title, "text": f.text, "mode": f.mode, "position": f.position}
            for f in Fact.objects.order_by("position", "pk")
        ],
    }


class ImportError_(ValueError):
    """An import that can't be used, with why. Nothing has changed."""


def _known(item: Any, names: tuple, what: str) -> dict:
    if not isinstance(item, dict):
        raise ImportError_(f"{what} should be an object.")
    return {name: item[name] for name in names if name in item}


def _cleaned(obj, what: str, exclude=()):
    try:
        obj.full_clean(exclude=exclude, validate_unique=False)
    except ValidationError as e:
        raise ImportError_(f"{what}: {'; '.join(e.messages)}") from None


def import_data(data: Any) -> list[str]:
    """
    Settings exported from here (or edited by hand), in one go: the settings, the providers by name
    (a provider here keeps its key; a new one has none until one is pasted), each route with its steps,
    and the facts. Anything wrong, and nothing changes.
    """
    if not isinstance(data, dict) or "aichat" not in data:
        raise ImportError_("This isn't an aichat export.")
    notes = []
    with transaction.atomic():
        config = AIChatSettings.objects.first() or AIChatSettings()
        for name, value in _known(data.get("settings", {}), EXPORT_SETTINGS, "settings").items():
            setattr(config, name, value)
        _cleaned(config, "Settings")
        config.save()

        new_keys = []
        for item in data.get("providers") or []:
            fields = _known(item, EXPORT_PROVIDER, "A provider")
            name = str(fields.get("name") or "")
            provider = Provider.objects.filter(name=name).first() or Provider(name=name)
            headers = fields.pop("headers", None)
            for field_name, value in fields.items():
                setattr(provider, field_name, value)
            if isinstance(headers, dict):
                kept = provider.headers or {}
                provider.headers = {k: (v or kept.get(k, "")) for k, v in headers.items()}
            if provider.pk is None and item.get("has_key"):
                new_keys.append(name)
            _cleaned(provider, f"Provider {name!r}", exclude=("checked_at", "check_result"))
            provider.save()
        if new_keys:
            notes.append(f"Paste the key again for {', '.join(new_keys)}: keys aren't exported.")

        providers = {p.name: p for p in Provider.objects.all()}
        for item in data.get("routes") or []:
            capability = (item or {}).get("capability") if isinstance(item, dict) else None
            route = Route.objects.filter(capability=capability).first()
            if route is None:
                raise ImportError_(f"Unknown route {capability!r}.")
            for field_name, value in _known(item, EXPORT_ROUTE, f"Route {capability}").items():
                setattr(route, field_name, value)
            _cleaned(route, f"Route {capability}")
            route.save()
            route.steps.all().delete()
            for position, step_item in enumerate(item.get("steps") or []):
                fields = _known(step_item, EXPORT_STEP + ("provider",), f"A {capability} step")
                provider = providers.get(str(fields.pop("provider", "")))
                if provider is None:
                    raise ImportError_(f"A {capability} step names a provider that isn't in the export.")
                step = Step(route=route, provider=provider, position=position, **fields)
                _cleaned(step, f"{capability} step {position + 1}")
                step.save()

        if "facts" in data:
            Fact.objects.all().delete()
            for position, item in enumerate(data.get("facts") or []):
                fact = Fact(**_known(item, ("title", "text", "mode", "position"), "A fact"))
                if "position" not in item:
                    fact.position = position
                _cleaned(fact, f"Fact {fact.title!r}")
                fact.save()
    return notes


def suggestion_data(suggestion) -> dict:
    """A Find suggestion as the page shows it and sends it back (signed by the view)."""
    return asdict(suggestion)
