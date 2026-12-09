"""
The admin panel (2.0.0). AI chat settings opens the whole settings page (page.py and
templates/admin/aichat/settings.html) in place of the usual list; its buttons have URLs of their own.
Providers, routes, steps and facts are edited there, not as models of their own, so a key is never
shown back. Daily usage, turns and stored messages stay as read-only lists.
"""

import json
from dataclasses import asdict

from asgiref.sync import async_to_sync
from django.contrib import admin, messages
from django.core import signing
from django.core.exceptions import PermissionDenied
from django.http import HttpResponse, HttpResponseNotAllowed, HttpResponseRedirect, JsonResponse
from django.shortcuts import get_object_or_404
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils import timezone

from . import checks, discover, presets
from . import page as pages
from .models import AIChatSettings, ChatMessage, DailyUsage, Fact, Provider, Route, Step, Turn

TABS = ("setup", "overview", "providers", "routing", "conversation", "lookups", "limits", "advanced")
# Find's suggestions go to the page and come back to Add signed, so Add makes only what Find offered.
FIND_SALT = "aichat.find"
FIND_MAX_AGE = 3600
# Where Find looks besides what the owner types (tests set none).
FIND_HOSTS = discover.HOSTS
SETUP_PRESETS = (presets.GEMMA, presets.GEMINI, presets.LOCAL_ONLY, presets.CLOUD_FIRST)


@admin.register(AIChatSettings)
class AIChatSettingsAdmin(admin.ModelAdmin):
    def has_add_permission(self, request):
        return False

    def has_delete_permission(self, request, obj=None):
        return False

    # ---------------- URLs ----------------

    def get_urls(self):
        wrap = self.admin_site.admin_view
        name = f"{self.opts.app_label}_{self.opts.model_name}"
        mine = [
            path("check/<int:pk>/", wrap(self.check_view), name=f"{name}_check"),
            path("context/<int:pk>/", wrap(self.context_view), name=f"{name}_context"),
            path("setup/google/", wrap(self.setup_google_view), name=f"{name}_setup_google"),
            path("setup/local/", wrap(self.setup_local_view), name=f"{name}_setup_local"),
            path("preset/<str:capability>/", wrap(self.preset_view), name=f"{name}_preset"),
            path("find/", wrap(self.find_view), name=f"{name}_find"),
            path("add/", wrap(self.add_view_media), name=f"{name}_add"),
            path("live/", wrap(self.live_view), name=f"{name}_live"),
            path("export/", wrap(self.export_view), name=f"{name}_export"),
            path("import/", wrap(self.import_view), name=f"{name}_import"),
        ]
        return mine + super().get_urls()

    def _url(self, what: str, *args) -> str:
        return reverse(f"{self.admin_site.name}:{self.opts.app_label}_{self.opts.model_name}_{what}", args=args)

    def _back(self, request, tab: str = "") -> HttpResponseRedirect:
        tab = tab if tab in TABS else request.POST.get("tab", "")
        return HttpResponseRedirect(self._url("changelist") + (f"#{tab}" if tab in TABS else ""))

    def _may_change(self, request):
        if request.method != "POST":
            return HttpResponseNotAllowed(["POST"])
        if not self.has_change_permission(request):
            raise PermissionDenied
        return None

    # ---------------- the page ----------------

    def changelist_view(self, request, extra_context=None):
        if not self.has_view_or_change_permission(request):
            raise PermissionDenied
        config = AIChatSettings.objects.first() or AIChatSettings()
        if request.method == "POST":
            if not self.has_change_permission(request):
                raise PermissionDenied
            page = pages.Page(config, request.POST)
            if page.is_valid():
                notes = page.save()
                messages.success(request, "Saved. The bot goes by it from its next turn.")
                for note in notes:
                    messages.info(request, note)
                return self._back(request)
            where = ", ".join(page.errors_in()) or "the marked items"
            messages.error(request, f"Not saved: see {where}.")
        else:
            page = pages.Page(config)
        return self._render(request, page)

    def change_view(self, request, object_id, form_url="", extra_context=None):
        return HttpResponseRedirect(self._url("changelist"))

    def _render(self, request, page: pages.Page) -> TemplateResponse:
        config = page.config
        chat_presets = dict(Route.Preset.choices)
        urls = {
            "check": self._url("check", 0),
            "context": self._url("context", 0),
            "preset": self._url("preset", "__cap__"),
            "find": self._url("find"),
            "add": self._url("add"),
            "live": self._url("live"),
        }
        context = {
            **self.admin_site.each_context(request),
            "title": "AI chat",
            "opts": self.opts,
            "app_label": self.opts.app_label,
            "page": page,
            "overview": pages.overview(config if config.pk else None),
            "setup": pages.needs_setup(config) and request.GET.get("tabs") != "all",
            "data": pages.page_data(page),
            "urls": urls,
            "setup_google": self._url("setup_google"),
            "setup_local": self._url("setup_local"),
            "export_url": self._url("export"),
            "import_url": self._url("import"),
            "chat_presets": [(value, chat_presets[value]) for value in SETUP_PRESETS],
            "asked_facts": Fact.objects.filter(mode=Fact.Mode.ASKED).count(),
            "can_change": self.has_change_permission(request),
            "version": pages.VERSION,
        }
        return TemplateResponse(request, "admin/aichat/settings.html", context)

    # ---------------- buttons ----------------

    def check_view(self, request, pk):
        if refused := self._may_change(request):
            return refused
        provider = get_object_or_404(Provider, pk=pk)
        result = checks.check(provider)
        pages.store_check(provider, result)
        return JsonResponse(asdict(result))

    def context_view(self, request, pk):
        if refused := self._may_change(request):
            return refused
        provider = get_object_or_404(Provider, pk=pk, kind=presets.OPENAI)
        model = request.POST.get("model", "").strip()
        if not model:
            return JsonResponse(asdict(checks.Result(False, "Pick a model to send the test to.")))
        return JsonResponse(asdict(checks.context_test(provider, model)))

    def setup_google_view(self, request):
        if refused := self._may_change(request):
            return refused
        provider, result = pages.setup_google(request.POST.get("key", ""))
        if provider is None:
            messages.error(request, result.summary)
        else:
            messages.success(request, f"{provider.name}: {result.summary} Now pick a starting preset.")
            for note in result.notes:
                messages.info(request, note)
        return self._back(request, "setup")

    def setup_local_view(self, request):
        if refused := self._may_change(request):
            return refused
        provider, result = pages.setup_local(request.POST.get("address", ""))
        if provider is None:
            messages.error(request, result.summary)
        else:
            listed = ", ".join(result.models[:8]) + ("…" if len(result.models) > 8 else "")
            messages.success(request, f"{provider.name} at {provider.base_url}: {result.summary} {listed}")
            for note in result.notes:
                messages.info(request, note)
        return self._back(request, "setup")

    def preset_view(self, request, capability):
        if refused := self._may_change(request):
            return refused
        route = get_object_or_404(Route, capability=capability)
        preset = request.POST.get("preset", "").strip() or None
        if preset is not None and preset not in dict(Route.Preset.choices):
            return JsonResponse({"ok": False, "message": f"Unknown preset {preset!r}."}, status=400)
        note = pages.fill_route(route, preset)
        messages.info(request, note)
        return JsonResponse({"ok": True, "message": note})

    def find_view(self, request):
        if refused := self._may_change(request):
            return refused
        address = request.POST.get("address", "").strip()
        found = async_to_sync(discover.find_media)(hosts=FIND_HOSTS, also=(address,) if address else ())
        suggestions = []
        for suggestion in found.suggestions:
            item = pages.suggestion_data(suggestion)
            suggestions.append(
                {
                    "capability": suggestion.capability,
                    "provider": suggestion.provider.name,
                    "base_url": suggestion.provider.base_url,
                    "model": suggestion.step.model,
                    "note": suggestion.note,
                    "token": signing.dumps(item, salt=FIND_SALT),
                }
            )
        return JsonResponse({"looked": found.looked, "found": found.found, "suggestions": suggestions})

    def add_view_media(self, request):
        if refused := self._may_change(request):
            return refused
        try:
            item = signing.loads(request.POST.get("token", ""), salt=FIND_SALT, max_age=FIND_MAX_AGE)
        except signing.BadSignature:
            return JsonResponse({"ok": False, "message": "That offer is too old: Find again."}, status=400)
        suggestion = discover.Suggestion(
            item["capability"],
            presets.ProviderSpec(**item["provider"]),
            presets.StepSpec(**item["step"]),
            item.get("note", ""),
        )
        step = discover.add_suggestion(suggestion, Provider=Provider, Route=Route, Step=Step)
        note = f"Added {step.model} on {step.provider.name} to {step.route}, and turned the route on."
        messages.success(request, note)
        return JsonResponse({"ok": True, "message": note})

    def live_view(self, request):
        if not self.has_view_or_change_permission(request):
            raise PermissionDenied
        return JsonResponse(pages.live())

    def export_view(self, request):
        if not self.has_view_or_change_permission(request):
            raise PermissionDenied
        data = pages.export_data(AIChatSettings.objects.first())
        response = HttpResponse(json.dumps(data, indent=2, ensure_ascii=False), content_type="application/json")
        response["Content-Disposition"] = f'attachment; filename="aichat-{timezone.localdate():%Y-%m-%d}.json"'
        return response

    def import_view(self, request):
        if refused := self._may_change(request):
            return refused
        upload = request.FILES.get("file")
        text = upload.read().decode("utf-8", "replace") if upload else request.POST.get("text", "")
        try:
            notes = pages.import_data(json.loads(text))
        except ValueError as e:  # bad JSON, or ImportError_
            messages.error(request, f"Not imported: {e}")
        else:
            messages.success(request, "Imported.")
            for note in notes:
                messages.warning(request, note)
        return self._back(request, "advanced")


@admin.register(DailyUsage)
class DailyUsageAdmin(admin.ModelAdmin):
    """Read-only: this is the bot's own accounting, and editing it would only mislead the budget."""

    list_display = ("date", "model", "requests", "input_tokens", "output_tokens", "exhausted")
    list_filter = ("model", "exhausted")
    ordering = ("-date", "model")

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ("channel_id", "author_id", "role", "content", "model", "created_at")
    list_filter = ("role", "model")
    search_fields = ("channel_id", "author_id", "content", "model")
    ordering = ("-created_at",)


@admin.register(Turn)
class TurnAdmin(admin.ModelAdmin):
    """Read-only: what each turn did, without what anyone said."""

    list_display = ("created_at", "capability", "way_in", "outcome", "answered_by", "requests", "seconds")
    list_filter = ("capability", "outcome", "way_in")

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False
