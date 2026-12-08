from django.contrib import admin

from .models import AIChatSettings, ChatMessage, DailyUsage, Fact, Provider, Route, Step, Turn


@admin.register(AIChatSettings)
class AIChatSettingsAdmin(admin.ModelAdmin):
    fieldsets = (
        (None, {"fields": ("enabled",)}),
        (
            "Conversation",
            {
                "fields": (
                    "personality",
                    "max_history",
                    "history_tokens",
                    "reply_length",
                    "answer_mentions",
                    "answer_replies",
                    "dm_mode",
                    "allowed_channel_ids",
                )
            },
        ),
        (
            "Lookups (each only reads; aichat never changes game data)",
            {
                "fields": (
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
            },
        ),
        (
            "Limits",
            {
                "fields": (
                    "user_cooldown_seconds",
                    "max_wait_seconds",
                    "daily_request_budget",
                    "backoff_minutes",
                    "headroom_percent",
                    "daily_stop_percent",
                ),
                "description": "The steps' own limits are on each route. See Daily usage for what it has spent.",
            },
        ),
        ("Advanced", {"fields": ("overrides",), "classes": ("collapse",)}),
    )

    def has_add_permission(self, request):
        # singleton: only allow adding if no instance exists yet
        return not AIChatSettings.objects.exists()

    def has_delete_permission(self, request, obj=None):
        return False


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


@admin.register(Provider)
class ProviderAdmin(admin.ModelAdmin):
    list_display = ("name", "kind", "base_url", "timeout_seconds", "max_concurrent", "checked_at")
    exclude = ("checked_at", "check_result")


class StepInline(admin.TabularInline):
    model = Step
    extra = 0
    fields = ("position", "enabled", "provider", "model", "requests_per_minute", "tokens_per_minute",
              "requests_per_day", "settings")
    ordering = ("position", "pk")


@admin.register(Route)
class RouteAdmin(admin.ModelAdmin):
    list_display = ("capability", "enabled", "preset", "pattern")
    inlines = (StepInline,)

    def has_add_permission(self, request):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(Fact)
class FactAdmin(admin.ModelAdmin):
    list_display = ("title", "mode", "position")
    list_editable = ("mode", "position")


@admin.register(Turn)
class TurnAdmin(admin.ModelAdmin):
    """Read-only: what each turn did, without what anyone said."""

    list_display = ("created_at", "capability", "way_in", "outcome", "answered_by", "requests", "seconds")
    list_filter = ("capability", "outcome", "way_in")

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False
