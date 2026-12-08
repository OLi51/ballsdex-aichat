from django.contrib import admin

from .models import AIChatSettings, ChatMessage, DailyUsage


@admin.register(AIChatSettings)
class AIChatSettingsAdmin(admin.ModelAdmin):
    fieldsets = (
        (
            None,
            {
                "fields": (
                    "enabled",
                    "profile",
                    "api_key",
                    "personality",
                    "facts",
                    "max_history",
                    "allowed_channel_ids",
                )
            },
        ),
        (
            "Quota protection",
            {
                "fields": ("user_cooldown_seconds", "max_wait_seconds", "daily_request_budget"),
                "description": "How hard the bot is allowed to lean on your API key. The Gemini and Gemma "
                "profiles set their own per-minute and per-day limits; these apply on top, to every profile. "
                "See Daily usage for what it has actually spent.",
            },
        ),
        (
            "Lookup planning",
            {
                "fields": ("decide_lookups",),
                "description": "Gemini Decision 1 picks the lookup before the chat model runs, from a quota of "
                "its own. Its requests show in Daily usage as gemini-decision-1 and don't count against "
                "daily_request_budget.",
            },
        ),
        (
            "Local model",
            {
                "fields": (
                    "local_mode",
                    "local_base_url",
                    "local_model",
                    "local_api_key",
                    "local_context_tokens",
                    "local_max_concurrent",
                    "local_timeout_seconds",
                    "local_requests_per_minute",
                    "local_daily_limit",
                ),
                "description": "A model running on your own machine, through any OpenAI-compatible server "
                "(Ollama, LM Studio, llama.cpp, vLLM), or a hosted gateway such as OpenRouter or ZenMux. Its "
                "requests show in Daily usage as local:<model> and don't count against daily_request_budget: "
                "for a hosted gateway, set its own per-minute and per-day limits here. See the README for "
                "which models suit which hardware, and how to reach the server from Docker.",
            },
        ),
        (
            "Custom profile",
            {
                "fields": ("model", "fallback_models", "requests_per_minute"),
                "description": "Only used when the profile is Custom. The built-in profiles ignore these.",
            },
        ),
        (
            "Data exposure (off by default — avoid leaking rare/unreleased collectibles)",
            {"fields": ("allow_stats_lookup", "allow_artwork", "allow_special_events", "allow_web_search")},
        ),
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
