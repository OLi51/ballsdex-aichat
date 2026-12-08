"""
2.0.0: the 1.x settings row becomes providers, the chat route's steps, and a fact (presets.from_1x).

The four routes are made whether or not there is a settings row, the media ones off and with their
guards. The 1.x fields stay where they were until the engine reads the steps (a later migration
removes them), so this can run again from them if it has to.
"""

from django.db import migrations

from aichat import presets


def forwards(apps, schema_editor):
    Settings = apps.get_model("aichat", "AIChatSettings")
    Provider = apps.get_model("aichat", "Provider")
    Route = apps.get_model("aichat", "Route")
    Step = apps.get_model("aichat", "Step")
    Fact = apps.get_model("aichat", "Fact")

    routes = {}
    for capability in presets.CAPABILITIES:
        guards = presets.MEDIA_GUARDS.get(capability, {})
        routes[capability], _ = Route.objects.get_or_create(capability=capability, defaults=guards)

    config = Settings.objects.order_by("pk").first()
    if config is None:
        return
    setup = presets.from_1x({name: getattr(config, name) for name in presets.LEGACY_FIELDS})

    providers = {}
    for spec in setup.providers:
        providers[spec.name], _ = Provider.objects.get_or_create(
            name=spec.name,
            defaults=dict(
                kind=spec.kind,
                base_url=spec.base_url,
                api_key=spec.api_key,
                timeout_seconds=spec.timeout_seconds,
                max_concurrent=spec.max_concurrent,
                context_tokens=spec.context_tokens,
                warm_up=spec.warm_up,
                keep_alive=spec.keep_alive,
                keep_alive_minutes=spec.keep_alive_minutes,
            ),
        )

    chat = routes[presets.CHAT]
    if not chat.steps.exists():
        chat.preset = setup.preset
        chat.pattern = setup.pattern
        chat.save(update_fields=("preset", "pattern"))
        Step.objects.bulk_create(
            Step(
                route=chat,
                position=position,
                provider=providers[spec.provider],
                model=spec.model,
                requests_per_minute=spec.requests_per_minute,
                tokens_per_minute=spec.tokens_per_minute,
                requests_per_day=spec.requests_per_day,
                settings=spec.settings,
            )
            for position, spec in enumerate(setup.steps)
        )

    if not Fact.objects.exists():
        Fact.objects.bulk_create(Fact(**fact) for fact in setup.facts)


class Migration(migrations.Migration):
    dependencies = [
        ("aichat", "0018_providers_routes_steps"),
    ]

    operations = [
        migrations.RunPython(forwards, migrations.RunPython.noop),
    ]
