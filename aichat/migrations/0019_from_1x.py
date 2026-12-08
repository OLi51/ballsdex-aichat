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
    models = {name: apps.get_model("aichat", name) for name in ("Provider", "Route", "Step", "Fact")}
    config = Settings.objects.order_by("pk").first()
    if config is None:
        setup = presets.Setup(providers=[], preset=presets.CUSTOM, pattern=presets.PRIORITY, steps=[], facts=[])
    else:
        setup = presets.from_1x({name: getattr(config, name) for name in presets.LEGACY_FIELDS})
    presets.write_setup(setup, **models)


class Migration(migrations.Migration):
    dependencies = [
        ("aichat", "0018_providers_routes_steps"),
    ]

    operations = [
        migrations.RunPython(forwards, migrations.RunPython.noop),
    ]
