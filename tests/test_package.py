"""Packaging and schema checks."""

import tomllib
from io import StringIO
from pathlib import Path

from django.core.management import call_command

ROOT = Path(__file__).resolve().parent.parent


def test_models_and_migrations_agree():
    out = StringIO()
    call_command("makemigrations", "aichat", "--check", "--dry-run", stdout=out)


def test_distribution_name_is_the_package_path():
    # The Ballsdex package index builds its install snippet as `path = "<[project].name>"`, and
    # `path` must be the importable package. With "ballsdex-aichat" the snippet pointed at nothing.
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == "aichat"
    assert (ROOT / project["name"] / "ext" / "__init__.py").exists()


def test_readme_install_snippet_pins_this_version():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert f"ballsdex-aichat.git@{version}" in (ROOT / "README.md").read_text()
