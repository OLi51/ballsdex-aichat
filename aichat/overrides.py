"""
Advanced's room to fiddle (2.0.0): the built-in numbers the code reads through here, with their
defaults. The settings row's `overrides` holds the owner's changes, by name; a value that can't be
read as the default's type is ignored, so a typo never stops a turn.
"""

from typing import Any

DEFAULTS: dict[str, Any] = {
    # Turn records are deleted after this many days.
    "turn_days": 30,
    # The output cap for each reply length, in tokens, where a step sets none of its own. A thinking
    # model's thinking counts against it on Google.
    "reply_tokens_short": 512,
    "reply_tokens_normal": 2048,
    "reply_tokens_long": 8192,
}


def get(config: Any, name: str) -> Any:
    """The value `name` has on this settings row: the owner's override, or the default."""
    default = DEFAULTS[name]
    value = (getattr(config, "overrides", None) or {}).get(name, default)
    try:
        return type(default)(value)
    except (TypeError, ValueError):
        return default


def reply_tokens(config: Any) -> int | None:
    """The output cap for the settings' reply length."""
    length = getattr(config, "reply_length", "normal") or "normal"
    return get(config, f"reply_tokens_{length}") if f"reply_tokens_{length}" in DEFAULTS else None
