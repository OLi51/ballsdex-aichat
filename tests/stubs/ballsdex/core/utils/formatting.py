"""Stand-in for ballsdex.core.utils.formatting: only pagify, and only what the cog relies on."""


def pagify(text, page_length=2000, escape_mass_mentions=True):
    # Like the real one: strips first (so whitespace-only text yields nothing), escapes mass
    # mentions with a zero-width space, and yields pages of at most page_length characters.
    text = text.strip()
    if escape_mass_mentions:
        text = text.replace("@everyone", "@\u200beveryone").replace("@here", "@\u200bhere")
    while text:
        yield text[:page_length]
        text = text[page_length:].strip()
