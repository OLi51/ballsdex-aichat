"""
Where a provider is (this machine or its network, or the internet), and how its key is read.

No Django or google-genai imports, so the migrations and the admin page can use it too.
"""

import ipaddress
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

log = logging.getLogger("ballsdex.packages.aichat")


def is_own_server(base_url: str) -> bool:
    """
    True when the address is this machine or its network: localhost, Docker's host name, a private
    IP, or a bare name such as a Compose service ("ollama"). Hosted gateways are none of these.
    """
    host = (urlsplit(base_url.strip()).hostname or "").lower()
    if not host:
        return False
    if host in ("localhost", "host.docker.internal") or "." not in host:
        return True
    if host.endswith((".local", ".lan", ".internal", ".home.arpa")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_private or address.is_loopback


def resolve_secret(value: str) -> str:
    """A key as stored: the value itself, or env:NAME (an environment variable), or file:/path."""
    value = (value or "").strip()
    try:
        if value.startswith("env:"):
            return os.environ.get(value[4:].strip(), "").strip()
        if value.startswith("file:"):
            return Path(value[5:].strip()).read_text(encoding="utf-8").strip()
    except OSError as e:
        log.warning(f"Couldn't read the key from {value[:5]}…: {e}")
        return ""
    return value
