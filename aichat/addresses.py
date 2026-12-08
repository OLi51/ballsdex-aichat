"""
Where a provider is: this machine or its network, or the internet.

No Django or google-genai imports, so the migrations and the admin page can use it too.
"""

import ipaddress
from urllib.parse import urlsplit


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
