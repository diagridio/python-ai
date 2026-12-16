# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
A small MCP server for the LangGraph and CrewAI MCP examples.

Serves three tools over streamable HTTP at ``/mcp``, on ``$APP_PORT`` (default
8000).  Register it with the project as an MCP server, and the agent reaches it
through its own sidecar's MCP route.  It answers MCP at ``/`` too, because
Catalyst checks the server's readiness by posting to the bare registered URL.
``whoami`` reports the user a call arrived as, without verifying the token:
it is a demo, not an access check.

Run with:
    cd examples/langgraph
    APP_PORT=8000 python3 mcp_server.py
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from typing import Any, Dict, Optional

import uvicorn
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp, Receive, Scope, Send

DEFAULT_PORT = 8000
LISTEN_HOST = "127.0.0.1"
MCP_ROUTE = "/mcp"
ROOT_ROUTE = "/"

# The header the sidecar forwards the calling user's token in.
USER_TOKEN_HEADER = "x-diagrid-user-token"
BEARER_PREFIX = "bearer "
JWT_SEGMENTS = 3
NO_USER = "no user: the call carried no user token"

server = FastMCP(
    "langgraph-example-tools",
    host=LISTEN_HOST,
    port=int(os.environ.get("APP_PORT", DEFAULT_PORT)),
    streamable_http_path=MCP_ROUTE,
    # Plain JSON answers and no per-client session state, so every call can
    # pass through the sidecar on its own.
    json_response=True,
    stateless_http=True,
    # An app tunnel delivers calls with the region's tunnel host in the Host
    # header, not 127.0.0.1, so the MCP SDK's DNS-rebinding check would answer
    # them with 421. This demo turns the check off. A real server should keep it
    # and list the tunnel host in TransportSecuritySettings.allowed_hosts instead.
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@server.tool()
def shout(text: str) -> str:
    """Return the text in upper case."""
    return text.upper()


@server.tool()
def whoami(ctx: Context) -> str:
    """Report the user this call arrived as, from an UNVERIFIED decode (demo only)."""
    request = ctx.request_context.request
    header = request.headers.get(USER_TOKEN_HEADER, "") if request else ""
    claims = _unverified_claims(header)
    if claims is None:
        return NO_USER
    return f"unverified sub={claims.get('sub')} iss={claims.get('iss')}"


def _unverified_claims(header: str) -> Optional[Dict[str, Any]]:
    """Decode a JWT's claims WITHOUT checking its signature.

    Demo only: it shows which user the sidecar forwarded, nothing more.  A
    real server must verify the token before trusting any claim in it, as
    ``diagrid.identity.asgi.OAuthMiddleware`` does.
    """
    token = (
        header[len(BEARER_PREFIX) :]
        if header.lower().startswith(BEARER_PREFIX)
        else header
    )
    segments = token.strip().split(".")
    if len(segments) != JWT_SEGMENTS:
        return None
    payload = segments[1]
    try:
        decoded = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        claims = json.loads(decoded)
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    return claims if isinstance(claims, dict) else None


def serve_mcp_at_root(app: ASGIApp) -> ASGIApp:
    """Answer MCP at ``/`` as well as at ``/mcp``.

    The registered URL is the server's base URL, because the sidecar appends
    the agent's ``/mcp`` path to it.  Catalyst's readiness probe posts to that
    base URL as it is, so ``/`` must speak MCP for the server to show ready.
    """

    async def routed(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] == ROOT_ROUTE:
            scope = dict(scope, path=MCP_ROUTE, raw_path=MCP_ROUTE.encode())
        await app(scope, receive, send)

    return routed


if __name__ == "__main__":
    uvicorn.run(
        serve_mcp_at_root(server.streamable_http_app()),
        host=server.settings.host,
        port=server.settings.port,
        log_level=server.settings.log_level.lower(),
    )
