# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP servers registered with Diagrid, reached through the app's own sidecar.

:func:`mcp_client` returns a Strands ``MCPClient`` for one registered server,
addressed at ``<sidecar>/v1.0/diagrid/mcp/<name><path>``.  Give an agent one
per server and its tools come from all of them::

    agent = Agent(tools=[mcp_client("github"), mcp_client("jira")])
    durable = DurableAgent(agent, name="triage")

Each MCP tool activity of a durable agent then opens a fresh client to the
tool's own server, bound to the run's session, so every call acts as the
run's user.  Outside an activity the client sends what
:class:`~diagrid.identity.auth.DiagridIdentityAuth` sends: the caller's token
inside a request that has one, else nothing.

The session and ``DAPR_API_TOKEN`` go only to the sidecar, and redirects are
not followed.  Needs the ``identity`` extra:
``pip install 'diagrid[strands,identity]'``.
"""

from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Dict, Optional

from strands.tools.mcp import MCPClient

from diagrid.agent.strands.session import _require_identity_extra

if TYPE_CHECKING:
    from diagrid.identity.auth import DiagridIdentityAuth
    from diagrid.identity.workflow import WorkflowSession

DEFAULT_MCP_PATH = "/mcp"
MCP_ROUTE = "/v1.0/diagrid/mcp"
API_TOKEN_ENV = "DAPR_API_TOKEN"
API_TOKEN_HEADER = "dapr-api-token"
# One plain path segment: no dot segments, query, fragment or escapes, so a
# name or path cannot steer the call to another sidecar route.
_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._~-]*")

__all__ = ["DEFAULT_MCP_PATH", "SidecarMCPClient", "mcp_client"]


class SidecarMCPClient(MCPClient):
    """An ``MCPClient`` for one Diagrid registered MCP server, via the sidecar.

    Build it with :func:`mcp_client`.  Durable agents recognise the tools it
    lists and call each one on a client from :meth:`for_session`.
    """

    def __init__(
        self,
        server: str,
        *,
        path: str = DEFAULT_MCP_PATH,
        sidecar_url: Optional[str] = None,
        **client_kwargs: Any,
    ) -> None:
        """Address *server* on the sidecar.

        Args:
            server: The MCP server's name in Diagrid.
            path: The MCP endpoint on that server.
            sidecar_url: The sidecar, when it is not the one the Dapr
                environment names.
            **client_kwargs: Passed to ``MCPClient``, such as
                ``startup_timeout`` or ``prefix``.

        Raises:
            ValueError: *server* is not one plain path segment, or *path*
                holds a dot segment, query, fragment or escape.
            ImportError: ``diagrid[identity]`` is not installed.
        """
        if not _SEGMENT.fullmatch(server):
            raise ValueError(f"MCP server name must be one path segment: {server!r}")
        segments = path.strip("/").split("/")
        if not all(_SEGMENT.fullmatch(segment) for segment in segments):
            raise ValueError(f"MCP path must be plain path segments: {path!r}")
        _require_identity_extra("mcp_client")
        from diagrid.identity.auth import DiagridIdentityAuth, default_sidecar_url

        base = (sidecar_url or default_sidecar_url()).rstrip("/")
        self.server = server
        # Keep a trailing slash: a server serving there would redirect, unfollowed.
        trailing = "/" if path.endswith("/") else ""
        self.url = f"{base}{MCP_ROUTE}/{server}/{'/'.join(segments)}{trailing}"
        self._sidecar_url = sidecar_url
        self._client_kwargs = client_kwargs
        unbound = DiagridIdentityAuth(sidecar_url=sidecar_url)
        super().__init__(self._transport(unbound), **client_kwargs)

    def __repr__(self) -> str:
        return f"SidecarMCPClient({self.server!r})"

    def for_session(self, session: Optional[WorkflowSession]) -> MCPClient:
        """A new, unstarted client to this server, bound to *session*.

        Its requests carry *session* from whichever thread sends them, so a
        tool activity can call through it.  The caller starts and stops it.
        """
        from diagrid.identity.auth import DiagridIdentityAuth

        auth = DiagridIdentityAuth(session, sidecar_url=self._sidecar_url)
        return MCPClient(self._transport(auth), **self._client_kwargs)

    def _transport(self, auth: DiagridIdentityAuth) -> Callable[[], Any]:
        url = self.url
        api_token = os.environ.get(API_TOKEN_ENV)
        headers: Dict[str, str] = {API_TOKEN_HEADER: api_token} if api_token else {}

        # streamable_http_client leaves a client it is given open, so close it here.
        @asynccontextmanager
        async def transport() -> AsyncIterator[Any]:
            from mcp.client.streamable_http import streamable_http_client

            from diagrid.identity.http import AsyncClient

            # Never follow a redirect: the API token header is not origin-gated.
            async with AsyncClient(
                auth=auth, headers=headers, follow_redirects=False
            ) as http:
                # mcp 1.x annotates http_client as httpx.AsyncClient; 2.x uses httpx2.
                async with streamable_http_client(
                    url,
                    http_client=http,  # type: ignore[arg-type,unused-ignore]
                ) as streams:
                    yield streams

        return transport


def mcp_client(
    name: str,
    *,
    path: str = DEFAULT_MCP_PATH,
    sidecar_url: Optional[str] = None,
    **client_kwargs: Any,
) -> SidecarMCPClient:
    """A Strands ``MCPClient`` for the Diagrid registered MCP server *name*.

    Pass it in an agent's ``tools``.  A durable agent calls each of its tools
    as the run's user, on a client to this server, without an
    ``mcp_client_factory``.

    Args:
        name: The MCP server's name in Diagrid.
        path: The MCP endpoint on that server.
        sidecar_url: The sidecar, when it is not the one the Dapr environment
            names (``DAPR_HTTP_ENDPOINT``, else ``DAPR_RUNTIME_HOST`` and
            ``DAPR_HTTP_PORT``).
        **client_kwargs: Passed to ``MCPClient``, such as ``startup_timeout``.

    Raises:
        ValueError: *name* is not one plain path segment, or *path* holds
            a dot segment, query, fragment or escape.
        ImportError: ``diagrid[identity]`` is not installed.
    """
    return SidecarMCPClient(name, path=path, sidecar_url=sidecar_url, **client_kwargs)
