# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP tools that call their server as the run's user.

CrewAI's HTTP transport sends a fixed ``headers`` dict through a client that
follows redirects with those headers attached.  Here every listing and every
tool call instead opens a fresh transport on
:func:`diagrid.identity.http.AsyncClient`, bound to the activity's workflow
session.  That client sends the session only to the sidecar and only while a
request stays on the origin first called, drops any credential header set on
the server config, and raises a
:class:`~diagrid.identity.errors.WorkflowSessionError` when the sidecar
refuses the session.  The config's other headers go only to the origin first
called, and ``dapr-api-token`` only to the sidecar, so a redirect to another
host carries none of them.  The user's config is never changed, and
concurrent runs never share a client.

Needs the ``identity`` extra: ``pip install 'diagrid[crewai,identity]'``.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, List, Optional

import httpx2
from crewai.mcp.client import MCPClient
from crewai.mcp.config import MCPServerConfig, MCPServerHTTP
from crewai.mcp.exceptions import find_transport_failure, raise_connection_failure
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.mcp.transports.http import HTTPTransport
from crewai.tools.mcp_native_tool import MCPNativeTool
from crewai.utilities.logger import Logger
from mcp.client.streamable_http import streamable_http_client
from typing_extensions import Self

from diagrid.identity.auth import (
    API_TOKEN_HEADER,
    DiagridIdentityAuth,
    _drop_off_sidecar,
)
from diagrid.identity.errors import WorkflowSessionError
from diagrid.identity.http import AsyncClient
from diagrid.identity.workflow import WorkflowSession, _current_workflow_session

logger = logging.getLogger(__name__)

# The limits mcp's own HTTP client factory applies.
CONNECT_TIMEOUT_SECONDS = 30.0
HTTP_TIMEOUT_SECONDS = 30.0
SSE_READ_TIMEOUT_SECONDS = 300.0

__all__ = [
    "SessionMCPTool",
    "find_session_error",
    "resolve_session_mcp_tools",
]


def find_session_error(error: BaseException) -> Optional[WorkflowSessionError]:
    """The :class:`WorkflowSessionError` behind *error*, else ``None``.

    CrewAI and anyio wrap a transport failure in their own errors and
    exception groups, so this walks causes, contexts and group members.
    """
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, WorkflowSessionError):
            return current
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        pending.extend(e for e in (current.__cause__, current.__context__) if e)
    return None


@asynccontextmanager
async def _streams(
    url: str, headers: dict[str, str], session: Optional[WorkflowSession]
) -> AsyncIterator[Any]:
    # A server called directly keeps its own headers, but none follows a
    # redirect to another origin, and the API token goes to the sidecar only.
    hooks = (
        {
            "request": [
                _drop_off_sidecar(headers, None, sidecar_only=(API_TOKEN_HEADER,))
            ]
        }
        if headers
        else None
    )
    # streamable_http_client leaves a client it is given open, so close it here.
    async with AsyncClient(
        auth=DiagridIdentityAuth(session),
        headers=headers,
        follow_redirects=True,
        event_hooks=hooks,
        timeout=httpx2.Timeout(HTTP_TIMEOUT_SECONDS, read=SSE_READ_TIMEOUT_SECONDS),
    ) as http:
        # mcp 1.x annotates http_client as httpx.AsyncClient; 2.x uses httpx2.
        async with streamable_http_client(
            url,
            http_client=http,  # type: ignore[arg-type,unused-ignore]
        ) as streams:
            yield streams


class _SessionTransport(HTTPTransport):
    """CrewAI's HTTP transport, sending through an identity client."""

    def __init__(
        self,
        url: str,
        headers: Optional[dict[str, str]],
        session: Optional[WorkflowSession],
    ) -> None:
        super().__init__(url=url, headers=headers)
        self._session = session

    async def connect(self) -> Self:
        if self._connected:
            return self
        self._transport_context = _streams(self.url, self.headers, self._session)
        try:
            read, write, _ = await asyncio.wait_for(
                self._transport_context.__aenter__(), timeout=CONNECT_TIMEOUT_SECONDS
            )
        except asyncio.CancelledError as e:
            # A failing transport cancels the waiter; the cause is in teardown.
            failure = find_transport_failure(await self._close_transport_context(e))
            if failure is not None and not isinstance(failure, asyncio.CancelledError):
                raise failure from e
            raise
        except (Exception, BaseExceptionGroup) as e:
            teardown = await self._close_transport_context(e)
            raise_connection_failure(
                f"Failed to connect to MCP server: {e}", e, teardown
            )
        self._set_streams(read=read, write=write)
        return self


def _session_transport(
    server: MCPServerHTTP, session: Optional[WorkflowSession]
) -> tuple[_SessionTransport, str]:
    transport = _SessionTransport(server.url, server.headers, session)
    return transport, MCPToolResolver._extract_server_name(server.url)


class _SessionResolver(MCPToolResolver):
    """Lists tools through :class:`_SessionTransport` for the current session."""

    @staticmethod
    def _create_transport(  # type: ignore[override]
        mcp_config: MCPServerConfig,
    ) -> tuple[_SessionTransport, str]:
        if not isinstance(mcp_config, MCPServerHTTP):
            raise ValueError(f"only MCPServerHTTP runs as the user: {mcp_config!r}")
        return _session_transport(mcp_config, _current_workflow_session())


class SessionMCPTool:
    """An MCP tool from an ``MCPServerHTTP`` that calls as the run's user.

    Run it inside an activity under
    :func:`diagrid.identity.workflow.workflow_session`.  When the sidecar
    refuses the run's session it raises that
    :class:`~diagrid.identity.errors.WorkflowSessionError`.
    """

    result_as_answer = False

    def __init__(self, tool: MCPNativeTool, server: MCPServerHTTP) -> None:
        self._tool = tool
        self._server = server
        self.name: str = tool.name
        self.description: str = tool.description
        self.args_schema: Any = tool.args_schema

    def __repr__(self) -> str:
        return f"SessionMCPTool({self.name!r})"

    @property
    def server(self) -> MCPServerHTTP:
        """The server config this tool was resolved from; never modified."""
        return self._server

    @property
    def original_tool_name(self) -> str:
        """The tool's name on its server."""
        return self._tool.original_tool_name

    def _new_client(self, session: Optional[WorkflowSession]) -> MCPClient:
        transport, _ = _session_transport(self._server, session)
        # CrewAI's tool-list cache is keyed by URL alone, so it is never used.
        return MCPClient(transport=transport, cache_tools_list=False)

    def _run(self, **kwargs: Any) -> Any:
        session = _current_workflow_session()
        call = MCPNativeTool(
            client_factory=lambda: self._new_client(session),
            tool_name=self._tool.original_tool_name,
            tool_schema={"description": self.description},
            server_name=self._tool.server_name,
            original_tool_name=self._tool.original_tool_name,
        )
        try:
            return call._run(**kwargs)
        except Exception as exc:
            refused = find_session_error(exc)
            if refused is not None:
                raise refused from None
            raise


def resolve_session_mcp_tools(agent: Any) -> List[SessionMCPTool]:
    """List the tools of each ``MCPServerHTTP`` in ``agent.mcps``.

    Call it under :func:`diagrid.identity.workflow.workflow_session`: the
    listing carries the run's session, so a server that requires a user
    shows that user's tools.  A server that refuses or fails the listing is
    skipped with a warning.  Other ``mcps`` entries are skipped.
    ``cache_tools_list`` is ignored: CrewAI's cache is shared across users.
    """
    resolver = _SessionResolver(agent=agent, logger=Logger(verbose=False))
    tools: List[SessionMCPTool] = []
    for server in getattr(agent, "mcps", None) or []:
        if not isinstance(server, MCPServerHTTP):
            logger.warning(
                "skipping MCP server %r: only MCPServerHTTP runs as the user",
                type(server).__name__,
            )
            continue
        # CrewAI caches a listing per URL for every caller in the process, so
        # with ``cache_tools_list`` one user's tools would be shown to another.
        uncached = server.model_copy(update={"cache_tools_list": False})
        try:
            listed = resolver.resolve([uncached])
        except Exception as exc:
            refused = find_session_error(exc)
            logger.warning("skipping MCP server %s: %s", server.url, refused or exc)
            continue
        for tool in listed:
            if isinstance(tool, MCPNativeTool):
                tools.append(SessionMCPTool(tool, server))
    return tools
