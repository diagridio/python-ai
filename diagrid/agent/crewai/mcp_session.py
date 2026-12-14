# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP tools that call their server as the run's user.

CrewAI's HTTP and SSE transports send a fixed ``headers`` dict through a
client that follows redirects with those headers attached.  Here every listing
and every tool call to an ``MCPServerHTTP`` or ``MCPServerSSE`` instead opens a
fresh transport on
:func:`diagrid.identity.http.AsyncClient`, bound to the activity's workflow
session.  That client sends the session only to the sidecar and only while a
request stays on the origin first called, drops any credential header set on
the server config, and raises a
:class:`~diagrid.identity.errors.WorkflowSessionError` when the sidecar
refuses the session.  The user's config is never changed, and concurrent runs
never share a client.  Stdio servers and plain string references cannot carry
a session, so they are skipped with a warning.

Over SSE, a session refused on the event stream raises as over HTTP, but mcp's
``sse_client`` logs and drops an error on a message post.  A session refused
there surfaces as CrewAI's MCP timeout, an ordinary tool failure, not as a
``WorkflowSessionError``.  A message endpoint outside the directory of the URL
the client connected to, such as a stock FastMCP server's ``/messages/``
behind ``/v1.0/invoke/<app>/method/sse``, is never sent to: it is logged, and
a tool call raises :class:`MisroutedEndpointError` once CrewAI's MCP timeout
ends it.

Needs the ``identity`` extra: ``pip install 'diagrid[crewai,identity]'``.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable, List, Optional, Union
from urllib.parse import urljoin, urlsplit

import httpx2
from crewai.mcp.client import MCPClient
from crewai.mcp.config import MCPServerConfig, MCPServerHTTP, MCPServerSSE
from crewai.mcp.exceptions import find_transport_failure, raise_connection_failure
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.mcp.transports.base import TransportType
from crewai.mcp.transports.http import HTTPTransport
from crewai.tools.mcp_native_tool import MCPNativeTool
from crewai.utilities.logger import Logger
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from typing_extensions import Self

from diagrid.identity.auth import DiagridIdentityAuth
from diagrid.identity.errors import WorkflowSessionError
from diagrid.identity.http import AsyncClient
from diagrid.identity.workflow import WorkflowSession, _current_workflow_session

logger = logging.getLogger(__name__)

# The limits mcp's own HTTP client factory applies.
CONNECT_TIMEOUT_SECONDS = 30.0
HTTP_TIMEOUT_SECONDS = 30.0
SSE_READ_TIMEOUT_SECONDS = 300.0

# The ``mcps`` entries that can call as the user: both reach a URL over HTTP.
_SessionServer = Union[MCPServerHTTP, MCPServerSSE]
_SESSION_SERVER_TYPES = (MCPServerHTTP, MCPServerSSE)
_SESSION_SERVER_NAMES = "MCPServerHTTP and MCPServerSSE"
_Streams = tuple[Any, Any]

__all__ = [
    "MisroutedEndpointError",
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


def _identity_client(
    headers: Optional[dict[str, Any]],
    session: Optional[WorkflowSession],
    **kwargs: Any,
) -> httpx2.AsyncClient:
    return AsyncClient(
        auth=DiagridIdentityAuth(session),
        headers=headers,
        follow_redirects=True,
        timeout=httpx2.Timeout(HTTP_TIMEOUT_SECONDS, read=SSE_READ_TIMEOUT_SECONDS),
        **kwargs,
    )


@asynccontextmanager
async def _http_streams(
    url: str, headers: dict[str, str], session: Optional[WorkflowSession]
) -> AsyncIterator[_Streams]:
    # streamable_http_client leaves a client it is given open, so close it here.
    async with _identity_client(headers, session) as http:
        # mcp 1.x annotates http_client as httpx.AsyncClient; 2.x uses httpx2.
        async with streamable_http_client(
            url,
            http_client=http,  # type: ignore[arg-type,unused-ignore]
        ) as (read, write, _):
            yield read, write


class MisroutedEndpointError(ValueError):
    """An SSE server named a message endpoint outside the URL it was reached at.

    Behind service invocation that URL is
    ``http://<sidecar>/v1.0/invoke/<app>/method/<path>``, and the sidecar
    routes only paths under its directory.  A stock FastMCP server names
    ``/messages/``, which resolves to the sidecar's root instead.
    """


def _message_prefix(url: str) -> str:
    """The path a message endpoint must stay under: *url*'s directory."""
    return urlsplit(urljoin(url, ".")).path


def _endpoint_check(
    url: str, misrouted: Optional[List[MisroutedEndpointError]]
) -> Callable[[httpx2.Request], Awaitable[None]]:
    prefix = _message_prefix(url)

    async def check(request: httpx2.Request) -> None:
        # sse_client only POSTs, to the endpoint the server named.
        if request.method != "POST" or request.url.path.startswith(prefix):
            return
        error = MisroutedEndpointError(
            f"MCP server {url} names its message endpoint {request.url.path}, "
            f"outside {prefix}: have the server name its message endpoint "
            f"under {prefix}"
        )
        # sse_client logs and drops an error on a message post, so record it
        # for the tool call to raise instead of CrewAI's MCP timeout.
        logger.error("%s", error)
        if misrouted is not None:
            misrouted.append(error)
        raise error

    return check


@asynccontextmanager
async def _sse_streams(
    url: str,
    headers: dict[str, str],
    session: Optional[WorkflowSession],
    misrouted: Optional[List[MisroutedEndpointError]] = None,
) -> AsyncIterator[_Streams]:
    check = _endpoint_check(url, misrouted)

    def client_factory(
        headers: Optional[dict[str, Any]] = None,
        timeout: Any = None,
        auth: Any = None,
    ) -> httpx2.AsyncClient:
        # sse_client passes an httpx timeout and no auth; the identity client
        # brings its own of both.  sse_client closes the client it opens.
        return _identity_client(headers, session, event_hooks={"request": [check]})

    async with sse_client(
        url,
        headers=headers or None,
        # mcp 1.x annotates the factory as returning httpx.AsyncClient.
        httpx_client_factory=client_factory,  # type: ignore[arg-type,unused-ignore]
    ) as streams:
        yield streams


class _SessionTransport(HTTPTransport):
    """CrewAI's HTTP transport, sending through an identity client."""

    def __init__(
        self,
        url: str,
        headers: Optional[dict[str, str]],
        session: Optional[WorkflowSession],
        misrouted: Optional[List[MisroutedEndpointError]] = None,
    ) -> None:
        super().__init__(url=url, headers=headers)
        self._session = session
        self._misrouted = misrouted

    def _open_streams(self) -> AbstractAsyncContextManager[_Streams]:
        return _http_streams(self.url, self.headers, self._session)

    async def connect(self) -> Self:
        if self._connected:
            return self
        self._transport_context = self._open_streams()
        try:
            read, write = await asyncio.wait_for(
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


class _SessionSSETransport(_SessionTransport):
    """The SSE counterpart of :class:`_SessionTransport`.

    mcp's SSE client posts each message to the endpoint the server names, and
    refuses one on another origin, so the session never leaves the sidecar.
    One outside the connected URL's directory is refused here, before it is
    sent, and added to *misrouted*.
    """

    @property
    def transport_type(self) -> TransportType:
        return TransportType.SSE

    def _open_streams(self) -> AbstractAsyncContextManager[_Streams]:
        return _sse_streams(self.url, self.headers, self._session, self._misrouted)


def _session_transport(
    server: _SessionServer,
    session: Optional[WorkflowSession],
    misrouted: Optional[List[MisroutedEndpointError]] = None,
) -> tuple[_SessionTransport, str]:
    cls = (
        _SessionSSETransport if isinstance(server, MCPServerSSE) else _SessionTransport
    )
    transport = cls(server.url, server.headers, session, misrouted)
    return transport, MCPToolResolver._extract_server_name(server.url)


class _SessionResolver(MCPToolResolver):
    """Lists tools through :class:`_SessionTransport` for the current session."""

    @staticmethod
    def _create_transport(  # type: ignore[override]
        mcp_config: MCPServerConfig,
    ) -> tuple[_SessionTransport, str]:
        if not isinstance(mcp_config, _SESSION_SERVER_TYPES):
            raise ValueError(
                f"only {_SESSION_SERVER_NAMES} run as the user: {mcp_config!r}"
            )
        return _session_transport(mcp_config, _current_workflow_session())


class SessionMCPTool:
    """An MCP tool from an HTTP or SSE server, called as the run's user.

    Run it inside an activity under
    :func:`diagrid.identity.workflow.workflow_session`.  When the sidecar
    refuses the run's session it raises that
    :class:`~diagrid.identity.errors.WorkflowSessionError`.
    """

    result_as_answer = False

    def __init__(self, tool: MCPNativeTool, server: _SessionServer) -> None:
        self._tool = tool
        self._server = server
        self.name: str = tool.name
        self.description: str = tool.description
        self.args_schema: Any = tool.args_schema

    def __repr__(self) -> str:
        return f"SessionMCPTool({self.name!r})"

    @property
    def server(self) -> _SessionServer:
        """The server config this tool was resolved from; never modified."""
        return self._server

    @property
    def original_tool_name(self) -> str:
        """The tool's name on its server."""
        return self._tool.original_tool_name

    def _new_client(
        self,
        session: Optional[WorkflowSession],
        misrouted: Optional[List[MisroutedEndpointError]] = None,
    ) -> MCPClient:
        transport, _ = _session_transport(self._server, session, misrouted)
        # CrewAI's tool-list cache is keyed by URL alone, so it is never used.
        return MCPClient(transport=transport, cache_tools_list=False)

    def _run(self, **kwargs: Any) -> Any:
        session = _current_workflow_session()
        misrouted: List[MisroutedEndpointError] = []
        call = MCPNativeTool(
            client_factory=lambda: self._new_client(session, misrouted),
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
            if misrouted:
                # The call failed on CrewAI's timeout; this is why.
                raise misrouted[0] from exc
            raise


def resolve_session_mcp_tools(agent: Any) -> List[SessionMCPTool]:
    """List the tools of each HTTP and SSE server in ``agent.mcps``.

    Call it under :func:`diagrid.identity.workflow.workflow_session`: the
    listing carries the run's session, so a server that requires a user
    shows that user's tools.  A server that refuses or fails the listing is
    skipped with a warning.  Other ``mcps`` entries, stdio servers and string
    references, are skipped with a warning.
    ``cache_tools_list`` is ignored: CrewAI's cache is shared across users.
    """
    resolver = _SessionResolver(agent=agent, logger=Logger(verbose=False))
    tools: List[SessionMCPTool] = []
    for server in getattr(agent, "mcps", None) or []:
        if not isinstance(server, _SESSION_SERVER_TYPES):
            logger.warning(
                "skipping MCP server %r: only %s run as the user",
                type(server).__name__,
                _SESSION_SERVER_NAMES,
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
