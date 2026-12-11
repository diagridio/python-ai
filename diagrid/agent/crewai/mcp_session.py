# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP tools that call their server as the run's user.

CrewAI's ``MCPServerHTTP`` takes only a static ``headers`` dict.  Each
:class:`SessionMCPTool` call copies the server config, merges in
:func:`diagrid.identity.auth.workflow_session_headers` for the activity's
workflow session, and builds a fresh MCP client from the copy.  The user's
config is never changed, so concurrent runs never see each other's headers.

Needs the ``identity`` extra: ``pip install 'diagrid[crewai,identity]'``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from crewai.mcp.client import MCPClient
from crewai.mcp.config import MCPServerHTTP
from crewai.mcp.exceptions import AUTH_STATUS_CODES, find_http_status
from crewai.mcp.tool_resolver import MCPToolResolver
from crewai.tools.mcp_native_tool import MCPNativeTool

from diagrid.identity.auth import CREDENTIAL_HEADERS, workflow_session_headers

from .workflow import WorkflowSessionError

logger = logging.getLogger(__name__)

_CREDENTIAL_NAMES = frozenset(name.lower() for name in CREDENTIAL_HEADERS)

__all__ = [
    "SessionMCPTool",
    "WorkflowSessionError",
    "resolve_session_mcp_tools",
    "session_server_config",
]


def session_server_config(server: MCPServerHTTP) -> MCPServerHTTP:
    """A copy of *server* whose headers carry the current workflow session.

    Credential headers set on *server* are dropped, so the call sends the
    session of the activity it runs in, or no credential at all.
    """
    headers: Dict[str, str] = {
        name: value
        for name, value in (server.headers or {}).items()
        if name.lower() not in _CREDENTIAL_NAMES
    }
    headers.update(workflow_session_headers(server.url))
    return server.model_copy(update={"headers": headers})


def _new_client(server: MCPServerHTTP) -> MCPClient:
    transport, _ = MCPToolResolver._create_transport(server)
    return MCPClient(transport=transport, cache_tools_list=server.cache_tools_list)


def _is_auth_refusal(exc: BaseException) -> bool:
    return find_http_status(exc) in AUTH_STATUS_CODES


class SessionMCPTool:
    """An MCP tool from an ``MCPServerHTTP`` that calls as the run's user.

    Run it inside an activity under
    :func:`diagrid.identity.workflow.workflow_session`.  A 401 or 403 from
    the server raises :class:`WorkflowSessionError`.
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

    def _run(self, **kwargs: Any) -> Any:
        server = session_server_config(self._server)
        call = MCPNativeTool(
            client_factory=lambda: _new_client(server),
            tool_name=self._tool.original_tool_name,
            tool_schema={"description": self.description},
            server_name=self._tool.server_name,
            original_tool_name=self._tool.original_tool_name,
        )
        try:
            return call._run(**kwargs)
        except Exception as exc:
            if _is_auth_refusal(exc):
                raise WorkflowSessionError(
                    f"MCP tool {self._tool.original_tool_name} was refused: the "
                    "server did not accept this run's user session"
                ) from exc
            raise


def resolve_session_mcp_tools(agent: Any) -> List[SessionMCPTool]:
    """List the tools of each ``MCPServerHTTP`` in ``agent.mcps``.

    Call it under :func:`diagrid.identity.workflow.workflow_session`: the
    listing carries the run's session, so a server that requires a user
    shows that user's tools.  A server that refuses or fails the listing is
    skipped with a warning.  Other ``mcps`` entries are skipped.
    """
    tools: List[SessionMCPTool] = []
    for server in getattr(agent, "mcps", None) or []:
        if not isinstance(server, MCPServerHTTP):
            logger.warning(
                "skipping MCP server %r: only MCPServerHTTP runs as the user",
                type(server).__name__,
            )
            continue
        try:
            listed = agent.get_mcp_tools([session_server_config(server)])
        except Exception as exc:
            logger.warning("skipping MCP server %s: %s", server.url, exc)
            continue
        for tool in listed:
            if isinstance(tool, MCPNativeTool):
                tools.append(SessionMCPTool(tool, server))
    return tools
