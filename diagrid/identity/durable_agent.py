# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tool calls of a dapr-agents ``DurableAgent`` that act as the run's user.

Pass the agent's MCP clients to :func:`session_tool_call_headers` and hand
the result to ``DurableAgent(tool_call_headers=...)``::

    from dapr_agents import DurableAgent
    from diagrid.identity.durable_agent import session_tool_call_headers

    agent = DurableAgent(
        ...,
        tools=mcp.get_all_tools(),
        tool_call_headers=session_tool_call_headers(mcp),
    )

Every ``run_tool`` activity of a run started on a user's behalf then sends the
run's ``x-diagrid-workflow-session`` and ``x-diagrid-workflow-execution``
headers on each HTTP request its tool call makes.  A run without a user sends
neither, and no tool call ever sends the user's token.

Needs dapr-agents 1.2.0 or later, the first release with ``tool_call_headers``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Protocol

from diagrid.identity.errors import SessionConfigurationError
from diagrid.identity.workflow import (
    SESSION_GRANT_TAG,
    _session_from_start,
    _session_headers,
)

__all__ = [
    "RunStart",
    "session_headers_from_start",
    "session_tool_call_headers",
]


class RunStart(Protocol):
    """What a run's start event records: dapr-agents' ``WorkflowRunStart``.

    Matched by shape, so this module imports nothing from dapr-agents.
    """

    @property
    def execution_id(self) -> str: ...

    @property
    def tags(self) -> Mapping[str, str]: ...


def session_headers_from_start(start: RunStart) -> Dict[str, str]:
    """The session headers for a tool call of the run that *start* describes.

    Empty when the run has no session grant, and also, after a one-time
    warning, when its start event has a grant but no execution ID.
    """
    session = _session_from_start(
        start.tags.get(SESSION_GRANT_TAG, ""), start.execution_id
    )
    return _session_headers(session) if session is not None else {}


def session_tool_call_headers(
    *mcp_clients: Any,
) -> Callable[[RunStart], Dict[str, str]]:
    """Check the agent's MCP clients and return :func:`session_headers_from_start`.

    Pass every ``MCPClient`` whose tools the agent uses.  Each must keep
    ``persistent_connections=False``, so every tool call opens its own MCP
    session carrying its own run's headers.  A persistent connection is one
    MCP session shared by every run, and so by every user.

    The headers go to every HTTP MCP server these clients call, so reach each
    server through the app's own sidecar.

    Raises:
        SessionConfigurationError: A client has ``persistent_connections=True``.
    """
    if any(getattr(client, "persistent_connections", False) for client in mcp_clients):
        raise SessionConfigurationError(
            "an MCPClient passed to session_tool_call_headers has "
            "persistent_connections=True, which shares one MCP session between "
            "users; build it with persistent_connections=False"
        )
    return session_headers_from_start
