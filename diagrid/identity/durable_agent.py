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
headers on each HTTP request its tool call makes, so reach every HTTP tool
the agent calls through the app's own sidecar.  A run without a user sends
neither, and no tool call ever sends the user's token.

To start a run on a user's behalf, run it through an ``AgentRunner`` whose
workflow client carries the start interceptor, inside
:func:`~diagrid.identity.acting_as`::

    from dapr_agents import AgentRunner
    from diagrid.identity import acting_as
    from diagrid.identity.start import workflow_client

    runner = AgentRunner(wf_client=workflow_client())
    with acting_as(user_token):
        await runner.run(agent, {"task": "..."})

The runner's client makes the start, so only ``StartInstance`` carries the
user's token; the runner's other calls, and the agent's own client, send none.
Open the block around the run only: a ``subscribe()`` or ``serve()``
called inside it could start later runs as that user.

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

_PERSISTENT_CONNECTIONS = "persistent_connections"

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
    session for its own run.  A persistent connection is one MCP session
    that runs share; refusing it keeps one user's calls out of a session
    another user's calls use, whatever the dapr-agents version does with it.
    The check runs once, on the clients as they are when this is called.

    The headers go on every HTTP request the agent's tool calls make: to MCP
    servers over SSE or streamable HTTP, through ``DaprHTTPClient``, and from
    any tool that reads ``get_tool_call_headers()``.  Reach each of those
    through the app's own sidecar.

    Raises:
        TypeError: A client has no ``persistent_connections`` setting, so is
            not an ``MCPClient``.
        SessionConfigurationError: A client has ``persistent_connections=True``.
    """
    for client in mcp_clients:
        if not hasattr(client, _PERSISTENT_CONNECTIONS):
            raise TypeError(
                "session_tool_call_headers takes MCPClient instances; got "
                f"{type(client).__name__}"
            )
        if getattr(client, _PERSISTENT_CONNECTIONS):
            raise SessionConfigurationError(
                "an MCPClient passed to session_tool_call_headers has "
                "persistent_connections=True, which lets runs share one MCP "
                "session; build it with persistent_connections=False"
            )
    return session_headers_from_start
