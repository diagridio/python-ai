# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Run Strands tool activities as the workflow run's user.

A shared ``MCPClient`` sends requests from a thread started long before the
activity, so it cannot carry the activity's session.  Each MCP tool activity
instead builds its own client, bound to the session, and stops it after the
call:

- a tool listed by :func:`diagrid.agent.strands.mcp_client` gets a client to
  its own server, from :meth:`SidecarMCPClient.for_session`;
- any other MCP tool gets ``mcp_client_factory(DiagridIdentityAuth(session))``
  when a factory is set, else runs on its shared client with a warning.

Build a factory's client on :class:`diagrid.identity.http.AsyncClient`: it
raises a :class:`WorkflowSessionError` when the sidecar refuses the session,
and the activity then fails as non-retryable with the model-visible text from
:func:`map_session_error`, which the workflow hands the model as a tool error.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from dapr.ext.workflow import TaskFailedError

# dapr 1.19.0 defines NonRetryableError only in this private module and does
# not re-export it from dapr.ext.workflow; move to the public name once it does.
from dapr.ext.workflow._durabletask.task import NonRetryableError

from diagrid.agent.strands.tool_result import (
    is_tool_result_event,
    tool_result_from_event,
)
from diagrid.identity.errors import WorkflowSessionError
from diagrid.identity.workflow import (
    SESSION_PROPAGATION,
    WorkflowSession,
    map_session_error,
)

if TYPE_CHECKING:
    from strands.tools.mcp import MCPClient

    from diagrid.identity.auth import DiagridIdentityAuth

logger = logging.getLogger(__name__)

McpClientFactory = Callable[["DiagridIdentityAuth"], "MCPClient"]

IDENTITY_EXTRA_MODULE = "httpx2"

# Every tool_error from map_session_error starts with this, so a tool's own
# NonRetryableError is not mistaken for a session refusal.
SESSION_REFUSAL_PREFIX = "Tool call refused ("

__all__ = [
    "SESSION_PROPAGATION",
    "McpClientFactory",
    "NonRetryableError",
    "require_identity_extra",
]


def require_identity_extra(mcp_client_factory: Optional[McpClientFactory]) -> None:
    """Fail at construction, not on the first tool call, without the identity extra.

    Raises:
        ImportError: *mcp_client_factory* is set and ``diagrid[identity]`` is
            not installed.
    """
    if mcp_client_factory is not None:
        _require_identity_extra("mcp_client_factory")


def _require_identity_extra(feature: str) -> None:
    """Raise :class:`ImportError` naming *feature* without the identity extra."""
    if importlib.util.find_spec(IDENTITY_EXTRA_MODULE) is None:
        raise ImportError(
            f"{feature} needs the identity extra: pip install 'diagrid[identity]'"
        )


def _is_mcp_tool(tool: Any) -> bool:
    from strands.tools.mcp import MCPAgentTool

    return isinstance(tool, MCPAgentTool)


PER_ACTIVITY_HINT = (
    "list it with mcp_client() or pass mcp_client_factory to build one per activity"
)
WHOLE_AGENT_HINT = "run the agent with DurableAgent to call each MCP tool as the user"


def warn_shared_mcp_tools(
    tools: Iterable[Any],
    session: Optional[WorkflowSession],
    hint: str = PER_ACTIVITY_HINT,
) -> None:
    """Warn, without credentials, for each MCP tool a session run cannot use as the user.

    *hint* says how to fix it on the caller's path.
    """
    if session is None:
        return
    for tool in tools:
        if _is_mcp_tool(tool):
            logger.warning(
                "tool=%s | runs on a shared MCPClient, so its calls cannot act as "
                "the run's user; %s",
                tool.tool_name,
                hint,
            )


def _session_error_in(error: BaseException) -> Optional[WorkflowSessionError]:
    """The :class:`WorkflowSessionError` behind *error*, else ``None``.

    Strands wraps a transport failure in its own errors and anyio's exception
    groups, so this walks causes, contexts and group members.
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


def _succeeded(events: list[Any]) -> bool:
    """Whether the last event is a tool result that did not fail."""
    if not events or not is_tool_result_event(events[-1]):
        return False
    return tool_result_from_event(events[-1], None).get("status") != "error"


async def _collect(stream: Any) -> list[Any]:
    return [event async for event in stream]


def _session_client(
    tool: Any,
    session: Optional[WorkflowSession],
    factory: Optional[McpClientFactory],
) -> Optional[MCPClient]:
    """A new client for MCP *tool*, bound to *session*, else ``None``.

    A tool listed by :func:`~diagrid.agent.strands.mcp_client` gets a client
    to its own server; any other gets one from *factory*, when set.
    """
    from diagrid.agent.strands.mcp import SidecarMCPClient

    listed_by = getattr(tool, "mcp_client", None)
    if isinstance(listed_by, SidecarMCPClient):
        return listed_by.for_session(session)
    if factory is None:
        return None
    from diagrid.identity.auth import DiagridIdentityAuth

    return factory(DiagridIdentityAuth(session))


async def _run_on_own_client(tool: Any, tool_use: Any, client: MCPClient) -> list[Any]:
    from strands.tools.mcp import MCPAgentTool

    try:
        await asyncio.to_thread(client.start)
    except Exception as e:
        refused = _session_error_in(e)
        if refused is None:
            raise
        raise map_session_error(refused).activity_failure from None

    events: list[Any] = []
    try:
        own = MCPAgentTool(
            tool.mcp_tool, client, tool.tool_name, getattr(tool, "timeout", None)
        )
        events = await _collect(own.stream(tool_use, {}))
    finally:
        # Strands turns a refused call into an error result and keeps the
        # cause until stop, which raises it.  A call that already succeeded
        # keeps its result, even if the session teardown is then refused.
        try:
            await asyncio.to_thread(client.stop, None, None, None)
        except Exception as e:
            refused = _session_error_in(e)
            if refused is None or _succeeded(events):
                logger.warning(
                    "tool=%s | stopping its MCP client failed: %s",
                    tool.tool_name,
                    type(refused or e).__name__,
                )
            else:
                raise map_session_error(refused).activity_failure from None
    return events


async def run_tool(
    tool: Any,
    tool_use: Any,
    session: Optional[WorkflowSession],
    mcp_client_factory: Optional[McpClientFactory] = None,
) -> list[Any]:
    """Stream *tool* for one activity and return its events.

    Call it inside ``workflow_session(ctx)`` and pass the session it yields.

    Raises:
        NonRetryableError: the sidecar refused the run's session.
    """
    if _is_mcp_tool(tool):
        client = _session_client(tool, session, mcp_client_factory)
        if client is not None:
            return await _run_on_own_client(tool, tool_use, client)
    warn_shared_mcp_tools([tool], session)
    try:
        return await _collect(tool.stream(tool_use, {}))
    except Exception as error:
        refused = _session_error_in(error)
        if refused is None:
            raise
        raise map_session_error(refused).activity_failure from None


def session_error_result(error: TaskFailedError, tool_use_id: Any) -> dict[str, Any]:
    """The model-visible tool error for a session refusal; re-raise any other.

    Only a ``NonRetryableError`` whose message is the ``tool_error`` text of
    :func:`map_session_error` counts, so the text shown never holds the grant.
    A tool's own ``NonRetryableError`` is re-raised.
    """
    details = error.details
    if details.error_type != NonRetryableError.__name__ or not (
        details.message or ""
    ).startswith(SESSION_REFUSAL_PREFIX):
        raise error
    return {
        "toolUseId": tool_use_id,
        "status": "error",
        "content": [{"text": error.details.message}],
    }
