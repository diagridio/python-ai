# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Run Strands tool activities as the workflow run's user.

A shared ``MCPClient`` sends requests from a thread started long before the
activity, so it cannot carry the activity's session.  With an
``mcp_client_factory`` each MCP tool activity builds its own client from
``mcp_client_factory(DiagridIdentityAuth(session))`` and stops it after the call.  A 401 or 403 answered to the session fails the
activity as non-retryable; the workflow hands the model that as a tool error.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from dapr.ext.workflow import TaskFailedError
from dapr.ext.workflow._durabletask.task import NonRetryableError

from diagrid.identity.workflow import SESSION_PROPAGATION, WorkflowSession

if TYPE_CHECKING:
    from strands.tools.mcp import MCPClient

    from diagrid.identity.auth import DiagridIdentityAuth

logger = logging.getLogger(__name__)

McpClientFactory = Callable[["DiagridIdentityAuth"], "MCPClient"]

__all__ = ["SESSION_PROPAGATION", "McpClientFactory", "NonRetryableError"]


def require_mcp_client_factory_deps(
    mcp_client_factory: Optional[McpClientFactory],
) -> None:
    """Fail at construction, not on the first MCP call, when httpx2 is missing.

    Raises:
        ImportError: a factory was passed but the ``identity`` extra is not installed.
    """
    if mcp_client_factory is None:
        return
    try:
        import httpx2  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "mcp_client_factory needs httpx2; install it with "
            "'pip install diagrid[identity]'"
        ) from error


def _is_mcp_tool(tool: Any) -> bool:
    from strands.tools.mcp import MCPAgentTool

    return isinstance(tool, MCPAgentTool)


def warn_shared_mcp_tools(
    tools: Iterable[Any], session: Optional[WorkflowSession]
) -> None:
    """Warn, without credentials, for each MCP tool a session run cannot use as the user."""
    if session is None:
        return
    for tool in tools:
        if _is_mcp_tool(tool):
            logger.warning(
                "tool=%s | runs on a shared MCPClient, so its calls cannot act as "
                "the run's user; pass mcp_client_factory to build one per activity",
                tool.tool_name,
            )


async def _collect(stream: Any) -> list[Any]:
    return [event async for event in stream]


async def _run_on_own_client(
    tool: Any,
    tool_use: Any,
    session: Optional[WorkflowSession],
    factory: McpClientFactory,
) -> list[Any]:
    from strands.tools.mcp import MCPAgentTool

    from diagrid.agent.strands._session_auth import SessionAuth

    auth = SessionAuth(session)
    client = factory(auth)
    events: list[Any] = []
    rejected: Optional[int] = None
    try:
        await asyncio.to_thread(client.start)
        try:
            own = MCPAgentTool(
                tool.mcp_tool, client, tool.tool_name, getattr(tool, "timeout", None)
            )
            events = await _collect(own.stream(tool_use, {}))
        finally:
            # A refusal of the session teardown on stop must not discard a
            # call that already ran, so only refusals before it count.
            rejected = auth.rejected_status
            await asyncio.to_thread(client.stop, None, None, None)
    except Exception:
        rejected = auth.rejected_status if rejected is None else rejected
        if rejected is None:
            raise
    if rejected is not None:
        raise NonRetryableError(
            f"tool {tool.tool_name}: the call as the run's user was refused "
            f"(HTTP {rejected})"
        )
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
        NonRetryableError: a call as the run's user was refused (401 or 403).
    """
    if mcp_client_factory is not None and _is_mcp_tool(tool):
        return await _run_on_own_client(tool, tool_use, session, mcp_client_factory)
    warn_shared_mcp_tools([tool], session)
    return await _collect(tool.stream(tool_use, {}))


def session_error_result(error: TaskFailedError, tool_use_id: Any) -> dict[str, Any]:
    """The model-visible tool error for a session failure; re-raise any other."""
    if error.details.error_type != NonRetryableError.__name__:
        raise error
    return {
        "toolUseId": tool_use_id,
        "status": "error",
        "content": [{"text": f"Error: {error.details.message}"}],
    }
