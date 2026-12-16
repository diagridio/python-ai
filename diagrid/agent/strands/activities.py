# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Dapr Tool Activities - Register Strands tools as Dapr workflow activities.

This module provides utilities for registering Strands tools as Dapr workflow
activities, enabling durable execution and replay.
"""

import logging
from dataclasses import dataclass
from typing import Any, TypeVar

from strands.types.tools import AgentTool, ToolUse

from diagrid.agent.strands.session import (
    McpClientFactory,
    require_identity_extra,
    run_tool,
)
from diagrid.agent.strands.tool_result import tool_result_from_event
from diagrid.identity.workflow import workflow_session

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class DaprToolActivity:
    """Represents a Strands tool registered as a Dapr activity.

    This class wraps a Strands tool and provides the interface needed
    for Dapr workflow activity execution.

    Attributes:
        tool: The underlying Strands AgentTool
        activity_name: The Dapr activity name
        retry_policy: Optional retry policy for the activity
        mcp_client_factory: Builds a per-activity, session-bound ``MCPClient``
    """

    tool: AgentTool
    activity_name: str
    retry_policy: Any | None = None
    mcp_client_factory: McpClientFactory | None = None

    @property
    def tool_name(self) -> str:
        """The Strands tool name."""
        return self.tool.tool_name

    async def execute(self, ctx: Any, input_data: dict) -> dict:  # type: ignore[type-arg]
        """Execute the tool as a Dapr activity.

        Runs as the run's user: schedule with ``propagation=SESSION_PROPAGATION``.

        Args:
            ctx: The Dapr activity context
            input_data: The activity input containing tool_use data

        Returns:
            The tool result as a dict
        """
        tool_use: ToolUse = input_data.get("tool_use", {})

        logger.debug(
            "activity=%s tool=%s | executing tool activity",
            self.activity_name,
            self.tool_name,
        )

        # Execute the tool - let exceptions propagate for Dapr retry
        result_content: list[dict[str, Any]] = []
        event: Any = None

        with workflow_session(ctx) as session:
            events = await run_tool(
                self.tool, tool_use, session, self.mcp_client_factory
            )
        for event in events:
            # Collect results from the tool stream
            if isinstance(event, dict):
                if isinstance(event.get("tool_result"), dict) or isinstance(
                    event.get("toolResult"), dict
                ):
                    tool_result = tool_result_from_event(event, None)
                    return {
                        "status": tool_result.get("status", "success"),
                        "content": tool_result.get("content", []),
                    }
                elif "text" in event:
                    result_content.append({"text": event["text"]})
                elif "result" in event:
                    result_content.append({"text": str(event["result"])})

        # If we got content from streaming, return it
        if result_content:
            return {"status": "success", "content": result_content}

        # Handle final event
        if event is not None:
            return {
                "status": "success",
                "content": [{"text": str(event)}],
            }

        return {"status": "success", "content": [{"text": "Tool completed"}]}


def create_tool_activity(
    tool: AgentTool,
    activity_prefix: str = "strands_tool_",
    retry_policy: Any | None = None,
    mcp_client_factory: McpClientFactory | None = None,
) -> DaprToolActivity:
    """Create a Dapr activity wrapper for a Strands tool.

    Args:
        tool: The Strands AgentTool to wrap
        activity_prefix: Prefix for the activity name
        retry_policy: Optional Dapr retry policy
        mcp_client_factory: Builds a per-activity, session-bound ``MCPClient``

    Returns:
        A DaprToolActivity instance
    """
    require_identity_extra(mcp_client_factory)
    activity_name = f"{activity_prefix}{tool.tool_name}"

    return DaprToolActivity(
        tool=tool,
        activity_name=activity_name,
        retry_policy=retry_policy,
        mcp_client_factory=mcp_client_factory,
    )


def register_tool_activities(
    workflow_runtime: Any,
    tools: list[AgentTool],
    activity_prefix: str = "strands_tool_",
    retry_policy: Any | None = None,
    mcp_client_factory: McpClientFactory | None = None,
) -> list[DaprToolActivity]:
    """Register multiple Strands tools as Dapr workflow activities.

    This function creates and registers Dapr activities for each tool,
    enabling them to be called from within workflows.

    Example:
        ```python
        from dapr.ext.workflow import WorkflowRuntime
        from diagrid.agent.strands import register_tool_activities
        from strands import tool

        @tool
        def search(query: str) -> str:
            '''Search the web.'''
            return f"Results for: {query}"

        @tool
        def calculate(expression: str) -> float:
            '''Evaluate a math expression.'''
            return eval(expression)

        runtime = WorkflowRuntime()
        activities = register_tool_activities(
            runtime,
            [search, calculate],
        )
        ```

    Args:
        workflow_runtime: The Dapr WorkflowRuntime instance
        tools: List of Strands tools to register
        activity_prefix: Prefix for activity names
        retry_policy: Optional default retry policy for all activities
        mcp_client_factory: Builds a per-activity, session-bound ``MCPClient``

    Returns:
        List of registered DaprToolActivity instances
    """
    registered: list[DaprToolActivity] = []

    for tool in tools:
        # Handle both decorated functions and AgentTool instances
        if hasattr(tool, "tool_name"):
            agent_tool = tool
        elif hasattr(tool, "__wrapped__"):
            # Decorated function - get the AgentTool wrapper
            agent_tool = tool
        else:
            logger.warning(
                "tool=%s | skipping - not a valid AgentTool",
                getattr(tool, "__name__", str(tool)),
            )
            continue

        activity = create_tool_activity(
            tool=agent_tool,
            activity_prefix=activity_prefix,
            retry_policy=retry_policy,
            mcp_client_factory=mcp_client_factory,
        )

        # Register with Dapr
        workflow_runtime.activity(name=activity.activity_name)(activity.execute)

        registered.append(activity)

        logger.debug(
            "tool=%s activity=%s | registered tool activity",
            activity.tool_name,
            activity.activity_name,
        )

    logger.info(
        "activities=%d | registered tool activities with Dapr",
        len(registered),
    )

    return registered


class ToolActivityRegistry:
    """Registry for managing tool activities.

    This class provides a centralized way to manage tool activities
    and their registration with Dapr.

    Example:
        ```python
        registry = ToolActivityRegistry(activity_prefix="my_agent_")

        # Add tools
        registry.add(search_tool)
        registry.add(calculate_tool)

        # Register all with Dapr
        registry.register_all(workflow_runtime)

        # Get activity by tool name
        activity = registry.get("search")
        ```
    """

    def __init__(
        self,
        activity_prefix: str = "strands_tool_",
        default_retry_policy: Any | None = None,
        mcp_client_factory: McpClientFactory | None = None,
    ) -> None:
        """Initialize the registry.

        Args:
            activity_prefix: Prefix for activity names
            default_retry_policy: Default retry policy for activities
            mcp_client_factory: Builds a per-activity, session-bound ``MCPClient``
        """
        require_identity_extra(mcp_client_factory)
        self.activity_prefix = activity_prefix
        self.default_retry_policy = default_retry_policy
        self.mcp_client_factory = mcp_client_factory
        self._activities: dict[str, DaprToolActivity] = {}

    def add(
        self,
        tool: AgentTool,
        retry_policy: Any | None = None,
    ) -> DaprToolActivity:
        """Add a tool to the registry.

        Args:
            tool: The Strands AgentTool to add
            retry_policy: Optional retry policy (overrides default)

        Returns:
            The created DaprToolActivity
        """
        activity = create_tool_activity(
            tool=tool,
            activity_prefix=self.activity_prefix,
            retry_policy=retry_policy or self.default_retry_policy,
            mcp_client_factory=self.mcp_client_factory,
        )

        self._activities[activity.tool_name] = activity
        return activity

    def get(self, tool_name: str) -> DaprToolActivity | None:
        """Get an activity by tool name.

        Args:
            tool_name: The Strands tool name

        Returns:
            The DaprToolActivity or None if not found
        """
        return self._activities.get(tool_name)

    def get_activity_name(self, tool_name: str) -> str | None:
        """Get the Dapr activity name for a tool.

        Args:
            tool_name: The Strands tool name

        Returns:
            The Dapr activity name or None if not found
        """
        activity = self.get(tool_name)
        return activity.activity_name if activity else None

    @property
    def activities(self) -> list[DaprToolActivity]:
        """All registered activities."""
        return list(self._activities.values())

    @property
    def activity_names(self) -> list[str]:
        """All registered activity names."""
        return [a.activity_name for a in self._activities.values()]

    def register_all(self, workflow_runtime: Any) -> None:
        """Register all activities with a Dapr workflow runtime.

        Args:
            workflow_runtime: The Dapr WorkflowRuntime instance
        """
        for activity in self._activities.values():
            workflow_runtime.activity(name=activity.activity_name)(activity.execute)

        logger.info(
            "activities=%d | registered all tool activities",
            len(self._activities),
        )

    def clear(self) -> None:
        """Clear all registered activities."""
        self._activities.clear()
