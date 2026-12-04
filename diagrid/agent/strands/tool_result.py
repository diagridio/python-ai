# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Turn the last event of a Strands tool stream into a tool result."""

from typing import Any


def tool_result_from_event(event: Any, tool_use_id: str | None) -> dict[str, Any]:
    """Return the tool result that the last event of ``AgentTool.stream`` carries.

    Strands has ended a tool stream with different shapes over its releases: a
    ``ToolResultEvent``, which is a dict ``{"type": "tool_result", "tool_result": ...}``,
    a dict with a ``toolResult`` key, or a bare tool result with a ``status`` key.
    Any other value is the tool's raw output and becomes the text of a
    successful result.

    Args:
        event: The last event the tool's stream yielded.
        tool_use_id: The ID of the tool use, for a result built from raw output.

    Returns:
        A tool result with ``toolUseId``, ``status`` and ``content``.
    """
    if isinstance(event, dict):
        if isinstance(event.get("tool_result"), dict):
            return dict(event["tool_result"])
        if isinstance(event.get("toolResult"), dict):
            return dict(event["toolResult"])
        if "status" in event:
            return dict(event)
    return {
        "toolUseId": tool_use_id,
        "status": "success",
        "content": [{"text": str(event)}],
    }
