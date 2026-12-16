# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Turn the last event of a Strands tool stream into a tool result."""

from typing import Any, Optional

# The statuses a Strands ``ToolResult`` can carry. A bare dict counts as a tool
# result only with one of these, so a tool's own output that happens to have a
# ``status`` key is not mistaken for one.
TOOL_RESULT_STATUSES = frozenset({"success", "error"})


def _wrapped_result(event: Any) -> Optional[dict[str, Any]]:
    """Return the tool result an event wraps, or ``None`` if it wraps none.

    Strands has ended a tool stream with different shapes over its releases: a
    ``ToolResultEvent``, which is a dict ``{"type": "tool_result", "tool_result": ...}``,
    a dict with a ``toolResult`` key, or a bare tool result whose ``status`` is
    one of :data:`TOOL_RESULT_STATUSES`. A ``tool_result`` key counts only with
    ``type`` set to ``"tool_result"``, so a tool's raw output that happens to have
    that key is not mistaken for one.
    """
    if not isinstance(event, dict):
        return None
    if event.get("type") == "tool_result" and isinstance(
        event.get("tool_result"), dict
    ):
        return event["tool_result"]
    if isinstance(event.get("toolResult"), dict):
        return event["toolResult"]
    if event.get("status") in TOOL_RESULT_STATUSES:
        return event
    return None


def is_tool_result_event(event: Any) -> bool:
    """Return whether *event* is one of the tool result shapes Strands yields."""
    return _wrapped_result(event) is not None


def tool_result_from_event(event: Any, tool_use_id: str | None) -> dict[str, Any]:
    """Return the tool result that the last event of ``AgentTool.stream`` carries.

    An event that :func:`is_tool_result_event` accepts gives a copy of the
    result it carries, with *tool_use_id* filled in if it has no ``toolUseId``.
    Any other value is the tool's raw output and becomes the text of a
    successful result.

    Args:
        event: The last event the tool's stream yielded.
        tool_use_id: The ID of the tool use, for a result that carries none.

    Returns:
        A tool result with ``toolUseId``, ``status`` and ``content``.
    """
    result = _wrapped_result(event)
    if result is not None:
        copied = dict(result)
        copied.setdefault("toolUseId", tool_use_id)
        return copied
    return {
        "toolUseId": tool_use_id,
        "status": "success",
        "content": [{"text": str(event)}],
    }
