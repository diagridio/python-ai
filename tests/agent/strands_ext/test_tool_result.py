# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The tool result read from the last event of a Strands tool stream."""

import asyncio
from typing import Any

import pytest

from strands import tool

from diagrid.agent.strands.activities import create_tool_activity
from diagrid.agent.strands.tool_result import (
    is_tool_result_event,
    tool_result_from_event,
)

from ._session_helpers import ActivityCtx


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _last_event(tool_use_id: str = "tooluse_1") -> Any:
    async def run() -> Any:
        last = None
        async for event in add.stream(
            {"name": "add", "toolUseId": tool_use_id, "input": {"a": 1, "b": 2}}, {}
        ):
            last = event
        return last

    return asyncio.run(run())


def test_real_tool_stream_gives_the_tool_result_not_its_repr() -> None:
    result = tool_result_from_event(_last_event(), "tooluse_1")

    assert result == {
        "toolUseId": "tooluse_1",
        "status": "success",
        "content": [{"text": "3"}],
    }


def test_tool_result_event_shape() -> None:
    event = {
        "type": "tool_result",
        "tool_result": {
            "toolUseId": "t1",
            "status": "error",
            "content": [{"text": "boom"}],
        },
    }

    assert tool_result_from_event(event, "t1") == {
        "toolUseId": "t1",
        "status": "error",
        "content": [{"text": "boom"}],
    }


def test_tool_result_key_shape() -> None:
    event = {
        "toolResult": {"toolUseId": "t1", "status": "success", "content": []},
    }

    assert tool_result_from_event(event, "t1") == {
        "toolUseId": "t1",
        "status": "success",
        "content": [],
    }


def test_bare_tool_result_shape() -> None:
    event = {"toolUseId": "t1", "status": "success", "content": [{"text": "ok"}]}

    assert tool_result_from_event(event, "t1") == event


@pytest.mark.parametrize(
    "event",
    [
        {"type": "tool_result", "tool_result": {"status": "success", "content": []}},
        {"toolResult": {"status": "success", "content": []}},
        {"status": "error", "content": []},
    ],
)
def test_is_tool_result_event_accepts_every_shape(event: Any) -> None:
    assert is_tool_result_event(event)


@pytest.mark.parametrize(
    "event",
    [
        42,
        "done",
        None,
        {"text": "partial"},
        {"type": "tool_result", "tool_result": "not a dict"},
        {"tool_result": {"status": "success", "content": []}},
        {"status": "ok", "items": [1, 2]},
    ],
)
def test_is_tool_result_event_rejects_other_values(event: Any) -> None:
    assert not is_tool_result_event(event)


def test_missing_tool_use_id_is_filled_in_without_mutating_the_event() -> None:
    inner = {"status": "success", "content": []}

    result = tool_result_from_event({"type": "tool_result", "tool_result": inner}, "t1")

    assert result == {"toolUseId": "t1", "status": "success", "content": []}
    assert "toolUseId" not in inner


def test_existing_tool_use_id_is_kept() -> None:
    event = {"toolResult": {"toolUseId": "t1", "status": "success", "content": []}}

    assert tool_result_from_event(event, "other")["toolUseId"] == "t1"


def test_raw_output_becomes_text() -> None:
    assert tool_result_from_event(42, "t1") == {
        "toolUseId": "t1",
        "status": "success",
        "content": [{"text": "42"}],
    }


def test_output_with_another_status_becomes_text() -> None:
    output = {"status": "ok", "items": [1, 2]}

    assert tool_result_from_event(output, "t1") == {
        "toolUseId": "t1",
        "status": "success",
        "content": [{"text": str(output)}],
    }


def test_returns_a_copy() -> None:
    inner = {"toolUseId": "t1", "status": "success", "content": []}

    result = tool_result_from_event({"type": "tool_result", "tool_result": inner}, "t1")
    result["status"] = "error"

    assert inner["status"] == "success"


def test_tool_activity_returns_the_tool_output() -> None:
    activity = create_tool_activity(add)

    result = asyncio.run(
        activity.execute(
            ActivityCtx(None),
            {
                "tool_use": {
                    "name": "add",
                    "toolUseId": "tooluse_1",
                    "input": {"a": 1, "b": 2},
                }
            },
        )
    )

    assert result == {"status": "success", "content": [{"text": "3"}]}


class _BareResultTool:
    """A custom tool whose stream ends with a bare tool result."""

    tool_name = "bare"

    async def stream(self, tool_use: Any, invocation_state: Any) -> Any:
        yield {"toolUseId": "tooluse_1", "status": "error", "content": [{"text": "x"}]}


def test_tool_activity_reads_a_bare_tool_result() -> None:
    activity = create_tool_activity(_BareResultTool())  # type: ignore[arg-type]

    result = asyncio.run(
        activity.execute(ActivityCtx(None), {"tool_use": {"toolUseId": "tooluse_1"}})
    )

    assert result == {"status": "error", "content": [{"text": "x"}]}


class _ProgressThenResultTool:
    """A custom tool that streams a status-bearing progress event before its result."""

    tool_name = "progress"

    async def stream(self, tool_use: Any, invocation_state: Any) -> Any:
        yield {"status": "error", "content": [{"text": "retrying"}]}
        yield {
            "type": "tool_result",
            "tool_result": {
                "toolUseId": "tooluse_1",
                "status": "success",
                "content": [{"text": "done"}],
            },
        }


def test_tool_activity_reads_the_last_event_not_a_progress_event() -> None:
    activity = create_tool_activity(_ProgressThenResultTool())  # type: ignore[arg-type]

    result = asyncio.run(
        activity.execute(ActivityCtx(None), {"tool_use": {"toolUseId": "tooluse_1"}})
    )

    assert result == {"status": "success", "content": [{"text": "done"}]}


@tool
def explode() -> str:
    """Always fail."""
    raise ValueError("the fuse was lit")


def test_tool_activity_reports_a_raising_tool_as_an_error() -> None:
    activity = create_tool_activity(explode)

    result = asyncio.run(
        activity.execute(
            ActivityCtx(None),
            {"tool_use": {"name": "explode", "toolUseId": "tooluse_1", "input": {}}},
        )
    )

    assert result["status"] == "error"
    assert any(
        "the fuse was lit" in block.get("text", "") for block in result["content"]
    )
