# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The tool result read from the last event of a Strands tool stream."""

import asyncio
from typing import Any

from strands import tool

from diagrid.agent.strands.activities import create_tool_activity
from diagrid.agent.strands.tool_result import tool_result_from_event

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


def test_raw_output_becomes_text() -> None:
    assert tool_result_from_event(42, "t1") == {
        "toolUseId": "t1",
        "status": "success",
        "content": [{"text": "42"}],
    }


def test_returns_a_copy() -> None:
    inner = {"toolUseId": "t1", "status": "success", "content": []}

    result = tool_result_from_event({"tool_result": inner}, "t1")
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
