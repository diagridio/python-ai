# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The tool activity and loop shared by DurableAgent and the runner."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("strands")

from strands import tool  # noqa: E402

from diagrid.agent.strands.agent_loop import (  # noqa: E402
    make_execute_tool_activity,
    run_agent_loop,
)
from diagrid.agent.strands.durable_agent import DurableAgent  # noqa: E402
from diagrid.agent.strands.runner import DaprWorkflowAgentRunner  # noqa: E402
from diagrid.agent.strands.session import SESSION_PROPAGATION  # noqa: E402

from ._session_helpers import ActivityCtx, drive  # noqa: E402


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@tool
def explode() -> str:
    """Always fails."""
    raise RuntimeError("boom")


def _agent(*tools: Any) -> Any:
    registry = {t.tool_name: t for t in tools}
    return SimpleNamespace(tool_registry=SimpleNamespace(registry=registry))


def _input(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"tool_name": name, "tool_use_id": "t1", "tool_input": args or {}}


def test_activity_returns_the_unwrapped_tool_result():
    activity = make_execute_tool_activity(_agent(add))
    result = activity(ActivityCtx(None), _input("add", {"a": 2, "b": 3}))
    assert result["toolUseId"] == "t1"
    assert result["status"] == "success"
    assert result["content"][0]["text"] == "5"


@pytest.mark.parametrize("key", ["toolUseId", "tool_use_id"])
def test_activity_reports_an_unknown_tool_under_the_given_key(key):
    activity = make_execute_tool_activity(_agent(add), unknown_tool_id_key=key)
    result = activity(ActivityCtx(None), _input("nope"))
    assert result == {
        key: "t1",
        "status": "error",
        "content": [{"text": "Unknown tool: nope"}],
    }


def test_each_call_builds_a_new_function():
    agent = _agent(add)
    first = make_execute_tool_activity(agent)
    second = make_execute_tool_activity(agent)
    assert first is not second
    assert first.__name__ == second.__name__ == "execute_tool_activity"


def _workflow(model_results: list[dict[str, Any]], max_iterations: int = 5) -> Any:
    def call_model_activity(ctx: Any, input_data: dict) -> dict:
        return model_results.pop(0)

    def execute_tool_activity(ctx: Any, input_data: dict) -> dict:
        return {"toolUseId": input_data["tool_use_id"], "content": [{"text": "ok"}]}

    def workflow(ctx: Any, input_data: dict):
        messages = [{"role": "user", "content": [{"text": "go"}]}]
        out = yield from run_agent_loop(
            ctx,
            messages,
            system_prompt="",
            max_iterations=max_iterations,
            call_model_activity=call_model_activity,
            execute_tool_activity=execute_tool_activity,
        )
        return out, messages

    return workflow


def test_loop_runs_tools_until_the_model_answers():
    use = {"toolUseId": "t1", "name": "add", "input": {"a": 1}}
    workflow = _workflow(
        [
            {"tool_uses": [use], "stop_reason": "tool_use", "content": []},
            {"tool_uses": [], "text": "done", "stop_reason": "end_turn"},
        ]
    )

    ((text, tool_calls, completed), messages), calls = drive(
        workflow, {}, ActivityCtx(None)
    )

    assert (text, completed) == ("done", True)
    assert tool_calls == [{"tool_name": "add", "tool_use_id": "t1", "input": {"a": 1}}]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert messages[2]["content"][0]["toolResult"]["content"][0]["text"] == "ok"
    assert calls[1]["propagation"] == SESSION_PROPAGATION
    assert "propagation" not in calls[0]


def test_loop_stops_on_a_model_error_without_completing():
    workflow = _workflow([{"error": "down"}])
    ((text, tool_calls, completed), messages), _ = drive(
        workflow, {}, ActivityCtx(None)
    )
    assert (text, tool_calls, completed) == ("Error: down", [], False)
    assert len(messages) == 1


def test_loop_gives_up_after_max_iterations():
    use = {"toolUseId": "t1", "name": "add", "input": {}}
    asks = {"tool_uses": [use], "stop_reason": "tool_use", "content": []}
    workflow = _workflow([dict(asks), dict(asks)], max_iterations=2)
    ((text, tool_calls, completed), _), _ = drive(workflow, {}, ActivityCtx(None))
    assert (text, completed) == ("", False)
    assert len(tool_calls) == 2


def test_tool_errors_become_error_results():
    activity = make_execute_tool_activity(_agent(explode))
    result = activity(ActivityCtx(None), _input("explode"))
    assert result["status"] == "error"
    assert result["toolUseId"] == "t1"


def test_both_wrappers_keep_their_activity_names():
    agent = SimpleNamespace(
        tool_registry=SimpleNamespace(registry={}), system_prompt="", messages=[]
    )
    runtime = MagicMock()
    with (
        patch("dapr.ext.workflow.WorkflowRuntime", return_value=runtime),
        patch("dapr.ext.workflow.DaprWorkflowClient"),
        patch("time.sleep"),
    ):
        DurableAgent(agent, name="who").start()  # type: ignore[arg-type]
    names = [c.kwargs["name"] for c in runtime.register_activity.call_args_list]
    assert names == ["dapr.strands.Who.call_model", "dapr.strands.Who.execute_tool"]

    runner = object.__new__(DaprWorkflowAgentRunner)
    runner._agent, runner._mcp_client_factory = agent, None
    runner._history = MagicMock()
    runner._max_iterations = 5
    runner._workflow_runtime = MagicMock()
    with patch.object(DaprWorkflowAgentRunner, "workflow_name", "wf"):
        runner._register_workflow_components()
    calls = runner._workflow_runtime.register_activity.call_args_list
    assert [c.kwargs["name"] for c in calls] == [
        "strands_load_history",
        "strands_save_history",
        "strands_call_model",
        "strands_execute_tool",
    ]
