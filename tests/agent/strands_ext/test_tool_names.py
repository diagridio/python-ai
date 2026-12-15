# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The tool names the Strands durable loops send the model."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("strands")

from mcp.types import Tool  # noqa: E402
from strands import tool  # noqa: E402
from strands.tools.mcp import MCPAgentTool  # noqa: E402

from diagrid.agent.core.tool_names import (  # noqa: E402
    MAX_TOOL_NAME_LENGTH,
    sanitize_tool_name,
)
from diagrid.agent.strands.durable_agent import DurableAgent  # noqa: E402
from diagrid.agent.strands.runner import DaprWorkflowAgentRunner  # noqa: E402
from diagrid.agent.strands.tool_specs import (  # noqa: E402
    find_tool,
    model_tool_specs,
)

from ._session_helpers import ActivityCtx, drive  # noqa: E402

LONG_TOOL_NAME = "list_" + "recently_updated_" * 4 + "repository_issues"


class RecordingClient:
    """Stands in for ``MCPClient``: records the names its tools are called by."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def call_tool_async(self, tool_use_id: str, name: str, **kwargs: Any):
        self.calls.append(name)
        return {"toolUseId": tool_use_id, "content": [{"text": f"{name} ok"}]}


class CallsTheFirstTool:
    """Calls the first tool it is offered, by the name it was offered under."""

    def __init__(self) -> None:
        self.offered: list[str] = []

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        last = messages[-1]["content"][-1]
        if "toolResult" in last:
            text = last["toolResult"]["content"][0]["text"]
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        self.offered = [spec["name"] for spec in tool_specs or []]
        start = {"toolUse": {"toolUseId": "t0", "name": self.offered[0]}}
        yield {"contentBlockStart": {"start": start}}
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def _mcp_tool(name: str, client: Any) -> MCPAgentTool:
    spec = Tool(name=name, inputSchema={"type": "object", "properties": {}})
    return MCPAgentTool(spec, client)


def _agent(tool: MCPAgentTool, model: Any) -> Any:
    registry = SimpleNamespace(registry={tool.tool_name: tool})
    return SimpleNamespace(
        model=model, system_prompt="", tool_registry=registry, messages=[]
    )


def _durable_workflow(agent: Any) -> Any:
    runtime = MagicMock()
    durable = DurableAgent(agent, name="who")
    with (
        patch("dapr.ext.workflow.WorkflowRuntime", return_value=runtime),
        patch("dapr.ext.workflow.DaprWorkflowClient"),
        patch("time.sleep"),
    ):
        durable.start()
    return runtime.register_workflow.call_args.args[0]


def _runner_workflow(agent: Any) -> Any:
    runner = object.__new__(DaprWorkflowAgentRunner)
    runner._agent, runner._mcp_client_factory = agent, None
    runner._history = MagicMock(load=MagicMock(return_value=[]))
    runner._max_iterations = 5
    runner._workflow_runtime = MagicMock()
    with patch.object(DaprWorkflowAgentRunner, "workflow_name", "wf"):
        runner._register_workflow_components()
    return runner._workflow_func


@pytest.mark.parametrize("build", [_durable_workflow, _runner_workflow])
def test_long_mcp_tool_is_offered_capped_and_called_by_its_server_name(build):
    client, model = RecordingClient(), CallsTheFirstTool()
    workflow = build(_agent(_mcp_tool(LONG_TOOL_NAME, client), model))

    output, _ = drive(workflow, {"task": "list issues"}, ActivityCtx(None))

    assert model.offered == [sanitize_tool_name(LONG_TOOL_NAME)]
    assert len(model.offered[0]) <= MAX_TOOL_NAME_LENGTH
    assert client.calls == [LONG_TOOL_NAME]
    assert f"{LONG_TOOL_NAME} ok" in output["result"]


def _tools(*names: str) -> dict[str, Any]:
    return {
        name: SimpleNamespace(tool_name=name, tool_spec={"name": name})
        for name in names
    }


def test_names_within_the_limit_are_sent_and_found_unchanged():
    names = ["get_weather", "get-time", "files.read", "my__tool"]
    tools = _tools(*names)
    assert [s["name"] for s in model_tool_specs(tools)] == names
    assert all(find_tool(tools, name) is tools[name] for name in names)


def test_long_name_is_found_by_its_capped_name_only():
    tools = _tools(LONG_TOOL_NAME, "other")
    assert find_tool(tools, sanitize_tool_name(LONG_TOOL_NAME)) is tools[LONG_TOOL_NAME]
    assert find_tool(tools, LONG_TOOL_NAME) is None


def test_names_that_collide_are_refused():
    capped = sanitize_tool_name(LONG_TOOL_NAME)
    with pytest.raises(ValueError, match=capped):
        model_tool_specs(_tools(LONG_TOOL_NAME, capped))


def test_long_function_tool_is_found_and_run_by_its_capped_name():
    def work() -> str:
        """Do the work."""
        return "done"

    decorated = tool(name=LONG_TOOL_NAME)(work)
    tools = {decorated.tool_name: decorated}
    [spec] = model_tool_specs(tools)
    found = find_tool(tools, spec["name"])
    assert found is decorated

    async def run() -> list[Any]:
        use = {"toolUseId": "t0", "name": spec["name"], "input": {}}
        return [event async for event in found.stream(use, {})]

    result = asyncio.run(run())[-1]
    assert "done" in str(result)
