# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""DaprWorkflowAgentRunner: Diagrid Catalyst's runner lifecycle on top of DaprWorkflowDurability."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections.abc import Iterator
from typing import Any
from unittest import mock

import pytest
from dapr.ext.workflow import WorkflowStatus
from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from diagrid.agent.core.discovery import DiscoveredComponents
from diagrid.agent.core.types.type import SupportedFrameworks
from diagrid.agent.pydantic_ai import DaprWorkflowAgentRunner, DaprWorkflowDurability
from diagrid.agent.pydantic_ai.runner import _task

from .workflow_harness import InMemoryWorkflows


@pytest.fixture(autouse=True)
def _no_sidecar_discovery() -> Iterator[None]:
    with mock.patch(
        "diagrid.agent.core.workflow.runner.discover_components",
        return_value=DiscoveredComponents(),
    ):
        yield


def durable_agent(name: str = "weather-agent") -> Agent[None, str]:
    return Agent(TestModel(), name=name, capabilities=[DaprWorkflowDurability()])


def state(status: WorkflowStatus, output: Any = None, failure: Any = None) -> mock.Mock:
    return mock.Mock(
        runtime_status=status,
        serialized_output=json.dumps(output) if output is not None else None,
        serialized_custom_status=None,
        failure_details=failure,
    )


def started_runner(*states: mock.Mock) -> DaprWorkflowAgentRunner:
    runner = DaprWorkflowAgentRunner(durable_agent())
    runner._started = True
    runner._workflow_client = mock.Mock()
    runner._workflow_client.get_workflow_state.side_effect = list(states)
    return runner


async def collect(runner: DaprWorkflowAgentRunner, task: str) -> list[dict[str, Any]]:
    return [
        event
        async for event in runner.run_async(
            task, "session-1", workflow_id="wf-1", poll_interval=0
        )
    ]


def test_needs_the_durability_capability() -> None:
    with pytest.raises(UserError, match="`DaprWorkflowDurability` capability"):
        DaprWorkflowAgentRunner(Agent(TestModel(), name="plain"))


def test_star_import_does_not_import_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `None` in `sys.modules` makes importing the runner fail, as it does without the
    # `agent-core` extra, which a star import of the capability alone must not need.
    monkeypatch.setitem(sys.modules, "diagrid.agent.pydantic_ai.runner", None)
    names: dict[str, Any] = {}
    exec("from diagrid.agent.pydantic_ai import *", names)
    assert {"DaprWorkflowDurability", "run_durable"} <= names.keys()
    assert "DaprWorkflowAgentRunner" not in names


def test_registers_the_agent_in_the_catalyst_agent_registry() -> None:
    agent = durable_agent()
    with mock.patch(
        "diagrid.agent.core.metadata.mixins.AgentRegistryAdapter"
    ) as adapter:
        DaprWorkflowAgentRunner(agent, registry_config="registry-config")
    adapter.assert_called_once_with(
        registry="registry-config",
        framework=SupportedFrameworks.PYDANTIC_AI,
        agent=agent,
        state_store_name=None,
        name="weather-agent",
    )


@pytest.mark.parametrize(
    "workflow_input",
    [
        {"messages": [{"role": "user", "content": "Hi"}], "session_id": "s"},
        {"task": "Hi"},
        # What a caller other than the runner or an orchestrator may start the workflow with.
        "Hi",
        None,
    ],
)
def test_workflow_runs_the_agent_on_its_task(workflow_input: Any) -> None:
    runner = DaprWorkflowAgentRunner(durable_agent())
    assert runner.workflow_name == "dapr.pydanticai.WeatherAgent.workflow"

    workflows = InMemoryWorkflows(runner._workflow_runtime)
    instance_id = workflows.schedule(runner.workflow_name, input=workflow_input)
    assert workflows.output(instance_id) == {
        "final_response": "success (no tool calls)",
        "status": "completed",
    }
    assert workflows.activity_calls == ["weather-agent__model.request"]
    workflows.close()


@pytest.mark.parametrize(
    ("workflow_input", "task"),
    [
        ({"messages": [{"role": "user", "content": "Hi"}], "session_id": "s"}, "Hi"),
        ({"task": "Hi"}, "Hi"),
        ("Hi", "Hi"),
        (None, ""),
        ({}, ""),
        ({"task": None}, ""),
        # Entries that aren't messages are skipped, wherever they are in the list.
        ({"messages": ["Hi", {"role": "user", "content": "Hello"}, 7]}, "Hello"),
        ({"messages": [None], "task": "Hello"}, "Hello"),
        ({"messages": "Hi", "task": "Hello"}, "Hello"),
    ],
)
def test_task_of_a_workflow_input(workflow_input: Any, task: str) -> None:
    assert _task(workflow_input) == task


@pytest.mark.parametrize("workflow_input", [["Hi"], 42, True])
def test_workflow_input_with_no_place_for_a_task_is_refused(
    workflow_input: Any,
) -> None:
    with pytest.raises(ValueError, match="takes its task as a string"):
        _task(workflow_input)


def test_workflow_fails_with_the_reason_on_an_input_it_cannot_take() -> None:
    runner = DaprWorkflowAgentRunner(durable_agent())
    workflows = InMemoryWorkflows(runner._workflow_runtime)
    record = workflows.wait(workflows.schedule(runner.workflow_name, input=["Hi"]))
    assert record.status == "FAILED"
    assert "takes its task as a string" in record.failure.errorMessage
    assert "not a list" in record.failure.errorMessage
    workflows.close()


def test_workflow_runs_the_agent_on_the_latest_user_message() -> None:
    def echo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = messages[-1].parts[-1]
        return ModelResponse(parts=[TextPart(str(prompt.content))])

    agent = Agent(
        FunctionModel(echo), name="echo", capabilities=[DaprWorkflowDurability()]
    )
    runner = DaprWorkflowAgentRunner(agent)

    workflows = InMemoryWorkflows(runner._workflow_runtime)
    instance_id = workflows.schedule(
        runner.workflow_name,
        input={
            "messages": [
                {"role": "user", "content": "Weather in Tokyo?"},
                {"role": "assistant", "content": "Sunny"},
                {"role": "user", "content": "And in Osaka?"},
            ]
        },
    )
    assert workflows.output(instance_id)["final_response"] == "And in Osaka?"
    workflows.close()


def test_run_async_schedules_the_workflow_and_reports_its_output() -> None:
    runner = started_runner(
        state(WorkflowStatus.RUNNING),
        state(
            WorkflowStatus.COMPLETED,
            {"final_response": "Sunny", "status": "completed"},
        ),
    )

    events = asyncio.run(collect(runner, "Weather in Tokyo?"))

    runner._workflow_client.schedule_new_workflow.assert_called_once_with(
        workflow="dapr.pydanticai.WeatherAgent.workflow",
        input={
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "session_id": "session-1",
        },
        instance_id="wf-1",
    )
    assert [event["type"] for event in events] == [
        "workflow_started",
        "workflow_status_changed",
        "workflow_status_changed",
        "workflow_completed",
    ]
    assert events[-1]["final_response"] == "Sunny"


def test_the_event_loop_runs_while_a_run_is_scheduled() -> None:
    """Dapr can ask the app something before it takes the run."""
    runner = started_runner(
        state(WorkflowStatus.COMPLETED, {"final_response": "Sunny"}),
    )
    answered = threading.Event()
    runner._workflow_client.schedule_new_workflow.side_effect = lambda **_: (
        answered.wait(timeout=5) or pytest.fail("the event loop was blocked")
    )

    async def run() -> list[dict[str, Any]]:
        asyncio.get_running_loop().call_soon(answered.set)
        return await collect(runner, "Weather in Tokyo?")

    assert asyncio.run(run())[-1]["final_response"] == "Sunny"


def test_run_async_needs_a_started_runner() -> None:
    runner = DaprWorkflowAgentRunner(durable_agent())
    with pytest.raises(RuntimeError, match="Runner not started"):
        asyncio.run(collect(runner, "Hi"))


def test_run_sync_returns_the_final_response() -> None:
    runner = started_runner(
        state(
            WorkflowStatus.COMPLETED,
            {"final_response": {"city": "Tokyo"}, "status": "completed"},
        )
    )
    with mock.patch("diagrid.agent.core.workflow.runner.asyncio.sleep"):
        assert runner.run_sync("Weather?", "session-1") == {"city": "Tokyo"}


def test_run_sync_raises_when_the_workflow_fails() -> None:
    failure = mock.Mock(
        message="model unavailable", error_type="TaskFailedError", stack_trace=None
    )
    runner = started_runner(state(WorkflowStatus.FAILED, failure=failure))
    with mock.patch("diagrid.agent.core.workflow.runner.asyncio.sleep"):
        with pytest.raises(RuntimeError, match="model unavailable"):
            runner.run_sync("Weather?", "session-1")


def test_serve_run_runs_the_request_task() -> None:
    runner = started_runner(
        state(WorkflowStatus.COMPLETED, {"final_response": "ok", "status": "completed"})
    )

    async def serve() -> list[dict[str, Any]]:
        with mock.patch("diagrid.agent.core.workflow.runner.asyncio.sleep"):
            return [
                event async for event in runner._serve_run({"task": "Do it"}, "s-1")
            ]

    events = asyncio.run(serve())
    assert events[-1]["final_response"] == "ok"
    sent = runner._workflow_client.schedule_new_workflow.call_args.kwargs["input"]
    assert sent["messages"] == [{"role": "user", "content": "Do it"}]
