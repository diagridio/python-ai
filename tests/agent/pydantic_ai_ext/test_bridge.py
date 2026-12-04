# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""How `run_durable` drives async agent code from a Dapr workflow function."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

from .workflow_harness import InMemoryWorkflows, agent_workflow


@pytest.fixture
def workflows() -> Iterator[InMemoryWorkflows]:
    harness = InMemoryWorkflows()
    yield harness
    harness.close()


def calls_tool(name: str) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(name, {})])
        return ModelResponse(parts=[TextPart("done")])

    return FunctionModel(respond)


def run(workflows: InMemoryWorkflows, agent: Agent[None, str]) -> Any:
    workflow = agent_workflow(agent)
    workflows.register(agent)
    workflows.runtime.register_workflow(workflow)
    return workflows.wait(workflows.schedule(workflow))


def test_asyncio_sleep_in_the_workflow_waits_on_a_durable_timer(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        calls_tool("wait_an_hour"),
        name="timer",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain(durable=False)
    async def wait_an_hour() -> str:
        await asyncio.sleep(3600)
        return "woke up"

    started = workflows.now
    record = run(workflows, agent)
    assert record.status == "COMPLETED"
    # The harness only advances its clock by firing the timer the workflow created.
    assert workflows.now - started >= timedelta(hours=1)


def test_threads_are_refused_in_the_workflow(workflows: InMemoryWorkflows) -> None:
    agent = Agent(
        calls_tool("blocking"), name="threads", capabilities=[DaprWorkflowDurability()]
    )

    @agent.tool_plain(durable=False)
    async def blocking() -> str:
        await asyncio.to_thread(time.sleep, 0)
        return "unreachable"

    record = run(workflows, agent)
    assert record.status == "FAILED"
    assert (
        "Threads are not supported inside a Dapr workflow"
        in record.failure.errorMessage
    )


def test_awaiting_non_durable_work_in_the_workflow_fails_loudly(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        calls_tool("hangs"), name="hangs", capabilities=[DaprWorkflowDurability()]
    )

    @agent.tool_plain(durable=False)
    async def hangs() -> str:
        await asyncio.Event().wait()
        return "unreachable"

    record = run(workflows, agent)
    assert record.status == "FAILED"
    assert (
        "awaited non-durable work inside a Dapr workflow" in record.failure.errorMessage
    )


def test_run_durable_refuses_a_running_event_loop() -> None:
    async def main() -> None:
        generator = run_durable(object(), lambda: asyncio.sleep(0))  # type: ignore[arg-type]
        with pytest.raises(
            UserError, match="must be called from a Dapr workflow function"
        ):
            next(generator)

    asyncio.run(main())


def test_cleanup_failure_does_not_mask_the_agent_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def stubborn() -> None:
        # Ignores cancellation, so the agent's cleanup can't finish.
        while True:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                continue

    async def body() -> None:
        asyncio.get_running_loop().create_task(stubborn())
        await asyncio.sleep(0)
        raise ValueError("agent failed")

    context = SimpleNamespace(current_utc_datetime=datetime(2026, 1, 1))
    with pytest.raises(ValueError, match="agent failed"):
        list(run_durable(context, body))  # type: ignore[arg-type]
    assert "Agent cleanup didn't finish" in caplog.text
