# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""How `run_durable` drives async agent code from a Dapr workflow function."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable
from diagrid.agent.pydantic_ai._bridge import next_run_key

from .workflow_harness import InMemoryWorkflows, agent_workflow

# How long a thread waits for the other one before the test fails instead of hanging.
TIMEOUT = 10.0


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


@dataclass
class Seen:
    """What a sync callback sees while it runs in a workflow."""

    thread: int
    loop: asyncio.AbstractEventLoop
    run_id: str | None


def test_workflows_on_separate_threads_keep_their_own_state() -> None:
    # The worker runs workflows at the same time on a pool of threads. The order here is the one
    # that breaks state shared between threads: the first workflow's loop is active before the
    # second's, and is gone for good while the second's is still active.
    first_inside, second_inside, first_gone = (threading.Event() for _ in range(3))
    agent = Agent(
        TestModel(),
        name="threads",
        deps_type=str,
        capabilities=[DaprWorkflowDurability()],
    )
    held: dict[str, Seen] = {}
    released: dict[str, Seen] = {}

    def see(ctx: RunContext[str]) -> Seen:
        return Seen(threading.get_ident(), asyncio.get_running_loop(), ctx.run_id)

    @agent.output_validator
    def hold(ctx: RunContext[str], output: str) -> str:
        held[ctx.deps] = see(ctx)
        if ctx.deps == "first":
            first_inside.set()
            assert second_inside.wait(TIMEOUT), "the second workflow never got here"
        else:
            second_inside.set()
            assert first_gone.wait(TIMEOUT), "the first workflow never finished"
        return output

    @agent.output_validator
    def look_again(ctx: RunContext[str], output: str) -> str:
        # Pydantic AI calls it right after `hold`, in the same activation of the workflow's loop,
        # and looks up the executor for sync callbacks again to do so.
        released[ctx.deps] = see(ctx)
        return output

    harnesses = {name: InMemoryWorkflows() for name in ("first", "second")}

    def run_workflow(name: str) -> int:
        workflows = harnesses[name]
        workflow = agent_workflow(agent, deps=name, name=f"{name}_workflow")
        workflows.register(agent)
        workflows.runtime.register_workflow(workflow)
        if name == "second":
            assert first_inside.wait(TIMEOUT), "the first workflow never got here"
        try:
            output = workflows.output(workflows.schedule(workflow, instance_id=name))
        finally:
            if name == "first":
                first_gone.set()
        assert output == "success (no tool calls)"
        return threading.get_ident()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            threads = dict(zip(harnesses, pool.map(run_workflow, harnesses)))
    finally:
        for workflows in harnesses.values():
            workflows.close()

    assert threads["first"] != threads["second"]
    assert held["first"].loop is not held["second"].loop
    for name in harnesses:
        # Each sync callback ran inline on its own workflow's thread and loop, before and after the
        # other workflow's loop came or went, and each workflow numbered its own run.
        assert held[name].thread == released[name].thread == threads[name]
        assert released[name].loop is held[name].loop
        assert released[name].run_id == f"{name}:threads:20260101T000000.000000Z:0"


class Execution:
    """Stands in for the context the runtime builds for one execution of a workflow."""

    current_utc_datetime = datetime(2026, 1, 1)


def test_run_keys_are_numbered_per_execution_on_every_thread() -> None:
    threads, executions, runs = 8, 200, 3
    start = threading.Barrier(threads)

    def number_runs(_: int) -> list[list[str]]:
        start.wait(TIMEOUT)
        numbered: list[list[str]] = []
        for _ in range(executions):
            # Each execution's record is dropped with its context, while other threads add theirs.
            context = Execution()
            numbered.append([next_run_key(context) for _ in range(runs)])  # type: ignore[arg-type]
        return numbered

    with ThreadPoolExecutor(max_workers=threads) as pool:
        numbered = [
            keys
            for per_thread in pool.map(number_runs, range(threads))
            for keys in per_thread
        ]

    assert numbered == [[f"20260101T000000.000000Z:{n}" for n in range(runs)]] * (
        threads * executions
    )
