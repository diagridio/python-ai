# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Replay real Dapr Workflow histories in process: no sidecar, gRPC or wall-clock waits.

Workflows and activities are registered through a real `WorkflowRuntime`, so they get the SDK's own
wrappers, and each turn runs through the SDK's own orchestration and activity executors. Only the
sidecar's part is played here: recording history, dispatching activities, firing timers and
delivering external events. The executors and history helpers are private to the Dapr SDK, so a
Dapr upgrade can require updating this module.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import dapr.ext.workflow._durabletask.internal.helpers as ph
import dapr.ext.workflow._durabletask.internal.protos as pb
import pytest
from dapr.ext.workflow import DaprWorkflowContext, WorkflowRuntime
from dapr.ext.workflow._durabletask import worker as sdk_worker
from dapr.ext.workflow._durabletask.internal import shared
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_core import to_jsonable_python

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable


@dataclass
class Instance:
    name: str
    input: str | None
    history: list[Any] = field(default_factory=list)
    new_events: list[Any] = field(default_factory=list)
    status: str = "RUNNING"
    output: str | None = None
    failure: Any = None


class InMemoryWorkflows:
    """A Dapr Workflow runtime whose sidecar is this object."""

    def __init__(self, runtime: WorkflowRuntime | None = None) -> None:
        self.runtime = runtime or WorkflowRuntime()
        self._logger = logging.getLogger(__name__)
        self.now = datetime(2026, 1, 1)
        self.instances: dict[str, Instance] = {}
        self.activity_queue: deque[tuple[str, str, int, str | None]] = deque()
        self.activity_calls: list[str] = []
        self.timers: list[tuple[str, int, Any]] = []
        # The worker runs async activities on one long-lived event loop; so does this.
        self.activity_loop = asyncio.new_event_loop()

    def close(self) -> None:
        self.activity_loop.close()

    def restart(self) -> InMemoryWorkflows:
        """Simulate the app process crashing and starting again, against the same sidecar.

        The sidecar keeps every workflow's history, its activities that haven't reported a result
        and its timers. The new process has a new runtime, so register agents and workflows again.
        """
        restarted = InMemoryWorkflows()
        restarted.now = self.now
        restarted.instances = self.instances
        restarted.activity_queue = self.activity_queue
        restarted.timers = self.timers
        self.close()
        return restarted

    @property
    def registry(self) -> Any:
        return self.runtime._WorkflowRuntime__worker._registry  # type: ignore[attr-defined]

    def register(self, agent: AbstractAgent[Any, Any]) -> None:
        DaprWorkflowDurability.register_agent(agent, self.runtime)

    def schedule(
        self,
        workflow: Callable[..., Any] | str,
        *,
        input: object = None,
        instance_id: str | None = None,
    ) -> str:
        name = workflow if isinstance(workflow, str) else workflow.__name__
        instance_id = instance_id or f"run-{len(self.instances)}"
        encoded = shared.to_json(input) if input is not None else None
        record = Instance(name=name, input=encoded)
        record.new_events.append(
            ph.new_execution_started_event(name, instance_id, encoded)
        )
        self.instances[instance_id] = record
        return instance_id

    def step(self) -> bool:
        for instance_id, record in self.instances.items():
            if record.new_events and record.status == "RUNNING":
                self.workflow_turn(instance_id)
                return True
        if self.activity_queue:
            item = self.activity_queue.popleft()
            try:
                self.activity_turn(*item)
            except BaseException:
                # The process died mid-activity: the sidecar never got its result, so it
                # dispatches the activity again once a worker reconnects.
                self.activity_queue.appendleft(item)
                raise
            return True
        return False

    def run_until_idle(self) -> None:
        for _ in range(500):
            if not self.step():
                return
        pytest.fail("Workflow fixture did not become idle after 500 turns")

    def workflow_turn(self, instance_id: str) -> None:
        record = self.instances[instance_id]
        events = [ph.new_workflow_started_event(self.now), *record.new_events]
        record.new_events.clear()
        executor = sdk_worker._OrchestrationExecutor(self.registry, self._logger)
        result = executor.execute(instance_id, record.history, events)
        record.history.extend(events)
        for action in result.actions:
            self.apply_action(instance_id, action)

    def apply_action(self, instance_id: str, action: Any) -> None:
        record = self.instances[instance_id]
        if action.HasField("scheduleTask"):
            scheduled = action.scheduleTask
            encoded = scheduled.input.value if scheduled.HasField("input") else None
            record.history.append(
                ph.new_task_scheduled_event(action.id, scheduled.name, encoded)
            )
            self.activity_queue.append(
                (instance_id, scheduled.name, action.id, encoded)
            )
        elif action.HasField("createTimer"):
            event = pb.HistoryEvent(
                eventId=action.id,
                timerCreated=pb.TimerCreatedEvent(fireAt=action.createTimer.fireAt),
            )
            event.timestamp.FromDatetime(self.now)
            record.history.append(event)
            self.timers.append((instance_id, action.id, action.createTimer))
        elif action.HasField("completeWorkflow"):
            completed = action.completeWorkflow
            result = completed.result.value if completed.HasField("result") else None
            if completed.workflowStatus == pb.ORCHESTRATION_STATUS_CONTINUED_AS_NEW:
                # A new execution of the same instance, which starts later, from the new input.
                self.now += timedelta(seconds=1)
                restarted = Instance(name=record.name, input=result)
                restarted.new_events = [
                    ph.new_execution_started_event(record.name, instance_id, result),
                    *completed.carryoverEvents,
                ]
                self.instances[instance_id] = restarted
                return
            record.output = result
            if completed.workflowStatus == pb.ORCHESTRATION_STATUS_COMPLETED:
                record.status = "COMPLETED"
            else:
                record.status = "FAILED"
                record.failure = completed.failureDetails
        else:  # pragma: no cover
            pytest.fail(f"Unsupported SDK action in fixture: {action}")

    def activity_turn(
        self, instance_id: str, name: str, task_id: int, encoded: str | None
    ) -> None:
        self.activity_calls.append(name)
        fn = self.registry.get_activity(name)
        executor = sdk_worker._ActivityExecutor(self._logger)
        try:
            if shared.is_async_callable(fn):
                result = self.activity_loop.run_until_complete(
                    executor.execute_async(fn, instance_id, name, task_id, encoded)
                )
            else:
                result = executor.execute(fn, instance_id, name, task_id, encoded)
        except Exception as exc:
            event = ph.new_task_failed_event(task_id, exc)
        else:
            event = ph.new_task_completed_event(task_id, result)
        self.instances[instance_id].new_events.append(event)

    def raise_event(self, instance_id: str, name: str, data: object = None) -> None:
        """Deliver an external event to a workflow, as `DaprWorkflowClient.raise_workflow_event` does."""
        encoded = shared.to_json(data) if data is not None else None
        self.instances[instance_id].new_events.append(
            ph.new_event_raised_event(name, encoded)
        )

    def fire_timers(self) -> None:
        deadline = min(timer.fireAt.ToDatetime() for _, _, timer in self.timers)
        due = [item for item in self.timers if item[2].fireAt.ToDatetime() == deadline]
        self.timers = [item for item in self.timers if item not in due]
        for instance_id, timer_id, timer in due:
            self.now = max(self.now, timer.fireAt.ToDatetime())
            event = pb.HistoryEvent(
                eventId=-1,
                timerFired=pb.TimerFiredEvent(timerId=timer_id, fireAt=timer.fireAt),
            )
            event.timestamp.FromDatetime(self.now)
            self.instances[instance_id].new_events.append(event)

    def wait(self, instance_id: str) -> Instance:
        while True:
            self.run_until_idle()
            record = self.instances[instance_id]
            if record.status != "RUNNING" or not self.timers:
                break
            self.fire_timers()
        if record.status == "RUNNING":
            raise TimeoutError(f"Workflow {instance_id!r} has not completed.")
        return record

    def output(self, instance_id: str) -> Any:
        record = self.wait(instance_id)
        if record.status != "COMPLETED":
            pytest.fail(
                f"Workflow failed: {record.failure.errorType}: {record.failure.errorMessage}"
            )
        return shared.from_json(record.output) if record.output else None


def agent_workflow(
    agent: AbstractAgent[Any, Any],
    prompt: str = "Hi",
    *,
    deps: Any = None,
    results: list[Any] | None = None,
    name: str | None = None,
) -> Callable[[DaprWorkflowContext, object], Generator[Any, Any, Any]]:
    """A workflow that runs the agent once and returns its output as JSON."""

    def workflow(ctx: DaprWorkflowContext, payload: object) -> Generator[Any, Any, Any]:
        result = yield from run_durable(ctx, lambda: agent.run(prompt, deps=deps))
        if results is not None:
            results.append(result)
        return to_jsonable_python(result.output, round_trip=True)

    workflow.__name__ = workflow.__qualname__ = name or f"{agent.name}_workflow"
    return workflow


def run_agent(
    workflows: InMemoryWorkflows,
    agent: AbstractAgent[Any, Any],
    prompt: str = "Hi",
    *,
    deps: Any = None,
    instance_id: str | None = None,
) -> Any:
    """Register the agent, run it in a workflow to completion, and return the agent's run result."""
    results: list[Any] = []
    workflow = agent_workflow(agent, prompt, deps=deps, results=results)
    workflows.register(agent)
    workflows.runtime.register_workflow(workflow)
    instance_id = workflows.schedule(workflow, instance_id=instance_id)
    workflows.output(instance_id)
    # Each workflow turn replays the run from history: the last one finished it.
    return results[-1]
