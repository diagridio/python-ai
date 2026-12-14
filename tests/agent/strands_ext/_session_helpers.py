# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Activity contexts with a propagated session, and a workflow driver."""

from types import SimpleNamespace
from typing import Any, Optional

from dapr.ext.workflow import PropagatedHistory, PropagationScope, TaskFailedError
from dapr.ext.workflow._durabletask.internal import helpers
from dapr.ext.workflow._durabletask.internal import protos as pb

from diagrid.agent.strands.session import NonRetryableError
from diagrid.identity.workflow import SESSION_GRANT_TAG


class ActivityCtx:
    """An activity context whose run was started with *grant*, or no grant."""

    def __init__(self, grant: Optional[str], run: str = "run-1") -> None:
        self.workflow_id = run
        event = pb.HistoryEvent(eventId=-1)
        event.executionStarted.workflowInstance.instanceId = run
        event.executionStarted.workflowInstance.executionId.value = f"exec-{run}"
        if grant:
            event.executionStarted.tags[SESSION_GRANT_TAG] = grant
        proto = pb.PropagatedHistory(scope=PropagationScope.OWN_HISTORY.value)
        proto.chunks.add(
            appId="app", instanceId=run, rawEvents=[event.SerializeToString()]
        )
        self._history = PropagatedHistory.from_proto(proto)

    def get_propagated_history(self) -> PropagatedHistory:
        return self._history


def drive(workflow: Any, input_data: dict, activity_ctx: Any) -> tuple[Any, list]:
    """Run *workflow*; a NonRetryableError reaches it as a ``TaskFailedError``."""
    calls: list[dict[str, Any]] = []

    def call_activity(fn: Any, **kwargs: Any) -> tuple[Any, Any]:
        calls.append({"fn": fn, **kwargs})
        return fn, kwargs.get("input")

    gen = workflow(SimpleNamespace(call_activity=call_activity), input_data)
    step = next(gen)
    try:
        while True:
            fn, activity_input = step
            try:
                step = gen.send(fn(activity_ctx, activity_input))
            except NonRetryableError as e:
                step = gen.throw(
                    TaskFailedError(str(e), helpers.new_failure_details(e))
                )
    except StopIteration as done:
        return done.value, calls
