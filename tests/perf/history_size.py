# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""How big is the history a DurableAgent run propagates to its last tool call?

With ``tool_call_headers`` set, dapr-agents' ``DurableAgent`` schedules every
``run_tool`` activity with ``PropagationScope.OWN_HISTORY``, so the sidecar
sends the run's whole history so far inside each tool call's
``ActivityRequest``.  This module rebuilds that history for a realistic long
run from the SDK's own protobufs, event by event in the order
``DurableAgent.agent_workflow`` (dapr-agents 1.2.0) produces them, and measures
the serialized request the last tool call receives.  The same run is also
measured with only the start event propagated, the scope that carries the
grant and nothing else.

Run it from the repo root::

    python -m tests.perf.history_size
    python -m tests.perf.history_size --turns 50 --tool-calls 200 --payload-kib 32

Not modelled: history signing (``rawSignatures`` / ``signingCertChains``,
present only with mTLS and signing on, adding to every event) and the
optional activities a run adds with a registry, streaming or hooks.
"""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from dapr.ext.workflow import PropagationScope

# A private path in the dapr SDK: a dapr bump can move it, which shows up here
# as an ImportError.  Find where the SDK now keeps its durabletask protobufs.
from dapr.ext.workflow._durabletask.internal import protos as pb

from diagrid.identity.workflow import SESSION_GRANT_TAG

# daprd's ``--max-body-size`` defaults to "4Mi".
DAPRD_DEFAULT_MAX_BODY_SIZE = 4 * 1024 * 1024
# The real ceiling: daprd schedules each ``run_tool`` through the scheduler,
# whose gRPC messages are capped at 2 MiB whatever ``--max-body-size`` is.
SCHEDULER_MAX_MESSAGE = 2 * 1024 * 1024

OWNER_TAG = "diagrid.io/owner"

AGENT = "dapr.agents.assistant"
WORKFLOW_NAME = f"{AGENT}.agent_workflow"
INSTANCE_ID = "a-realistic-long-run"
EXECUTION_ID = "0f0e0d0c-0b0a-0908-0706-050403020100"
APP_ID = "agent-app"
_START = datetime(2026, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class RunShape:
    """A DurableAgent run: LLM turns, tool calls spread over them, payload size."""

    llm_turns: int = 50
    tool_calls: int = 200
    payload_bytes: int = 32 * 1024
    sequential: bool = False
    grant_bytes: int = 1024

    def calls_in_turn(self, turn: int) -> int:
        """Tool calls the LLM asks for on ``turn`` (1-based), spread evenly."""
        base, extra = divmod(self.tool_calls, self.llm_turns)
        return base + (1 if turn <= extra else 0)


@dataclass(frozen=True)
class Measurement:
    """Sizes, in bytes, of what the last tool call of a run receives."""

    shape: RunShape
    events: int
    own_history_request: int
    own_history: int
    start_event_only_request: int
    no_propagation_request: int

    @property
    def passes(self) -> bool:
        return self.own_history_request < SCHEDULER_MAX_MESSAGE


def _payload(size: int, seed: str) -> str:
    """Plain ASCII text of ``size`` bytes, so JSON escaping adds nothing."""
    unit = f"{seed} lorem ipsum dolor sit amet "
    return (unit * (size // len(unit) + 1))[:size]


class _History:
    """Appends events the way the sidecar records a run, one batch at a time."""

    def __init__(self, payload_bytes: int) -> None:
        self.payload_bytes = payload_bytes
        self.events: List[pb.HistoryEvent] = []
        self._task_id = 0
        self._clock = _START

    def _event(self, event_id: int = -1) -> pb.HistoryEvent:
        self._clock += timedelta(milliseconds=7)
        event = pb.HistoryEvent(eventId=event_id)
        event.timestamp.FromDatetime(self._clock)
        self.events.append(event)
        return event

    def batch(self) -> None:
        self._event().workflowStarted.SetInParent()

    def start(self, task: str, tags: Dict[str, str]) -> None:
        self.batch()
        started = self._event().executionStarted
        started.name = WORKFLOW_NAME
        started.input.value = json.dumps({"task": task})
        started.workflowInstance.instanceId = INSTANCE_ID
        started.workflowInstance.executionId.value = EXECUTION_ID
        for key, value in tags.items():
            started.tags[key] = value

    def schedule(
        self,
        activity: str,
        payload: Any,
        propagation: Optional[PropagationScope] = None,
    ) -> int:
        task_id = self._task_id
        self._task_id += 1
        scheduled = self._event(task_id).taskScheduled
        scheduled.name = f"{AGENT}.{activity}"
        scheduled.input.value = json.dumps(payload)
        scheduled.taskExecutionId = str(uuid.UUID(int=task_id))
        if propagation is not None:
            scheduled.historyPropagationScope = propagation.value
        return task_id

    def complete(self, task_id: int, result: Any) -> None:
        self.batch()
        completed = self._event().taskCompleted
        completed.taskScheduledId = task_id
        completed.result.value = json.dumps(result)
        completed.taskExecutionId = str(uuid.UUID(int=task_id))

    def now(self) -> str:
        return self._clock.isoformat()


def _tool_call(turn: int, index: int) -> Dict[str, Any]:
    return {
        "id": f"call_{turn:03d}_{index:02d}",
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"query": "q"})},
    }


def build_history(shape: RunShape) -> List[pb.HistoryEvent]:
    """The run's history when its last ``run_tool`` is dispatched.

    Mirrors ``DurableAgent.agent_workflow``: ``record_initial_entry``, then per
    turn ``call_llm``, the turn's ``run_tool`` calls (fanned out, or one by one
    when ``sequential``), and ``save_tool_results``, whose input repeats every
    tool result of the turn.
    """
    if shape.llm_turns < 1 or shape.tool_calls < shape.llm_turns:
        raise ValueError("need at least one turn and one tool call per turn")
    history = _History(shape.payload_bytes)
    task = _payload(shape.payload_bytes, "task")
    history.start(
        task,
        {
            SESSION_GRANT_TAG: "g" * shape.grant_bytes,
            OWNER_TAG: "user-0001",
        },
    )
    entry = history.schedule("record_initial_entry", {"instance_id": INSTANCE_ID})
    history.complete(entry, None)

    for turn in range(1, shape.llm_turns + 1):
        llm = history.schedule(
            "call_llm",
            {
                "task": task if turn == 1 else None,
                "instance_id": INSTANCE_ID,
                "time": history.now(),
                "source": "direct",
                "turn": turn,
            },
        )
        calls = [_tool_call(turn, i) for i in range(shape.calls_in_turn(turn))]
        history.complete(
            llm,
            {
                "role": "assistant",
                "content": _payload(shape.payload_bytes, f"llm {turn}"),
                "tool_calls": calls,
            },
        )
        last_turn = turn == shape.llm_turns
        results: List[Dict[str, Any]] = []
        pending: List[tuple[int, Dict[str, Any]]] = []
        for order, call in enumerate(calls):
            task_id = history.schedule(
                "run_tool",
                {
                    "tool_call": call,
                    "instance_id": INSTANCE_ID,
                    "order": order,
                    "time": history.now(),
                },
                propagation=PropagationScope.OWN_HISTORY,
            )
            pending.append((task_id, call))
            if last_turn and order == len(calls) - 1:
                # The last tool call is dispatched: this is what it carries.
                return history.events
            if shape.sequential:
                results.append(_complete_tool(history, *pending.pop()))
        results.extend(_complete_tool(history, *item) for item in pending)
        save = history.schedule(
            "save_tool_results",
            {
                "tool_results": results,
                "instance_id": INSTANCE_ID,
                "tool_calls_by_id": {
                    call["id"]: {
                        "tool_call": call,
                        "is_agent_call": False,
                        "dispatch_time": history.now(),
                    }
                    for call in calls
                },
            },
        )
        history.complete(save, None)
    raise AssertionError("unreachable: the last turn returns")


def _complete_tool(
    history: _History, task_id: int, call: Dict[str, Any]
) -> Dict[str, Any]:
    result = {
        "role": "tool",
        "content": _payload(history.payload_bytes, call["id"]),
        "name": call["function"]["name"],
        "tool_call_id": call["id"],
    }
    history.complete(task_id, result)
    return result


def last_tool_call_request(
    events: List[pb.HistoryEvent], scope: Optional[str]
) -> pb.ActivityRequest:
    """The ``ActivityRequest`` the last ``run_tool`` receives.

    ``scope`` is ``"own_history"`` (every event so far), ``"start_event_only"``
    (only the run's ``ExecutionStarted``) or ``None`` (no propagation).
    """
    scheduled_event = events[-1]
    scheduled = scheduled_event.taskScheduled
    request = pb.ActivityRequest(
        name=scheduled.name,
        taskId=scheduled_event.eventId,
        taskExecutionId=scheduled.taskExecutionId,
    )
    request.input.value = scheduled.input.value
    request.workflowInstance.instanceId = INSTANCE_ID
    request.workflowInstance.executionId.value = EXECUTION_ID
    if scope is None:
        return request
    if scope == "own_history":
        propagated = events
    elif scope == "start_event_only":
        propagated = [e for e in events if e.HasField("executionStarted")]
    else:
        raise ValueError(f"unknown scope {scope!r}")
    history = request.propagatedHistory
    history.scope = PropagationScope.OWN_HISTORY.value
    history.chunks.add(
        appId=APP_ID,
        instanceId=INSTANCE_ID,
        workflowName=WORKFLOW_NAME,
        rawEvents=[e.SerializeToString() for e in propagated],
    )
    return request


def measure(shape: RunShape) -> Measurement:
    """Build the run and size the last tool call under each scope."""
    events = build_history(shape)
    own = last_tool_call_request(events, "own_history")
    start_only = last_tool_call_request(events, "start_event_only")
    bare = last_tool_call_request(events, None)
    return Measurement(
        shape=shape,
        events=len(events),
        own_history_request=own.ByteSize(),
        own_history=own.propagatedHistory.ByteSize(),
        start_event_only_request=start_only.ByteSize(),
        no_propagation_request=bare.ByteSize(),
    )


def _mib(size: int) -> str:
    return f"{size:,} B ({size / 1024 / 1024:.2f} MiB)"


def report(result: Measurement) -> str:
    shape = result.shape
    verdict = "PASS" if result.passes else "FAIL"
    lines = [
        f"run: {shape.llm_turns} LLM turns, {shape.tool_calls} tool calls, "
        f"{shape.payload_bytes:,} B per message/result, "
        f"{'sequential' if shape.sequential else 'parallel'} tool calls",
        f"events propagated (OWN_HISTORY): {result.events}",
        f"last tool call, OWN_HISTORY:      {_mib(result.own_history_request)}",
        f"  of which history:               {_mib(result.own_history)}",
        f"last tool call, start event only: {_mib(result.start_event_only_request)}",
        f"last tool call, no propagation:   {_mib(result.no_propagation_request)}",
        f"daprd default --max-body-size:    {_mib(DAPRD_DEFAULT_MAX_BODY_SIZE)}",
        f"scheduler max gRPC message:       {_mib(SCHEDULER_MAX_MESSAGE)}",
        f"verdict (OWN_HISTORY < 2 MiB):    {verdict} "
        f"({result.own_history_request / SCHEDULER_MAX_MESSAGE:.0%} of the limit)",
    ]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--turns", type=int, default=50)
    parser.add_argument("--tool-calls", type=int, default=200)
    parser.add_argument("--payload-kib", type=float, default=32)
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args(argv)
    shape = RunShape(
        llm_turns=args.turns,
        tool_calls=args.tool_calls,
        payload_bytes=int(args.payload_kib * 1024),
        sequential=args.sequential,
    )
    print(report(measure(shape)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
