# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Measure, against a local daprd, the history a DurableAgent's last tool call gets.

Manual.  Needs dapr-agents >= 1.2.0 and a sidecar with workflows on, started
from the repo root (``dapr init --slim`` installs daprd, placement and
scheduler)::

    dapr run --app-id history-perf --dapr-grpc-port 50001 \\
        --resources-path tests/perf/resources
    RUN_PERF=1 DAPR_GRPC_PORT=50001 pytest tests/perf -m integration -s

The run's shape comes from ``PERF_TURNS``, ``PERF_TOOL_CALLS`` and
``PERF_PAYLOAD_KIB``: by default 10, 40 and 8, which completes.  The test
prints the largest ``run_tool`` ``ActivityRequest`` the sidecar sent next to
the figure ``history_size.measure`` models for the same shape, and checks they
agree within 10%.

The realistic long run (50, 200 and 32) does not complete.  daprd schedules
each ``run_tool`` through the scheduler with its propagated history, and once
that history passes the scheduler's 2 MiB gRPC message limit the run stalls
(``ResourceExhausted`` in the daprd log), whatever ``--max-body-size`` is.
With daprd 1.19.1 that happens at the 29th tool call; the test fails and says
how far the run got.  ``PERF_TIMEOUT`` (default 180 s) bounds the wait.
"""

from __future__ import annotations

import os
import socket
import threading
from typing import Any, Dict, List
from unittest import mock

import pytest

from tests.perf import agent_stub
from tests.perf import history_size as hs

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("RUN_PERF"), reason="manual: set RUN_PERF=1"),
]


def _shape() -> hs.RunShape:
    return hs.RunShape(
        llm_turns=int(os.environ.get("PERF_TURNS", "10")),
        tool_calls=int(os.environ.get("PERF_TOOL_CALLS", "40")),
        payload_bytes=int(float(os.environ.get("PERF_PAYLOAD_KIB", "8")) * 1024),
    )


def _require_sidecar() -> None:
    endpoint = os.environ.get("DAPR_GRPC_ENDPOINT", "")
    host, _, port = endpoint.rpartition("/")[2].rpartition(":")
    host = host.strip("[]") or "127.0.0.1"
    port = port or os.environ.get("DAPR_GRPC_PORT", "50001")
    try:
        socket.create_connection((host, int(port)), timeout=2).close()
    except OSError:
        pytest.fail(f"no daprd on {host}:{port}; start one as the docstring says")


class _Recorder:
    """What each ``run_tool`` of the run received from the sidecar."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: List[Dict[str, Any]] = []
        self.histories: List[Dict[str, Any]] = []

    def request(self, req: Any) -> None:
        if req.name.endswith(".run_tool"):
            with self._lock:
                self.requests.append(
                    {
                        "request": req.ByteSize(),
                        "history": req.propagatedHistory.ByteSize(),
                    }
                )

    def history(self, ctx: Any) -> None:
        propagated = ctx.get_propagated_history()
        events = propagated.events if propagated else []
        with self._lock:
            self.histories.append(
                {
                    "events": len(events),
                    "starts": sum(e.HasField("executionStarted") for e in events),
                    "children": sum(
                        e.HasField("childWorkflowInstanceCreated") for e in events
                    ),
                    "workflows": propagated.get_workflows() if propagated else [],
                }
            )


def test_last_tool_call_against_daprd():
    agent_stub.require_dapr_agents(fail=True)
    _require_sidecar()
    from dapr.ext.workflow._durabletask.worker import TaskHubGrpcWorker
    from dapr_agents.workflow.runners import AgentRunner

    shape = _shape()
    recorder = _Recorder()
    agent = agent_stub.build_agent(shape)
    run_tool_headers = agent._run_tool_headers

    def _headers(ctx: Any) -> Dict[str, str]:
        recorder.history(ctx)
        return run_tool_headers(ctx)

    agent._run_tool_headers = _headers
    original = TaskHubGrpcWorker._propagated_history

    def _propagated(worker: Any, req: Any) -> Any:
        recorder.request(req)
        return original(worker, req)

    runner = AgentRunner(timeout_in_seconds=int(os.environ.get("PERF_TIMEOUT", "180")))
    output = error = None
    try:
        with mock.patch.object(TaskHubGrpcWorker, "_propagated_history", _propagated):
            output = runner.run_sync(
                agent, {"task": hs._payload(shape.payload_bytes, "task")}
            )
    except TimeoutError as exc:
        error = exc
    finally:
        runner.shutdown()

    assert recorder.requests, "no run_tool reached the app"
    last = max(recorder.requests, key=lambda r: r["request"])
    events = max(h["events"] for h in recorder.histories)
    model = hs.measure(shape)
    ratio = model.own_history_request / last["request"]
    print(
        "\n"
        + hs.report(model)
        + "\nmeasured against daprd, largest run_tool request:"
        + f"\n  run_tool calls reached:         {len(recorder.requests)} of {shape.tool_calls}"
        + f"\n  events propagated:              {events}"
        + f"\n  ActivityRequest:                {hs._mib(last['request'])}"
        + f"\n  of which history:               {hs._mib(last['history'])}"
        + f"\n  model / measured:               {ratio:.2f}"
    )
    # Every run_tool got the history of one run, its own: one start event and
    # no child workflow.
    assert all(h["starts"] == 1 and h["children"] == 0 for h in recorder.histories)
    assert all(len(h["workflows"]) == 1 for h in recorder.histories)
    if error is not None or output is None:
        # daprd schedules each activity through the scheduler with its
        # propagated history; a history over the scheduler's gRPC message
        # limit stalls the run (see the daprd log).
        pytest.fail(
            f"the run stalled after {len(recorder.requests)} of {shape.tool_calls} "
            f"run_tool calls; the largest request was {hs._mib(last['request'])}"
        )
    assert len(recorder.requests) == shape.tool_calls
    assert 0.9 < ratio < 1.1, "the model and the sidecar disagree"
