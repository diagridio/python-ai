# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The history a DurableAgent run propagates to its tool calls.

The realistic long run is manual: ``RUN_PERF=1 pytest tests/perf -s``.  The
same measurement against a local daprd is in ``test_history_size_daprd.py``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope

from diagrid.identity.workflow import session_from_activity
from tests.perf import agent_stub
from tests.perf import history_size as hs

SMALL = hs.RunShape(llm_turns=3, tool_calls=7, payload_bytes=2048)


def _activity_ctx(request):
    return SimpleNamespace(
        workflow_id=request.workflowInstance.instanceId,
        get_propagated_history=lambda: PropagatedHistory.from_proto(
            request.propagatedHistory
        ),
    )


def test_calls_are_spread_over_turns():
    assert [SMALL.calls_in_turn(t) for t in (1, 2, 3)] == [3, 2, 2]


@pytest.mark.parametrize("sequential", [False, True])
def test_history_ends_at_the_last_run_tool_of_the_parent_run(sequential):
    shape = hs.RunShape(**{**SMALL.__dict__, "sequential": sequential})
    events = hs.build_history(shape)

    last = events[-1].taskScheduled
    assert last.name.endswith(".run_tool")
    assert last.historyPropagationScope == PropagationScope.OWN_HISTORY.value
    run_tools = [e for e in events if e.taskScheduled.name.endswith(".run_tool")]
    assert len(run_tools) == shape.tool_calls
    assert not any(e.HasField("childWorkflowInstanceCreated") for e in events)
    assert sum(e.HasField("executionStarted") for e in events) == 1


@pytest.mark.parametrize("scope", ["own_history", "start_event_only"])
def test_last_tool_call_carries_the_grant(scope):
    request = hs.last_tool_call_request(hs.build_history(SMALL), scope)

    session = session_from_activity(_activity_ctx(request))

    assert session is not None
    assert session.grant == "g" * SMALL.grant_bytes
    assert session.execution_id == hs.EXECUTION_ID


def test_no_propagation_carries_no_history():
    request = hs.last_tool_call_request(hs.build_history(SMALL), None)

    assert not request.HasField("propagatedHistory")


def test_own_history_grows_with_the_run_and_start_event_only_does_not():
    short = hs.measure(SMALL)
    longer = hs.measure(hs.RunShape(llm_turns=6, tool_calls=14, payload_bytes=2048))

    assert longer.own_history_request > 2 * short.own_history_request
    assert longer.start_event_only_request == short.start_event_only_request
    # Each tool result is in history twice: run_tool's result, then the input
    # of save_tool_results.
    assert short.own_history > (1 + 2 * SMALL.tool_calls) * SMALL.payload_bytes


def test_report_states_the_verdict():
    text = hs.report(hs.measure(SMALL))

    assert "4,194,304 B" in text
    assert "PASS" in text


def _offline_agent(shape):
    """Build the stub agent without a sidecar to read metadata from."""
    from dapr.clients.health import DaprHealth
    from dapr_agents.agents import base

    client = mock.MagicMock()
    client.return_value.__enter__.return_value.get_metadata.return_value = (
        SimpleNamespace(application_id="perf", registered_components=[])
    )
    with (
        mock.patch.object(DaprHealth, "wait_for_sidecar"),
        mock.patch.object(base, "DaprClient", client),
    ):
        return agent_stub.build_agent(shape)


def _drive(agent, ctx):
    """Run ``agent_workflow`` to the end, answering each task it yields."""
    from dapr_agents.agents import durable

    tasks = []
    llm_turns = 0
    with mock.patch.object(
        durable.wf, "when_all", lambda ts: SimpleNamespace(kind="when_all", tasks=ts)
    ):
        workflow = agent.agent_workflow(ctx, {"task": "look things up"})
        answer = None
        while True:
            try:
                task = workflow.send(answer)
            except StopIteration as done:
                return tasks, done.value
            tasks.append(task)
            if task.kind == "when_all":
                answer = [
                    {
                        "role": "tool",
                        "content": "r",
                        "name": "lookup",
                        "tool_call_id": t.kw["input"]["tool_call"]["id"],
                    }
                    for t in task.tasks
                ]
            elif task.name.endswith(".call_llm"):
                llm_turns += 1
                answer = (
                    {
                        "role": "assistant",
                        "content": "a",
                        "tool_calls": [agent_stub.tool_call(1, i) for i in range(2)],
                    }
                    if llm_turns == 1
                    else {"role": "assistant", "content": "done"}
                )
            else:
                answer = None


@pytest.mark.parametrize("sequential", [False, True])
def test_agent_workflow_runs_tools_as_activities_of_its_own_run(sequential):
    """``run_tool`` is an activity of the run that holds the grant.

    dapr-agents 1.2.0 ``agents/durable.py``: ``agent_workflow`` (line 620)
    dispatches each regular tool through ``self._schedule_run_tool`` (lines
    1029 and 1043), which calls ``ctx.call_activity(..., propagation=
    wf.PropagationScope.OWN_HISTORY)`` (line 1341) on the run's own context.
    ``call_child_workflow`` is used only for orchestrators and agent-as-tool
    calls, which a plain tool is not.

    Runs only with dapr-agents 1.2.0 or later installed (it skips otherwise,
    or fails under ``RUN_PERF``); ``uv.lock`` still pins 1.1.1, so CI skips it
    until the lock moves to 1.2.0.
    """
    agent_stub.require_dapr_agents(fail=bool(os.environ.get("RUN_PERF")))
    shape = hs.RunShape(llm_turns=1, tool_calls=2, sequential=sequential)
    agent = _offline_agent(shape)
    ctx = mock.Mock(instance_id="run-1", current_utc_datetime=hs._START)
    ctx.call_activity.side_effect = lambda name, **kw: SimpleNamespace(
        kind="activity", name=name, kw=kw
    )

    tasks, result = _drive(agent, ctx)

    assert result == {"role": "assistant", "content": "done"}
    ctx.call_child_workflow.assert_not_called()
    run_tools = [
        c for c in ctx.call_activity.call_args_list if c.args[0].endswith(".run_tool")
    ]
    assert [c.args[0] for c in run_tools] == [f"{hs.AGENT}.run_tool"] * 2
    assert all(
        c.kwargs["propagation"] == PropagationScope.OWN_HISTORY for c in run_tools
    )
    assert [c.kwargs["input"]["instance_id"] for c in run_tools] == ["run-1"] * 2
    # The order the model in history_size.build_history follows.
    names = [t.name.rsplit(".", 1)[-1] for t in tasks if t.kind == "activity"]
    assert names[:2] == ["record_initial_entry", "call_llm"]
    assert names[-4:-2] == ["save_tool_results", "call_llm"]


@pytest.mark.skipif(not os.environ.get("RUN_PERF"), reason="manual: set RUN_PERF=1")
def test_realistic_long_run():
    """50 LLM turns, 200 tool calls, 32 KiB per message and tool result."""
    result = hs.measure(hs.RunShape())
    print("\n" + hs.report(result))

    assert not result.passes
    assert result.start_event_only_request < hs.SCHEDULER_MAX_MESSAGE
