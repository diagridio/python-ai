# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The history a DurableAgent run propagates to its tool calls.

The realistic long run is manual: ``RUN_PERF=1 pytest tests/perf -s``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope

from diagrid.identity.workflow import session_from_activity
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


def test_durable_agent_schedules_run_tool_as_an_activity_of_its_own_run():
    durable = pytest.importorskip("dapr_agents.agents.durable")
    schedule = getattr(durable.DurableAgent, "_schedule_run_tool", None)
    if schedule is None:
        pytest.skip("installed dapr-agents predates tool_call_headers")
    agent = SimpleNamespace(
        _tool_call_headers=lambda start: {},
        _activity_name=lambda fn: "run_tool",
        run_tool=object(),
        _retry_policy=None,
    )
    ctx = mock.Mock()

    schedule(agent, ctx, {"order": 0})

    ctx.call_activity.assert_called_once_with(
        "run_tool",
        input={"order": 0},
        retry_policy=None,
        propagation=PropagationScope.OWN_HISTORY,
    )
    ctx.call_child_workflow.assert_not_called()


@pytest.mark.skipif(not os.environ.get("RUN_PERF"), reason="manual: set RUN_PERF=1")
def test_realistic_long_run():
    """50 LLM turns, 200 tool calls, 32 KiB per message and tool result."""
    result = hs.measure(hs.RunShape())
    print("\n" + hs.report(result))

    assert not result.passes
    assert result.start_event_only_request < hs.PASS_THRESHOLD
