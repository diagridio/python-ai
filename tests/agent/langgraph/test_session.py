# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Node and condition activities run under the run's workflow session."""

from typing import Any, Dict, List, Optional
from unittest import mock

import httpx2
import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope
from dapr.ext.workflow._durabletask.internal import protos as pb

import diagrid.identity.workflow as wf
from diagrid.agent.langgraph.models import (
    ChannelState,
    EdgeConfig,
    EvaluateConditionInput,
    EvaluateConditionOutput,
    ExecuteNodeInput,
    ExecuteNodeOutput,
    GraphConfig,
    GraphWorkflowInput,
    NodeConfig,
)
from diagrid.agent.langgraph.workflow import (
    agent_workflow,
    clear_registries,
    evaluate_condition_activity,
    execute_node_activity,
    make_node_activity,
    register_condition,
    register_node,
)
from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER, DiagridIdentityAuth
from diagrid.identity.http import AsyncClient, Client
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    reset_current_token,
    set_current_token,
)
from diagrid.identity.workflow import SESSION_PROPAGATION, _current_workflow_session

GRANT = "grant-secret-value"
SIDECAR = "http://127.0.0.1:3500"


class _Ctx:
    """An activity context whose propagated history holds the run's start event."""

    def __init__(self, workflow_id: str = "run-1", grant: Optional[str] = GRANT):
        self.workflow_id = workflow_id
        self.task_id = 1
        event = pb.HistoryEvent(eventId=-1)
        event.executionStarted.workflowInstance.instanceId = workflow_id
        event.executionStarted.workflowInstance.executionId.value = f"{workflow_id}-x"
        if grant is not None:
            event.executionStarted.tags[wf.SESSION_GRANT_TAG] = grant
        proto = pb.PropagatedHistory(scope=PropagationScope.OWN_HISTORY.value)
        proto.chunks.add(
            appId="app", instanceId=workflow_id, rawEvents=[event.SerializeToString()]
        )
        self._history = PropagatedHistory.from_proto(proto)

    def get_propagated_history(self) -> PropagatedHistory:
        return self._history


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("DAPR_HTTP_ENDPOINT", "DAPR_RUNTIME_HOST", "DAPR_HTTP_PORT"):
        monkeypatch.delenv(name, raising=False)
    clear_registries()
    # An inbound user token in the caller's context must never reach a call.
    token = set_current_token("inbound-user-token")
    yield
    reset_current_token(token)
    clear_registries()


def _node_input(node: str = "tool") -> Dict[str, Any]:
    return ExecuteNodeInput(
        node_name=node, channel_state=ChannelState(values={"q": "x"})
    ).to_dict()


def _sent_headers() -> tuple:
    """A sidecar transport and the headers of every request it received."""
    seen: List[httpx2.Headers] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers)
        return httpx2.Response(200, json={})

    return httpx2.MockTransport(handler), seen


def _calling_node(transport: httpx2.MockTransport):
    """A node that calls the sidecar like an MCP tool, on a fresh client."""

    def node(state: Dict[str, Any]) -> Dict[str, Any]:
        auth = DiagridIdentityAuth()
        with Client(transport=transport, base_url=SIDECAR, auth=auth) as client:
            client.post("/mcp", json={"method": "initialize"})
            client.post("/mcp", json={"method": "tools/list"})
        return {"q": "done"}

    return node


class TestScheduling:
    def _run(self, ctx: mock.Mock) -> None:
        graph = GraphConfig(
            name="g",
            nodes=[NodeConfig(name="tool")],
            edges=[EdgeConfig(source="tool", target="__end__", condition="route")],
            entry_point="tool",
        )
        workflow_input = GraphWorkflowInput(
            graph_config=graph,
            channel_state=ChannelState(values={"q": "x"}),
            max_steps=5,
        )
        node_out = ExecuteNodeOutput(node_name="tool").to_dict()
        cond_out = EvaluateConditionOutput(next_nodes=["__end__"]).to_dict()
        with mock.patch("diagrid.agent.langgraph.workflow.when_all", side_effect=list):
            gen = agent_workflow(ctx, workflow_input.to_dict())
            gen.send(None)
            gen.send([node_out])
            with pytest.raises(StopIteration):
                gen.send(cond_out)

    @pytest.mark.parametrize("patched", [True, False])
    def test_node_and_condition_activities_propagate_the_session(self, patched):
        ctx = mock.Mock(is_replaying=True)
        ctx.is_patched.return_value = patched
        self._run(ctx)
        calls = ctx.call_activity.call_args_list
        assert len(calls) == 2
        for call in calls:
            assert call.kwargs["propagation"] is SESSION_PROPAGATION


class TestWrapping:
    def test_node_sees_the_session(self):
        seen = []
        register_node("tool", lambda state: seen.append(_current_workflow_session()))
        execute_node_activity(_Ctx(), _node_input())
        assert seen[0] == wf.WorkflowSession(GRANT, "run-1-x")
        assert _current_workflow_session() is None

    def test_per_node_activity_sees_the_session(self):
        seen = []
        register_node("tool", lambda state: seen.append(_current_workflow_session()))
        make_node_activity("tool")(_Ctx(), _node_input())
        assert seen[0] is not None

    def test_async_node_sees_the_session(self):
        seen = []

        async def node(state):
            seen.append(_current_workflow_session())
            return {}

        register_node("tool", node)
        execute_node_activity(_Ctx(), _node_input())
        assert seen[0] is not None

    def test_condition_sees_the_session(self):
        seen = []

        def route(state):
            seen.append(_current_workflow_session())
            return "__end__"

        register_condition("route", route)
        cond_input = EvaluateConditionInput(
            source_node="tool",
            condition_name="route",
            channel_state=ChannelState(values={}),
        )
        evaluate_condition_activity(_Ctx(), cond_input.to_dict())
        assert seen[0] is not None


class TestToolCalls:
    def test_calls_carry_the_session_and_no_user_token(self):
        transport, seen = _sent_headers()
        register_node("tool", _calling_node(transport))
        execute_node_activity(_Ctx(), _node_input())
        assert len(seen) == 2
        for headers in seen:
            assert headers[SESSION_HEADER] == GRANT
            assert headers[EXECUTION_HEADER] == "run-1-x"
            assert USER_TOKEN_HEADER not in headers

    def test_run_without_a_user_sends_neither_header(self):
        transport, seen = _sent_headers()
        register_node("tool", _calling_node(transport))
        execute_node_activity(_Ctx(grant=None), _node_input())
        assert len(seen) == 2
        for headers in seen:
            assert SESSION_HEADER not in headers
            assert EXECUTION_HEADER not in headers
            assert USER_TOKEN_HEADER not in headers

    def test_async_node_calls_carry_the_session(self):
        transport, seen = _sent_headers()

        async def node(state):
            auth = DiagridIdentityAuth()
            async with AsyncClient(
                transport=transport, base_url=SIDECAR, auth=auth
            ) as client:
                await client.post("/mcp", json={"method": "initialize"})
            return {}

        register_node("tool", node)
        execute_node_activity(_Ctx(), _node_input())
        assert seen[0][SESSION_HEADER] == GRANT

    def test_two_runs_each_send_their_own_session(self):
        transport, seen = _sent_headers()
        register_node("tool", _calling_node(transport))
        execute_node_activity(_Ctx("run-a", grant="grant-a"), _node_input())
        execute_node_activity(_Ctx("run-b", grant="grant-b"), _node_input())
        assert [h[SESSION_HEADER] for h in seen] == ["grant-a"] * 2 + ["grant-b"] * 2
