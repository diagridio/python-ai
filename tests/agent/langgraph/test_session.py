# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Node and condition activities run under the run's workflow session."""

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any, Dict, List, Optional
from unittest import mock

import httpx2
import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope
from dapr.ext.workflow._durabletask import task
from dapr.ext.workflow._durabletask.internal import helpers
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
    _session_tool_errors,
    agent_workflow,
    clear_registries,
    evaluate_condition_activity,
    execute_node_activity,
    make_node_activity,
    register_condition,
    register_node,
)
from diagrid.identity import errors as identity_errors
from diagrid.identity.errors import (
    SessionExpiredError,
    SessionForwardUnsupportedError,
    SessionInsufficientScopeError,
    SessionInvalidError,
)
from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER, DiagridIdentityAuth
from diagrid.identity.http import AsyncClient, Client
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    reset_current_token,
    set_current_token,
)
from diagrid.identity.workflow import (
    SESSION_PROPAGATION,
    _current_workflow_session,
    map_session_error,
)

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

    def test_concurrent_runs_never_share_a_session(self):
        transport, seen = _sent_headers()
        both_in_node = threading.Barrier(2, timeout=5)

        def node(state: Dict[str, Any]) -> Dict[str, Any]:
            # Both runs are inside their activity before either calls out.
            both_in_node.wait()
            return _calling_node(transport)(state)

        register_node("tool", node)
        runs = {"run-a": "grant-a", "run-b": "grant-b"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(
                    execute_node_activity, _Ctx(run, grant=grant), _node_input()
                )
                for run, grant in runs.items()
            ]
            for future in futures:
                future.result()
        assert len(seen) == 4
        for headers in seen:
            run = headers[EXECUTION_HEADER].removesuffix("-x")
            assert headers[SESSION_HEADER] == runs[run]


def _refusing_node(status: int, body: Dict[str, Any], challenge: str = ""):
    """A node whose tool call the sidecar refuses with *status*."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        headers = {"www-authenticate": challenge} if challenge else {}
        return httpx2.Response(status, json=body, headers=headers)

    def node(state: Dict[str, Any]) -> Dict[str, Any]:
        transport = httpx2.MockTransport(handler)
        auth = DiagridIdentityAuth()
        with Client(transport=transport, base_url=SIDECAR, auth=auth) as client:
            client.post("/mcp", json={"method": "tools/call"})
        return {"q": "done"}

    return node


def _assert_non_retryable(failure: BaseException, code: str) -> None:
    assert isinstance(failure, task.NonRetryableError)
    assert code in str(failure)
    assert GRANT not in str(failure)
    assert failure.__cause__ is None
    details = helpers.new_failure_details(failure)
    policy = task.RetryPolicy(
        first_retry_interval=timedelta(seconds=1), max_number_of_attempts=5
    )
    assert task.is_error_non_retryable(details.errorType, policy)


class TestSessionErrors:
    @pytest.mark.parametrize(
        "status, body, challenge, error",
        [
            (401, {}, "", SessionExpiredError),
            (403, {"error": "workflow.no_session"}, "", SessionInvalidError),
            (
                403,
                {"error": "workflow.forward_unsupported"},
                "",
                SessionForwardUnsupportedError,
            ),
            (
                403,
                {},
                'Bearer error="insufficient_scope"',
                SessionInsufficientScopeError,
            ),
        ],
    )
    def test_refused_session_fails_the_node_without_retry(
        self, status, body, challenge, error
    ):
        register_node("tool", _refusing_node(status, body, challenge))
        with pytest.raises(task.NonRetryableError) as caught:
            execute_node_activity(_Ctx(), _node_input())
        _assert_non_retryable(caught.value, error.code)
        assert error.description in str(caught.value)

    def test_wrapped_session_error_is_found(self):
        def node(state):
            try:
                raise SessionExpiredError()
            except SessionExpiredError as inner:
                group = ExceptionGroup("task group", [ValueError("x"), inner])
                raise RuntimeError("tool failed") from group

        register_node("tool", node)
        with pytest.raises(task.NonRetryableError) as caught:
            execute_node_activity(_Ctx(), _node_input())
        _assert_non_retryable(caught.value, SessionExpiredError.code)

    def test_condition_session_error_fails_without_retry(self):
        def route(state):
            raise SessionInvalidError()

        register_condition("route", route)
        cond_input = EvaluateConditionInput(
            source_node="tool",
            condition_name="route",
            channel_state=ChannelState(values={}),
        )
        with pytest.raises(task.NonRetryableError) as caught:
            evaluate_condition_activity(_Ctx(), cond_input.to_dict())
        _assert_non_retryable(caught.value, SessionInvalidError.code)

    def test_other_errors_are_left_alone(self):
        def node(state):
            raise ValueError("boom")

        register_node("tool", node)
        with pytest.raises(ValueError, match="boom"):
            execute_node_activity(_Ctx(), _node_input())

    def test_refusal_without_a_user_is_not_a_session_error(self):
        register_node("tool", _refusing_node(401, {}))
        execute_node_activity(_Ctx(grant=None), _node_input())


def _task_failure(activity, input_data: Dict[str, Any]) -> task.TaskFailedError:
    """Run *activity* and return the failure the workflow sees for it."""
    with pytest.raises(Exception) as caught:
        activity(_Ctx(), input_data)
    details = helpers.new_failure_details(caught.value)
    return task.TaskFailedError("activity failed", details)


def _graph_input(condition: Optional[str] = None) -> Dict[str, Any]:
    graph = GraphConfig(
        name="g",
        nodes=[NodeConfig(name="tool")],
        edges=[EdgeConfig(source="tool", target="__end__", condition=condition)],
        entry_point="tool",
    )
    return GraphWorkflowInput(
        graph_config=graph, channel_state=ChannelState(values={"q": "x"})
    ).to_dict()


def _workflow_ctx() -> mock.Mock:
    ctx = mock.Mock(is_replaying=True)
    ctx.is_patched.return_value = True
    return ctx


class TestRunOutput:
    def test_refused_node_puts_the_tool_error_in_the_output(self):
        register_node("tool", _refusing_node(403, {"error": "workflow.no_session"}))
        failure = _task_failure(execute_node_activity, _node_input())
        gen = agent_workflow(_workflow_ctx(), _graph_input())
        gen.send(None)
        with pytest.raises(StopIteration) as done:
            gen.throw(failure)
        output = done.value.value
        assert output["status"] == "error"
        assert output["error"] == f"Node failed: {failure.details.message}"
        assert SessionInvalidError.description in output["error"]
        assert GRANT not in output["error"]

    def test_refused_condition_puts_the_tool_error_in_the_output(self):
        def route(state):
            raise SessionExpiredError()

        register_condition("route", route)
        cond_input = EvaluateConditionInput(
            source_node="tool",
            condition_name="route",
            channel_state=ChannelState(values={}),
        )
        failure = _task_failure(evaluate_condition_activity, cond_input.to_dict())
        gen = agent_workflow(_workflow_ctx(), _graph_input(condition="route"))
        gen.send(None)
        gen.send([ExecuteNodeOutput(node_name="tool").to_dict()])
        with pytest.raises(StopIteration) as done:
            gen.throw(failure)
        output = done.value.value
        assert output["status"] == "error"
        assert failure.details.message in output["error"]
        assert SessionExpiredError.code in output["error"]

    def test_a_retryable_failure_with_the_same_text_still_fails_the_run(self):
        message = map_session_error(SessionExpiredError()).tool_error

        def node(state):
            raise ValueError(message)

        register_node("tool", node)
        failure = _task_failure(execute_node_activity, _node_input())
        gen = agent_workflow(_workflow_ctx(), _graph_input())
        gen.send(None)
        with pytest.raises(task.TaskFailedError):
            gen.throw(failure)

    def test_every_session_error_type_is_recognised(self):
        exported = [getattr(identity_errors, name) for name in identity_errors.__all__]
        session_types = [
            t
            for t in exported
            if isinstance(t, type)
            and issubclass(t, identity_errors.WorkflowSessionError)
            and t is not identity_errors.WorkflowSessionError
        ]
        assert session_types
        for error_type in session_types:
            assert map_session_error(error_type()).tool_error in _session_tool_errors()

    def test_a_bare_session_error_puts_the_tool_error_in_the_output(self):
        def node(state):
            raise identity_errors.WorkflowSessionError()

        register_node("tool", node)
        failure = _task_failure(execute_node_activity, _node_input())
        gen = agent_workflow(_workflow_ctx(), _graph_input())
        gen.send(None)
        with pytest.raises(StopIteration) as done:
            gen.throw(failure)
        output = done.value.value
        assert output["status"] == "error"
        assert identity_errors.WorkflowSessionError.description in output["error"]

    def test_a_subclass_defined_later_is_recognised(self):
        class LateSessionError(identity_errors.WorkflowSessionError):
            status = 403
            code = "late.code"
            description = "a refusal defined after import"

        tool_error = map_session_error(LateSessionError()).tool_error
        assert tool_error in _session_tool_errors()

    def test_the_error_names_the_refused_node(self):
        register_node("tool", _refusing_node(403, {"error": "workflow.no_session"}))
        with pytest.raises(Exception) as caught:
            execute_node_activity(_Ctx(), _node_input())
        details = helpers.new_failure_details(caught.value)
        graph = GraphConfig(
            name="g",
            nodes=[
                NodeConfig(name="a"),
                NodeConfig(name="ok"),
                NodeConfig(name="tool"),
            ],
            edges=[
                EdgeConfig(source="a", target="ok"),
                EdgeConfig(source="a", target="tool"),
                EdgeConfig(source="ok", target="__end__"),
                EdgeConfig(source="tool", target="__end__"),
            ],
            entry_point="a",
        )
        workflow_input = GraphWorkflowInput(
            graph_config=graph, channel_state=ChannelState(values={"q": "x"})
        ).to_dict()
        scheduled: Dict[str, task.CompletableTask] = {}

        def call_activity(activity, input, **kwargs):
            scheduled[input["node_name"]] = task.CompletableTask()
            return scheduled[input["node_name"]]

        ctx = _workflow_ctx()
        ctx.call_activity.side_effect = call_activity
        gen = agent_workflow(ctx, workflow_input)
        gen.send(None)
        gen.send([ExecuteNodeOutput(node_name="a").to_dict()])
        assert set(scheduled) == {"a", "ok", "tool"}
        scheduled["ok"].complete(ExecuteNodeOutput(node_name="ok").to_dict())
        scheduled["tool"].fail("activity failed", details)
        with pytest.raises(StopIteration) as done:
            gen.throw(scheduled["tool"].get_exception())
        output = done.value.value
        assert output["status"] == "error"
        assert output["error"] == f"Node 'tool' failed: {details.errorMessage}"

    def test_other_failures_still_fail_the_run(self):
        def node(state):
            raise ValueError("boom")

        register_node("tool", node)
        failure = _task_failure(execute_node_activity, _node_input())
        gen = agent_workflow(_workflow_ctx(), _graph_input())
        gen.send(None)
        with pytest.raises(task.TaskFailedError):
            gen.throw(failure)
