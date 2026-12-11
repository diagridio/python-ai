# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for MCP tools that call their server as the run's user."""

from unittest import mock

import httpx
import pytest
from crewai.mcp.config import MCPServerHTTP, MCPServerSSE
from crewai.mcp.exceptions import MCPAuthenticationError
from crewai.tools.mcp_native_tool import MCPNativeTool
from dapr.ext.workflow import TaskFailedError
from dapr.ext.workflow._durabletask.internal import protos as pb
from dapr.ext.workflow._durabletask.task import NonRetryableError

from diagrid.agent.crewai import mcp_session, runner as runner_mod
from diagrid.agent.crewai.mcp_session import (
    SessionMCPTool,
    resolve_session_mcp_tools,
    session_server_config,
)
from diagrid.agent.crewai.models import (
    AgentConfig,
    AgentWorkflowInput,
    CallLlmOutput,
    ExecuteToolInput,
    ExecuteToolOutput,
    Message,
    MessageRole,
    TaskConfig,
    ToolCall,
    ToolResult,
)
from diagrid.agent.crewai.workflow import (
    WorkflowSessionError,
    agent_workflow,
    clear_tool_registry,
    execute_tool_activity,
    get_registered_tool,
    register_tool,
)
from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER
from diagrid.identity.outbound import USER_TOKEN_HEADER, _current_user_token
from diagrid.identity.workflow import SESSION_PROPAGATION, workflow_session

from .session_ctx import SessionCtx

SIDECAR = "http://127.0.0.1:3500"
MCP_URL = f"{SIDECAR}/v1.0/invoke/mcp/method/mcp"


@pytest.fixture(autouse=True)
def _sidecar(monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", SIDECAR)
    clear_tool_registry()
    yield
    clear_tool_registry()


def _server(url=MCP_URL, headers=None):
    return MCPServerHTTP(url=url, headers=headers)


def _native(name="lookup"):
    return MCPNativeTool(
        client_factory=mock.Mock(side_effect=AssertionError("shared client used")),
        tool_name=name,
        tool_schema={"description": "Look a thing up"},
        server_name="mcp",
    )


class TestSessionServerConfig:
    def test_merges_session_headers_into_a_copy(self):
        server = _server(headers={"X-Trace": "t", USER_TOKEN_HEADER: "static"})
        token = _current_user_token.set("caller-token")
        try:
            with workflow_session(SessionCtx("grant-a", "exec-a")):
                copy = session_server_config(server)
        finally:
            _current_user_token.reset(token)

        assert copy is not server
        assert copy.headers == {
            "X-Trace": "t",
            SESSION_HEADER: "grant-a",
            EXECUTION_HEADER: "exec-a",
        }
        assert server.headers == {"X-Trace": "t", USER_TOKEN_HEADER: "static"}
        assert copy.url == server.url

    def test_no_user_sends_neither_header(self):
        server = _server(headers={"X-Trace": "t"})
        with workflow_session(SessionCtx(grant=None)):
            assert session_server_config(server).headers == {"X-Trace": "t"}
        assert session_server_config(server).headers == {"X-Trace": "t"}

    def test_not_the_sidecar_gets_no_session(self):
        server = _server(url="https://mcp.example.com/mcp")
        with workflow_session(SessionCtx("grant-a")):
            assert session_server_config(server).headers == {}


class TestSessionMCPTool:
    def test_builds_a_client_per_call_from_a_fresh_copy(self):
        server = _server(headers={"X-Trace": "t"})
        tool = SessionMCPTool(_native(), server)
        seen = []

        def fake_run(self, **kwargs):
            seen.append(self._client_factory())
            return "ok"

        with (
            mock.patch.object(mcp_session, "_new_client", side_effect=lambda s: s),
            mock.patch.object(MCPNativeTool, "_run", fake_run),
        ):
            for grant in ("grant-a", "grant-b"):
                with workflow_session(SessionCtx(grant)):
                    assert tool._run(q="x") == "ok"

        assert [s.headers[SESSION_HEADER] for s in seen] == ["grant-a", "grant-b"]
        assert seen[0] is not seen[1]
        assert server.headers == {"X-Trace": "t"}

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_refusal_is_a_session_error(self, status):
        tool = SessionMCPTool(_native(), _server())
        refused = RuntimeError("tool failed")
        refused.__cause__ = MCPAuthenticationError(status)
        with mock.patch.object(MCPNativeTool, "_run", side_effect=refused):
            with pytest.raises(WorkflowSessionError):
                tool._run()

    def test_other_failures_pass_through(self):
        tool = SessionMCPTool(_native(), _server())
        request = httpx.Request("POST", MCP_URL)
        failed = httpx.HTTPStatusError(
            "boom", request=request, response=httpx.Response(500, request=request)
        )
        with mock.patch.object(MCPNativeTool, "_run", side_effect=failed):
            with pytest.raises(httpx.HTTPStatusError):
                tool._run()

    def test_exposes_the_tool_for_registration(self):
        tool = SessionMCPTool(_native(), _server())
        assert tool.name == "mcp_lookup"
        assert tool.description.endswith("Look a thing up")
        assert tool.result_as_answer is False


def test_resolve_wraps_only_http_servers(caplog):
    http = _server()
    agent = mock.Mock(mcps=[http, MCPServerSSE(url="http://sse")])
    agent.get_mcp_tools.return_value = [_native()]

    tools = resolve_session_mcp_tools(agent)

    agent.get_mcp_tools.assert_called_once_with([http])
    assert [t.server for t in tools] == [http]
    assert "MCPServerSSE" in caplog.text


def test_runner_registers_mcp_tools(monkeypatch):
    wrapped = SessionMCPTool(_native(), _server())
    monkeypatch.setattr(
        mcp_session, "resolve_session_mcp_tools", lambda agent: [wrapped]
    )

    def fake_base_init(self, name, **kwargs):
        self._name, self._state_store = name, None

    runner_cls = runner_mod.DaprWorkflowAgentRunner
    monkeypatch.setattr(runner_mod.BaseWorkflowRunner, "__init__", fake_base_init)
    monkeypatch.setattr(runner_cls, "_register_agent_metadata", lambda self, **kw: None)
    monkeypatch.setattr(runner_cls, "_register_workflow_components", lambda s: None)

    agent = mock.Mock(tools=[], mcps=[_server()], max_iter=5)
    runner = runner_cls(agent, name="agent")

    assert get_registered_tool("mcp_lookup") is wrapped
    definitions = runner._get_agent_config().tool_definitions
    assert [d.name for d in definitions] == ["mcp_lookup"]


class TestExecuteToolActivity:
    def _input(self, name="lookup"):
        return ExecuteToolInput(
            tool_call=ToolCall(id="c1", name=name, args={}),
            agent_role="r",
            session_id="s",
        ).to_dict()

    def test_tool_runs_under_the_session(self):
        from diagrid.identity.workflow import _current_workflow_session

        register_tool("lookup", lambda: _current_workflow_session().grant)
        out = execute_tool_activity(SessionCtx("grant-a"), self._input())
        assert ExecuteToolOutput.from_dict(out).tool_result.result == "grant-a"
        assert _current_workflow_session() is None

    def test_session_error_is_non_retryable(self):
        def refuse():
            raise WorkflowSessionError("refused")

        register_tool("lookup", refuse)
        with pytest.raises(NonRetryableError, match="refused"):
            execute_tool_activity(SessionCtx("grant-a"), self._input())

    def test_other_errors_stay_tool_results(self):
        def boom():
            raise ValueError("boom")

        register_tool("lookup", boom)
        out = execute_tool_activity(SessionCtx("grant-a"), self._input())
        assert ExecuteToolOutput.from_dict(out).tool_result.error == "boom"


class _WorkflowCtx:
    def __init__(self):
        self.calls = []

    def call_activity(self, fn, **kwargs):
        self.calls.append((fn, kwargs))
        return fn.__name__


def _workflow_input():
    return AgentWorkflowInput(
        agent_config=AgentConfig(role="r", goal="g", backstory="b", model="m"),
        task_config=TaskConfig(description="d", expected_output="e"),
        messages=[Message(role=MessageRole.USER, content="hi")],
        session_id="s",
        max_iterations=2,
    ).to_dict()


def _llm(tool_calls):
    return CallLlmOutput(
        message=Message(
            role=MessageRole.ASSISTANT, content="done", tool_calls=tool_calls
        ),
        is_final=not tool_calls,
    ).to_dict()


def _failed(error_type, message):
    details = pb.TaskFailureDetails(errorType=error_type, errorMessage=message)
    return TaskFailedError("activity failed", details)


class TestAgentWorkflow:
    def test_tool_activity_propagates_the_session(self):
        ctx = _WorkflowCtx()
        gen = agent_workflow(ctx, _workflow_input())
        next(gen)
        gen.send(_llm([ToolCall(id="c1", name="lookup", args={})]))
        result = ExecuteToolOutput(
            tool_result=ToolResult(tool_call_id="c1", tool_name="lookup", result="x")
        ).to_dict()
        gen.send(result)
        with pytest.raises(StopIteration):
            gen.send(_llm([]))

        (llm_fn, llm_kwargs), (tool_fn, tool_kwargs) = ctx.calls[:2]
        assert tool_fn is execute_tool_activity
        assert tool_kwargs["propagation"] is SESSION_PROPAGATION
        assert "propagation" not in llm_kwargs

    def test_session_error_reaches_the_model(self):
        ctx = _WorkflowCtx()
        gen = agent_workflow(ctx, _workflow_input())
        next(gen)
        gen.send(_llm([ToolCall(id="c1", name="lookup", args={})]))
        gen.throw(_failed("NonRetryableError", "session refused"))
        with pytest.raises(StopIteration) as done:
            gen.send(_llm([]))

        messages = done.value.value["messages"]
        tool_message = next(m for m in messages if m["role"] == "tool")
        assert tool_message["content"] == "Error: session refused"
        assert tool_message["tool_call_id"] == "c1"

    def test_other_failures_fail_the_workflow(self):
        ctx = _WorkflowCtx()
        gen = agent_workflow(ctx, _workflow_input())
        next(gen)
        gen.send(_llm([ToolCall(id="c1", name="lookup", args={})]))
        with pytest.raises(TaskFailedError):
            gen.throw(_failed("ValueError", "boom"))
