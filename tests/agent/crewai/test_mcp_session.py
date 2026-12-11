# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for MCP tools that call their server as the run's user."""

import sys
from unittest import mock

import pytest
from crewai.mcp.config import MCPServerHTTP, MCPServerSSE
from crewai.mcp.exceptions import MCPAuthenticationError
from crewai.tools.mcp_native_tool import MCPNativeTool
from dapr.ext.workflow import TaskFailedError
from dapr.ext.workflow._durabletask.internal import protos as pb

from diagrid.agent.crewai import mcp_session, runner as runner_mod
from diagrid.agent.crewai import workflow as workflow_mod
from diagrid.agent.crewai.mcp_session import (
    SessionMCPTool,
    resolve_session_mcp_tools,
    session_server_config,
)
from diagrid.agent.crewai.models import (
    AgentConfig,
    AgentWorkflowInput,
    CallLlmInput,
    CallLlmOutput,
    ExecuteToolInput,
    ExecuteToolOutput,
    Message,
    MessageRole,
    TaskConfig,
    ToolCall,
    ToolDefinition,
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

    def test_not_the_sidecar_gets_no_session(self):
        server = _server(url="https://mcp.example.com/mcp")
        with workflow_session(SessionCtx("grant-a")):
            assert session_server_config(server).headers == {}


class TestSessionMCPTool:
    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_refusal_is_a_session_error(self, status):
        tool = SessionMCPTool(_native(), _server())
        refused = RuntimeError("tool failed")
        refused.__cause__ = MCPAuthenticationError(status)
        with mock.patch.object(MCPNativeTool, "_run", side_effect=refused):
            with pytest.raises(WorkflowSessionError):
                tool._run()


def test_resolve_wraps_only_http_servers(caplog):
    http = _server()
    agent = mock.Mock(mcps=[http, MCPServerSSE(url="http://sse")])

    with mock.patch.object(
        mcp_session, "_list_tools", return_value=[_native()]
    ) as list_tools:
        tools = resolve_session_mcp_tools(agent)

    (call,) = list_tools.call_args_list
    assert call.args[0] is agent
    assert call.args[1].url == http.url
    assert [t.server for t in tools] == [http]
    assert "MCPServerSSE" in caplog.text


def test_resolve_skips_a_server_that_fails_the_listing(caplog):
    agent = mock.Mock(mcps=[_server()])

    with mock.patch.object(
        mcp_session, "_list_tools", side_effect=ConnectionError("401")
    ):
        assert resolve_session_mcp_tools(agent) == []
    assert "skipping MCP server" in caplog.text


@pytest.fixture
def runner_cls(monkeypatch):
    def fake_base_init(self, name, **kwargs):
        self._name, self._state_store = name, None

    cls = runner_mod.DaprWorkflowAgentRunner
    monkeypatch.setattr(runner_mod.BaseWorkflowRunner, "__init__", fake_base_init)
    monkeypatch.setattr(cls, "_register_agent_metadata", lambda self, **kw: None)
    monkeypatch.setattr(cls, "_register_workflow_components", lambda s: None)
    return cls


def test_runner_lists_mcp_tools_per_run(monkeypatch, runner_cls):
    wrapped = SessionMCPTool(_native(), _server())
    resolve = mock.Mock(return_value=[wrapped])
    monkeypatch.setattr(mcp_session, "resolve_session_mcp_tools", resolve)

    agent = mock.Mock(tools=[], mcps=[_server()], max_iter=5)
    runner = runner_cls(agent, name="agent")

    resolve.assert_not_called()
    assert runner._get_agent_config().tool_definitions == []
    (source,) = workflow_mod._tool_sources
    assert [d.name for d in source()] == ["mcp_lookup"]
    assert get_registered_tool("mcp_lookup") is wrapped


def test_runner_skips_mcp_tools_whose_name_is_taken(monkeypatch, runner_cls, caplog):
    def search():
        """A static tool."""

    static = mock.Mock(spec=["func", "name", "description"], func=search)
    static.name, static.description = "search", "static search"
    first = SessionMCPTool(_native("lookup"), _server())
    duplicate = SessionMCPTool(_native("lookup"), _server(url="http://other/mcp"))
    clash = SessionMCPTool(_native("search"), _server())
    clash.name = "search"
    resolve = mock.Mock(return_value=[clash, first, duplicate])
    monkeypatch.setattr(mcp_session, "resolve_session_mcp_tools", resolve)

    agent = mock.Mock(tools=[static], mcps=[_server()], max_iter=5)
    runner_cls(agent, name="agent")

    (source,) = workflow_mod._tool_sources
    assert [d.name for d in source()] == ["mcp_lookup"]
    assert get_registered_tool("search") is static
    assert get_registered_tool("mcp_lookup") is first
    assert "skipping MCP tool search" in caplog.text
    assert "skipping MCP tool mcp_lookup from http://other/mcp" in caplog.text


def test_runner_without_identity_extra_names_it(monkeypatch, runner_cls):
    monkeypatch.setitem(sys.modules, "diagrid.agent.crewai.mcp_session", None)
    agent = mock.Mock(tools=[], mcps=[_server()], max_iter=5)
    with pytest.raises(ImportError, match=r"diagrid\[crewai,identity\]"):
        runner_cls(agent, name="agent")


def test_llm_activity_lists_session_tools_under_the_session(monkeypatch):
    from diagrid.identity.workflow import _current_workflow_session

    def source():
        grant = _current_workflow_session().grant
        return [ToolDefinition(name=f"t_{grant}", description="d")]

    workflow_mod.register_tool_source(source)
    completion = mock.Mock(side_effect=RuntimeError("stop"))
    monkeypatch.setattr("litellm.completion", completion)
    llm_input = CallLlmInput(
        agent_config=AgentConfig(role="r", goal="g", backstory="b", model="m"),
        task_config=TaskConfig(description="d", expected_output="e"),
        messages=[Message(role=MessageRole.USER, content="hi")],
    )
    with pytest.raises(RuntimeError, match="stop"):
        workflow_mod.call_llm_activity(SessionCtx("grant-a"), llm_input.to_dict())

    tools = completion.call_args.kwargs["tools"]
    assert [t["function"]["name"] for t in tools] == ["t_grant-a"]


def test_missing_tool_is_listed_again(monkeypatch):
    workflow_mod.register_tool_source(
        lambda: register_tool("lookup", lambda: "found") or []
    )
    payload = ExecuteToolInput(
        tool_call=ToolCall(id="c1", name="lookup", args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()
    out = execute_tool_activity(SessionCtx("grant-a"), payload)
    assert ExecuteToolOutput.from_dict(out).tool_result.result == "found"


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
        assert llm_kwargs["propagation"] is SESSION_PROPAGATION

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
