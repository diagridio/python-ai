# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for MCP tools that call their server as the run's user."""

import sys
from unittest import mock

import pytest
from crewai.mcp.config import MCPServerHTTP, MCPServerSSE, MCPServerStdio
from crewai.mcp.exceptions import MCPAuthenticationError
from crewai.mcp.transports.base import TransportType
from crewai.tools.mcp_native_tool import MCPNativeTool
from dapr.ext.workflow import TaskFailedError
from dapr.ext.workflow._durabletask.internal import protos as pb

from diagrid.agent.crewai import mcp_session, runner as runner_mod
from diagrid.agent.crewai import workflow as workflow_mod
from diagrid.agent.crewai.mcp_session import (
    SessionMCPTool,
    _SessionResolver,
    _SessionSSETransport,
    _SessionTransport,
    find_session_error,
    resolve_session_mcp_tools,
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
    agent_workflow,
    clear_tool_registry,
    execute_tool_activity,
    get_registered_tool,
    register_tool,
)
from diagrid.identity.errors import SessionInvalidError, WorkflowSessionError
from diagrid.identity.workflow import (
    SESSION_PROPAGATION,
    WorkflowSession,
    workflow_session,
)

from .session_ctx import SessionCtx

SIDECAR = "http://127.0.0.1:3500"
MCP_URL = f"{SIDECAR}/v1.0/invoke/mcp/method/mcp"
SSE_URL = f"{SIDECAR}/v1.0/invoke/mcp/method/sse"


@pytest.fixture(autouse=True)
def _sidecar(monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", SIDECAR)
    clear_tool_registry()
    yield
    clear_tool_registry()


def _server(url=MCP_URL, headers=None):
    return MCPServerHTTP(url=url, headers=headers)


def _sse_server(url=SSE_URL, headers=None):
    return MCPServerSSE(url=url, headers=headers)


def _native(name="lookup"):
    return MCPNativeTool(
        client_factory=mock.Mock(side_effect=AssertionError("shared client used")),
        tool_name=name,
        tool_schema={"description": "Look a thing up"},
        server_name="mcp",
    )


def _wrapped(cause):
    """*cause* inside an anyio group inside CrewAI's error, as a tool raises it."""
    try:
        raise RuntimeError("Error executing MCP tool lookup") from ExceptionGroup(
            "task group", [cause]
        )
    except RuntimeError as e:
        return e


class TestFindSessionError:
    def test_finds_it_through_causes_and_groups(self):
        refused = SessionInvalidError()
        assert find_session_error(_wrapped(refused)) is refused

    def test_none_for_any_other_failure(self):
        assert find_session_error(_wrapped(MCPAuthenticationError(403))) is None


class TestSessionMCPTool:
    @pytest.mark.parametrize("server", [_server, _sse_server])
    def test_a_refused_session_raises_the_session_error(self, server):
        tool = SessionMCPTool(_native(), server())
        refused = SessionInvalidError()
        with mock.patch.object(MCPNativeTool, "_run", side_effect=_wrapped(refused)):
            with pytest.raises(WorkflowSessionError) as raised:
                tool._run()
        assert raised.value is refused

    @pytest.mark.parametrize("status", [401, 403])
    def test_a_plain_auth_refusal_is_not_a_session_error(self, status):
        """A server refusing the user is not the sidecar refusing the session."""
        tool = SessionMCPTool(_native(), _server())
        failure = _wrapped(MCPAuthenticationError(status))
        with mock.patch.object(MCPNativeTool, "_run", side_effect=failure):
            with pytest.raises(RuntimeError) as raised:
                tool._run()
        assert not isinstance(raised.value, WorkflowSessionError)

    def test_each_call_binds_the_activity_session(self):
        tool = SessionMCPTool(_native(), _server())
        with workflow_session(SessionCtx("grant-a", "exec-a")):
            client = tool._new_client(
                WorkflowSession(grant="grant-a", execution_id="exec-a")
            )
        assert isinstance(client.transport, _SessionTransport)
        assert client.transport._session.grant == "grant-a"

    def test_an_sse_server_calls_over_sse(self):
        tool = SessionMCPTool(_native(), _sse_server())
        client = tool._new_client(
            WorkflowSession(grant="grant-a", execution_id="exec-a")
        )
        assert isinstance(client.transport, _SessionSSETransport)
        assert client.transport.url == SSE_URL
        assert client.transport.transport_type is TransportType.SSE
        assert client.transport._session.grant == "grant-a"


def test_listing_uses_a_transport_bound_to_the_current_session():
    with workflow_session(SessionCtx("grant-a", "exec-a")):
        transport, name = _SessionResolver._create_transport(_server())
    assert isinstance(transport, _SessionTransport)
    assert not isinstance(transport, _SessionSSETransport)
    assert transport._session.grant == "grant-a" and name


def test_listing_an_sse_server_uses_an_sse_transport_bound_to_the_session():
    with workflow_session(SessionCtx("grant-a", "exec-a")):
        transport, name = _SessionResolver._create_transport(_sse_server())
    assert isinstance(transport, _SessionSSETransport)
    assert transport._session.grant == "grant-a" and name


def test_listing_refuses_a_server_that_cannot_run_as_the_user():
    stdio = MCPServerStdio(command="mcp-server")
    with pytest.raises(ValueError, match="run as the user"):
        _SessionResolver._create_transport(stdio)


def test_resolve_wraps_http_and_sse_servers(caplog):
    http, sse = _server(), _sse_server()
    http.cache_tools_list = sse.cache_tools_list = True
    stdio = MCPServerStdio(command="mcp-server")
    agent = mock.Mock(mcps=[http, sse, stdio, "https://mcp.example.com/mcp"])
    with mock.patch.object(
        _SessionResolver, "resolve", side_effect=lambda servers: [_native()]
    ) as resolve:
        tools = resolve_session_mcp_tools(agent)

    # CrewAI's listing cache is shared by every user, so it is never used.
    listed = [call.args[0][0] for call in resolve.call_args_list]
    assert [s.url for s in listed] == [http.url, sse.url]
    assert [type(s) for s in listed] == [MCPServerHTTP, MCPServerSSE]
    assert all(s.cache_tools_list is False for s in listed)
    assert http.cache_tools_list is True and sse.cache_tools_list is True
    assert [t.server for t in tools] == [http, sse]
    assert all(t._new_client(None).cache_tools_list is False for t in tools)
    assert "MCPServerStdio" in caplog.text
    assert "'str'" in caplog.text


def test_resolve_skips_a_server_that_fails_the_listing(caplog):
    agent = mock.Mock(mcps=[_server()])
    failure = _wrapped(SessionInvalidError())
    with mock.patch.object(_SessionResolver, "resolve", side_effect=failure):
        assert resolve_session_mcp_tools(agent) == []
    assert "skipping MCP server" in caplog.text
    assert "workflow.no_session" in caplog.text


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


def _named(name, url=MCP_URL):
    native = _native(name)
    return SessionMCPTool(native, _server(url=url))


def test_runner_skips_mcp_tools_whose_name_is_taken(monkeypatch, runner_cls, caplog):
    def mcp_lookup():
        """A static tool named like an MCP one."""

    static = mock.Mock(func=mcp_lookup, spec=["func", "description"])
    static.description = "static"
    listings = [
        # Clashes with a static tool, and twice within one listing.
        [_named("lookup"), _named("dup"), _named("dup"), _named("ok")],
        # Another server whose tool sanitizes to a name already registered.
        [_named("ok", url=f"{SIDECAR}/v1.0/invoke/other/method/mcp")],
    ]
    resolve = mock.Mock(side_effect=listings)
    monkeypatch.setattr(mcp_session, "resolve_session_mcp_tools", resolve)
    agent = mock.Mock(tools=[static], mcps=[_server()], max_iter=5)
    runner_cls(agent, name="agent")

    (source,) = workflow_mod._tool_sources
    assert [d.name for d in source()] == ["mcp_ok"]
    first = get_registered_tool("mcp_ok")
    assert source() == []
    assert get_registered_tool("mcp_ok") is first
    assert get_registered_tool("mcp_lookup") is static
    assert "skipping MCP tool mcp_dup" in caplog.text
    assert "skipping MCP tool mcp_lookup" in caplog.text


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


def _llm_input():
    return CallLlmInput(
        agent_config=AgentConfig(role="r", goal="g", backstory="b", model="m"),
        task_config=TaskConfig(description="d", expected_output="e"),
        messages=[Message(role=MessageRole.USER, content="hi")],
    ).to_dict()


def test_llm_activity_lists_once_per_run(monkeypatch):
    source = mock.Mock(return_value=[ToolDefinition(name="t", description="d")])
    workflow_mod.register_tool_source(source)
    completion = mock.Mock(side_effect=RuntimeError("stop"))
    monkeypatch.setattr("litellm.completion", completion)
    for ctx in (SessionCtx("g", instance="run-a"), SessionCtx("g", instance="run-a")):
        with pytest.raises(RuntimeError, match="stop"):
            workflow_mod.call_llm_activity(ctx, _llm_input())
    assert source.call_count == 1
    with pytest.raises(RuntimeError, match="stop"):
        workflow_mod.call_llm_activity(SessionCtx("g", instance="run-b"), _llm_input())
    assert source.call_count == 2


def _tool_call(name):
    return ExecuteToolInput(
        tool_call=ToolCall(id="c1", name=name, args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()


def test_a_run_cannot_call_a_tool_only_another_run_listed(monkeypatch):
    from diagrid.identity.workflow import _current_workflow_session

    def source():
        # Only grant-a's user is shown the tool.
        if _current_workflow_session().grant != "grant-a":
            return []
        register_tool("secret", lambda: "found")
        return [ToolDefinition(name="secret", description="d")]

    workflow_mod.register_tool_source(source)
    ctx_a = SessionCtx("grant-a", instance="run-a")
    out = execute_tool_activity(ctx_a, _tool_call("secret"))
    assert ExecuteToolOutput.from_dict(out).tool_result.result == "found"

    ctx_b = SessionCtx("grant-b", instance="run-b")
    out = execute_tool_activity(ctx_b, _tool_call("secret"))
    result = ExecuteToolOutput.from_dict(out).tool_result
    assert result.result is None and "not found" in result.error


def test_static_tools_skip_the_listing():
    source = mock.Mock(return_value=[])
    workflow_mod.register_tool_source(source)
    register_tool("static", lambda: "ok")
    out = execute_tool_activity(SessionCtx("g"), _tool_call("static"))
    assert ExecuteToolOutput.from_dict(out).tool_result.result == "ok"
    source.assert_not_called()


def test_missing_tool_is_listed_again(monkeypatch):
    workflow_mod.register_tool_source(
        lambda: (
            register_tool("lookup", lambda: "found")
            or [ToolDefinition(name="lookup", description="d")]
        )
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
