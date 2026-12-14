import json
import logging
import warnings
from types import SimpleNamespace
from unittest import mock

import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope
from dapr.ext.workflow._durabletask.internal import protos as pb

import diagrid.identity.workflow as wf
from diagrid.identity import SessionConfigurationError
from diagrid.identity.durable_agent import (
    session_headers_from_start,
    session_tool_call_headers,
)
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    reset_current_token,
    set_current_token,
)
from diagrid.identity.workflow import EXECUTION_HEADER, SESSION_HEADER

GRANT = "grant-secret-value"
SESSION_HEADERS = {SESSION_HEADER: GRANT, EXECUTION_HEADER: "exec-1"}


def _start(grant=GRANT, execution="exec-1"):
    from dapr_agents.types import WorkflowRunStart

    tags = {wf.SESSION_GRANT_TAG: grant} if grant is not None else {}
    return WorkflowRunStart(instance_id="run-1", execution_id=execution, tags=tags)


class _ActivityCtx:
    """A ``run_tool`` activity context whose run propagated its start event."""

    def __init__(self, grant=GRANT, workflow_id="run-1"):
        self.workflow_id = workflow_id
        event = pb.HistoryEvent(eventId=-1)
        started = event.executionStarted
        started.workflowInstance.instanceId = workflow_id
        started.workflowInstance.executionId.value = "exec-1"
        if grant is not None:
            started.tags[wf.SESSION_GRANT_TAG] = grant
        proto = pb.PropagatedHistory(scope=PropagationScope.OWN_HISTORY.value)
        proto.chunks.add(
            appId="app", instanceId=workflow_id, rawEvents=[event.SerializeToString()]
        )
        self._history = PropagatedHistory.from_proto(proto)

    def get_propagated_history(self):
        return self._history


@pytest.fixture(autouse=True)
def reset_warning(monkeypatch):
    monkeypatch.setattr(wf, "_missing_execution_warned", False)


@pytest.fixture
def user_token():
    """A caller's user token in the context, which tool calls must never send."""
    token = set_current_token("user-token-value")
    yield
    reset_current_token(token)


def _tool_call(name, arguments="{}"):
    return {
        "tool_call": {
            "id": "call-1",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        },
        "instance_id": "run-1",
    }


def _agent(tools, tool_call_headers, **options):
    from dapr_agents import DurableAgent
    from dapr_agents.llm.chat import ChatClientBase

    class _NoLLM(ChatClientBase):
        def generate(self, *_, **__):
            raise AssertionError("the LLM is not called")

        @classmethod
        def from_prompty(cls, *_, **__):
            raise NotImplementedError

    from dapr.clients.health import DaprHealth
    from dapr_agents.agents import base

    # No sidecar to read metadata from: the agent finds no components.
    client = mock.MagicMock()
    client.return_value.__enter__.return_value.get_metadata.return_value = (
        SimpleNamespace(application_id="app", registered_components=[])
    )
    with (
        mock.patch.object(DaprHealth, "wait_for_sidecar"),
        mock.patch.object(base, "DaprClient", client),
    ):
        return DurableAgent(
            name="assistant",
            llm=_NoLLM(),
            tools=tools,
            tool_call_headers=tool_call_headers,
            **options,
        )


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (_start(), SESSION_HEADERS),
        (_start(grant=None), {}),
        (_start(grant=""), {}),
    ],
    ids=["session", "no-grant-tag", "empty-grant"],
)
def test_session_headers_from_start(start, expected, user_token):
    assert session_headers_from_start(start) == expected


def test_grant_without_execution_sends_nothing(caplog):
    with caplog.at_level(logging.WARNING):
        assert session_headers_from_start(_start(execution="")) == {}
    assert "no execution ID" in caplog.text
    assert GRANT not in caplog.text


def _mcp_client(persistent):
    from dapr_agents.tool.mcp import MCPClient

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return MCPClient(persistent_connections=persistent)


def test_session_tool_call_headers_accepts_ephemeral_clients():
    clients = [_mcp_client(False), _mcp_client(False)]
    assert session_tool_call_headers(*clients) is session_headers_from_start
    assert session_tool_call_headers() is session_headers_from_start


def test_session_tool_call_headers_refuses_persistent_connections():
    with pytest.raises(SessionConfigurationError, match="persistent_connections"):
        session_tool_call_headers(_mcp_client(False), _mcp_client(True))


def test_session_tool_call_headers_refuses_a_non_client():
    with pytest.raises(TypeError, match="MCPClient"):
        session_tool_call_headers(object())


def test_configuration_error_is_a_value_error():
    assert issubclass(SessionConfigurationError, ValueError)


@pytest.mark.parametrize(
    ("grant", "expected"),
    [(GRANT, SESSION_HEADERS), (None, {})],
    ids=["run-with-user", "run-without-user"],
)
def test_run_tool_sets_the_session_headers(grant, expected, user_token):
    from dapr_agents import tool
    from dapr_agents.tool import get_tool_call_headers

    seen = []

    @tool
    def probe() -> str:
        """Record the headers this tool call would send."""
        seen.append(get_tool_call_headers())
        return "ok"

    agent = _agent([probe], session_tool_call_headers())
    result = agent.run_tool(_ActivityCtx(grant), _tool_call("Probe"))

    assert result["content"] == "ok"
    assert seen == [expected]


def test_run_tool_does_not_carry_headers_into_the_next_run(user_token):
    from dapr_agents import tool
    from dapr_agents.tool import get_tool_call_headers

    seen = []

    @tool
    def probe() -> str:
        """Record the headers this tool call would send."""
        seen.append(get_tool_call_headers())
        return "ok"

    agent = _agent([probe], session_tool_call_headers())
    agent.run_tool(_ActivityCtx(GRANT), _tool_call("Probe"))
    agent.run_tool(_ActivityCtx(None), _tool_call("Probe"))

    assert seen == [SESSION_HEADERS, {}]
    assert get_tool_call_headers() == {}


class _RecordingSidecar:
    """Stands in for the sidecar's MCP proxy: a real MCP server on loopback.

    Records the headers of every HTTP request it receives.
    """

    def __init__(self, refuse=False):
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("tools", stateless_http=True)

        @server.tool()
        def echo(text: str) -> str:
            """Echo the text back."""
            return text

        self.requests = []
        self.refuse = refuse
        self._app = server.streamable_http_app()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            self.requests.append(headers)
            if self.refuse and SESSION_HEADER in headers:
                from starlette.responses import JSONResponse

                refused = JSONResponse({"error": "invalid_grant"}, status_code=401)
                await refused(scope, receive, send)
                return
        await self._app(scope, receive, send)


@pytest.fixture
def sidecar():
    import socket
    import threading
    import time

    import uvicorn

    app = _RecordingSidecar()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "MCP server did not start"
        time.sleep(0.01)
    host, port = sock.getsockname()
    app.url = f"http://{host}:{port}/mcp"
    yield app
    server.should_exit = True
    thread.join(timeout=10)
    sock.close()


@pytest.mark.parametrize(
    ("grant", "expected"),
    [(GRANT, SESSION_HEADERS), (None, {})],
    ids=["run-with-user", "run-without-user"],
)
def test_mcp_tool_call_carries_the_session_on_the_wire(
    sidecar, grant, expected, user_token
):
    import asyncio

    mcp = _mcp_client(False)
    asyncio.run(mcp.connect_streamable_http("tools", sidecar.url))
    agent = _agent(mcp.get_all_tools(), session_tool_call_headers(mcp))
    sidecar.requests.clear()

    result = agent.run_tool(
        _ActivityCtx(grant), _tool_call("ToolsEcho", '{"text": "pong"}')
    )

    assert json.loads(result["content"])["structuredContent"] == {"result": "pong"}
    assert sidecar.requests, "the tool call reached no server"
    for headers in sidecar.requests:
        sent = {name: headers.get(name) for name in (SESSION_HEADER, EXECUTION_HEADER)}
        assert sent == {SESSION_HEADER: None, EXECUTION_HEADER: None, **expected}
        assert USER_TOKEN_HEADER.lower() not in headers
        assert "user-token-value" not in headers.values()


def test_refused_session_escapes_run_tool_as_a_cancellation(sidecar, user_token):
    """Pins what dapr-agents 1.2.0 does when the sidecar refuses the session.

    The MCP client's transport turns the 401 into a cancellation, which
    ``run_tool``'s ``except Exception`` does not catch: the refusal neither
    reaches the model as a tool error nor fails the activity as
    non-retryable.  When a dapr-agents release changes that, this fails, and
    the README's note on refused sessions needs revisiting.
    """
    import asyncio

    mcp = _mcp_client(False)
    asyncio.run(mcp.connect_streamable_http("tools", sidecar.url))
    agent = _agent(mcp.get_all_tools(), session_tool_call_headers(mcp))
    sidecar.refuse = True

    with pytest.raises(asyncio.CancelledError):
        agent.run_tool(_ActivityCtx(GRANT), _tool_call("ToolsEcho", '{"text": "pong"}'))
    assert any(SESSION_HEADER in headers for headers in sidecar.requests)
