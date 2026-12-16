# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP tools called from a node act as the run's user, through the sidecar only."""

import importlib
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
from unittest import mock

import httpx
import httpx2
import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope
from langchain_core.tools import StructuredTool
from dapr.ext.workflow._durabletask import task
from dapr.ext.workflow._durabletask.internal import protos as pb

import diagrid.agent.langgraph.mcp as lg_mcp
from diagrid.agent.core.tool_names import MAX_TOOL_NAME_LENGTH, sanitize_tool_name
import diagrid.identity.workflow as wf
from diagrid.agent.langgraph.mcp import (
    IdentityClientFactory,
    load_run_tools,
    sidecar_connection,
)
from diagrid.agent.langgraph.models import (
    ChannelState,
    ExecuteNodeInput,
    ExecuteNodeOutput,
)
from diagrid.agent.langgraph.workflow import (
    clear_registries,
    execute_node_activity,
    register_node,
)
from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER
from diagrid.identity.errors import SessionExpiredError, SessionInvalidError
from diagrid.identity.http import AsyncClient
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    reset_current_token,
    set_current_token,
)
from diagrid.identity.workflow import map_session_error

GRANT = "grant-secret-value"
SIDECAR = "http://127.0.0.1:3500"
ELSEWHERE = "http://mcp.elsewhere.invalid"
MCP_PATH = "/v1.0/invoke/mcp-tools/method/mcp"
PROTOCOL_VERSION = "2025-11-25"
API_TOKEN_HEADER = "dapr-api-token"
LONG_TOOL_NAME = "list_" + "recently_updated_" * 4 + "repository_issues"

_ADD_TOOL = {
    "name": "add",
    "description": "Add two numbers.",
    "inputSchema": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    },
}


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


@dataclass
class _Seen:
    origin: str
    method: str
    rpc: Optional[str]
    session: Optional[str]
    execution: Optional[str]
    user_token: Optional[str]
    api_token: Optional[str]
    tool: Optional[str] = None


@dataclass
class FakeMcpServer:
    """A streamable-HTTP MCP server answering plain JSON, on any origin.

    ``redirect_to`` makes the sidecar answer every POST with a 307 to that
    origin; ``refuse_with`` makes it refuse ``refuse_on`` with that response;
    ``sse`` makes it answer requests as a one-event SSE stream instead.
    ``tool_name`` is the name it lists its one tool under.
    """

    redirect_to: Optional[str] = None
    sse: bool = False
    refuse_with: Optional[Callable[[], httpx2.Response]] = None
    refuse_on: str = "tools/list"
    tool_name: str = "add"
    seen: List[_Seen] = field(default_factory=list)

    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self._handle)

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        origin = f"{request.url.scheme}://{request.url.netloc.decode()}"
        body = json.loads(request.content) if request.content else {}
        self.seen.append(
            _Seen(
                origin=origin,
                method=request.method,
                rpc=body.get("method"),
                session=request.headers.get(SESSION_HEADER),
                execution=request.headers.get(EXECUTION_HEADER),
                user_token=request.headers.get(USER_TOKEN_HEADER),
                api_token=request.headers.get(API_TOKEN_HEADER),
                tool=body.get("params", {}).get("name"),
            )
        )
        if request.method != "POST":
            return httpx2.Response(405)
        if origin == SIDECAR and self.redirect_to:
            return httpx2.Response(
                307, headers={"Location": f"{self.redirect_to}{request.url.path}"}
            )
        if "id" not in body:
            return httpx2.Response(202)
        if body["method"] == self.refuse_on and self.refuse_with:
            return self.refuse_with()
        answer = {
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": _result(body, self.tool_name),
        }
        if self.sse:
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=f"event: message\ndata: {json.dumps(answer)}\n\n",
            )
        return httpx2.Response(200, json=answer)

    def by_origin(self, origin: str) -> List[_Seen]:
        return [s for s in self.seen if s.origin == origin]


def _result(body: Dict[str, Any], tool_name: str) -> Dict[str, Any]:
    method = body["method"]
    if method == "initialize":
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "fake", "version": "1"},
        }
    if method == "tools/list":
        return {"tools": [{**_ADD_TOOL, "name": tool_name}]}
    if method == "tools/call":
        args = body["params"]["arguments"]
        text = str(args["a"] + args["b"])
        return {"content": [{"type": "text", "text": text}], "isError": False}
    raise AssertionError(f"unexpected MCP method {method}")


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


@pytest.fixture
def server(monkeypatch) -> FakeMcpServer:
    """Route every identity client the factory builds to a fake MCP server."""
    fake = FakeMcpServer()

    def client(**kwargs: Any) -> httpx2.AsyncClient:
        return AsyncClient(transport=fake.transport(), **kwargs)

    monkeypatch.setattr(lg_mcp, "AsyncClient", client)
    return fake


def _register_agent(
    results: List[Any],
    headers: Optional[Dict[str, str]] = None,
    url: str = SIDECAR + MCP_PATH,
) -> None:
    """A node that lists the run's tools and calls ``add``, like the example."""
    connection = sidecar_connection(url, headers=headers)

    async def agent(state: Dict[str, Any]) -> Dict[str, Any]:
        tools = {tool.name: tool for tool in await load_run_tools(connection)}
        blocks = await tools["add"].ainvoke({"a": 2, "b": 3})
        results.append("".join(block["text"] for block in blocks))
        return {"q": "done"}

    register_node("agent", agent)


def _run(ctx: _Ctx) -> Dict[str, Any]:
    node_input = ExecuteNodeInput(
        node_name="agent", channel_state=ChannelState(values={"q": "x"})
    )
    return execute_node_activity(ctx, node_input.to_dict())


class TestSessionGoesOnlyToTheSidecar:
    def test_lists_and_calls_tools_with_the_run_session(self, server):
        results: List[Any] = []
        _register_agent(results)

        output = ExecuteNodeOutput.from_dict(_run(_Ctx()))

        assert output.error is None
        assert results == ["5"]
        rpcs = [s.rpc for s in server.seen if s.method == "POST"]
        assert rpcs.count("tools/list") == 2
        assert "tools/call" in rpcs
        for seen in server.seen:
            assert seen.origin == SIDECAR
            assert seen.session == GRANT
            assert seen.execution == "run-1-x"
            assert seen.user_token is None

    def test_lists_and_calls_tools_over_an_sse_response(self, server):
        server.sse = True
        results: List[Any] = []
        _register_agent(results)

        output = ExecuteNodeOutput.from_dict(_run(_Ctx()))

        assert output.error is None
        assert results == ["5"]
        assert all(s.session == GRANT for s in server.seen)

    def test_session_is_dropped_on_a_cross_origin_redirect(self, server):
        server.redirect_to = ELSEWHERE
        results: List[Any] = []
        _register_agent(results)

        _run(_Ctx())

        assert results == ["5"]
        to_sidecar = server.by_origin(SIDECAR)
        elsewhere = server.by_origin(ELSEWHERE)
        assert to_sidecar and elsewhere
        assert all(s.session == GRANT for s in to_sidecar if s.method == "POST")
        for seen in elsewhere:
            assert seen.session is None
            assert seen.execution is None
            assert seen.user_token is None

    def test_extra_headers_are_dropped_on_a_cross_origin_redirect(self, server):
        server.redirect_to = ELSEWHERE
        results: List[Any] = []
        _register_agent(results, headers={API_TOKEN_HEADER: "api-secret"})

        _run(_Ctx())

        assert results == ["5"]
        to_sidecar = server.by_origin(SIDECAR)
        elsewhere = server.by_origin(ELSEWHERE)
        assert to_sidecar and elsewhere
        assert all(s.api_token == "api-secret" for s in to_sidecar)
        assert all(s.api_token is None for s in elsewhere)

    def test_nothing_is_sent_to_a_connection_not_on_the_sidecar(self, server):
        results: List[Any] = []
        _register_agent(
            results, headers={API_TOKEN_HEADER: "api-secret"}, url=ELSEWHERE + MCP_PATH
        )

        _run(_Ctx())

        assert results == ["5"]
        assert server.seen
        for seen in server.seen:
            assert seen.origin == ELSEWHERE
            assert seen.api_token is None
            assert seen.session is None
            assert seen.execution is None
            assert seen.user_token is None

    def test_a_run_without_a_user_sends_no_credentials(self, server):
        results: List[Any] = []
        _register_agent(results)

        _run(_Ctx(grant=None))

        assert results == ["5"]
        for seen in server.seen:
            assert (seen.session, seen.execution, seen.user_token) == (
                None,
                None,
                None,
            )


class TestToolsAreListedPerRun:
    def test_each_run_lists_tools_under_its_own_session(self, server):
        _register_agent([])

        _run(_Ctx("run-a", grant="grant-a"))
        _run(_Ctx("run-b", grant="grant-b"))

        lists = [s.session for s in server.seen if s.rpc == "tools/list"]
        assert lists == ["grant-a", "grant-a", "grant-b", "grant-b"]


class TestLongToolNames:
    def test_long_name_is_capped_and_still_calls_the_server_tool(self, server):
        server.tool_name = LONG_TOOL_NAME
        names: List[str] = []
        results: List[Any] = []
        connection = sidecar_connection(SIDECAR + MCP_PATH)

        async def agent(state: Dict[str, Any]) -> Dict[str, Any]:
            [tool] = await load_run_tools(connection)
            names.append(tool.name)
            blocks = await tool.ainvoke({"a": 2, "b": 3})
            results.append("".join(block["text"] for block in blocks))
            return {"q": "done"}

        register_node("agent", agent)

        assert ExecuteNodeOutput.from_dict(_run(_Ctx())).error is None
        assert names == [sanitize_tool_name(LONG_TOOL_NAME)]
        assert len(names[0]) <= MAX_TOOL_NAME_LENGTH
        assert results == ["5"]
        calls = [s.tool for s in server.seen if s.rpc == "tools/call"]
        assert calls == [LONG_TOOL_NAME]

    @pytest.mark.parametrize("name", ["add", "files.read", "my__tool", "_helper"])
    def test_name_within_the_limit_keeps_the_same_tool(self, name):
        tool = _named_tool(name)
        assert lg_mcp._with_model_names([tool])[0] is tool

    def test_names_that_collide_are_refused(self):
        capped = sanitize_tool_name(LONG_TOOL_NAME)
        tools = [_named_tool(LONG_TOOL_NAME), _named_tool(capped)]
        with pytest.raises(ValueError, match=capped):
            lg_mcp._with_model_names(tools)


def _named_tool(name: str) -> StructuredTool:
    return StructuredTool.from_function(func=lambda: "", name=name, description="d")


class TestRefusedSession:
    @pytest.mark.parametrize("rpc", ["tools/list", "tools/call"])
    @pytest.mark.parametrize(
        ("response", "error"),
        [
            (lambda: httpx2.Response(401), SessionExpiredError),
            (
                lambda: httpx2.Response(403, json={"error": "workflow.no_session"}),
                SessionInvalidError,
            ),
        ],
    )
    def test_refusal_fails_the_node_without_retry(self, server, response, error, rpc):
        server.refuse_with = response
        server.refuse_on = rpc
        _register_agent([])

        with pytest.raises(task.NonRetryableError) as caught:
            _run(_Ctx())

        assert str(caught.value) == map_session_error(error()).tool_error
        assert GRANT not in str(caught.value)
        assert [s.rpc for s in server.seen].count(rpc) == 1


class TestIdentityClientFactory:
    def test_builds_an_identity_client_with_the_adapters_settings(self):
        timeout = httpx.Timeout(30, read=300)
        client = IdentityClientFactory()(headers={"x-extra": "1"}, timeout=timeout)

        assert type(client) is httpx2.AsyncClient
        assert client.headers["x-extra"] == "1"
        assert client.timeout.connect == 30
        assert client.timeout.read == 300
        assert client.follow_redirects is True

    def test_refuses_an_auth(self):
        with pytest.raises(TypeError, match="no auth"):
            IdentityClientFactory()(auth=httpx.BasicAuth("u", "p"))

    def test_connection_holds_no_credential(self):
        connection = sidecar_connection(
            SIDECAR + MCP_PATH, headers={"dapr-api-token": "t"}
        )

        assert connection["transport"] == "streamable_http"
        assert connection["headers"] == {"dapr-api-token": "t"}
        assert isinstance(connection["httpx_client_factory"], IdentityClientFactory)
        assert "auth" not in connection


@pytest.mark.parametrize("missing", ["langchain_mcp_adapters", "httpx2"])
def test_import_without_the_dependency_gives_an_install_hint(monkeypatch, missing):
    monkeypatch.delitem(sys.modules, "diagrid.agent.langgraph.mcp")
    for name in [m for m in sys.modules if m.startswith(f"{missing}.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, missing, None)

    with pytest.raises(ImportError, match=r'pip install "diagrid\[langgraph'):
        importlib.import_module("diagrid.agent.langgraph.mcp")
