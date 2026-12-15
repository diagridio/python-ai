# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP tool calls through a local fake sidecar that serves an MCP server."""

import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import uvicorn
from crewai import Agent
from crewai.mcp.config import MCPServerHTTP, MCPServerSSE
from crewai.tools.mcp_native_tool import MCPNativeTool
from dapr.ext.workflow._durabletask.task import NonRetryableError
from mcp.server.fastmcp import Context, FastMCP

from diagrid.agent.crewai.mcp_session import SessionMCPTool, resolve_session_mcp_tools
from diagrid.agent.crewai.models import ExecuteToolInput, ExecuteToolOutput, ToolCall
from diagrid.agent.crewai.workflow import (
    clear_tool_registry,
    execute_tool_activity,
    get_registered_tool,
    register_tool,
)
from diagrid.identity.auth import API_TOKEN_HEADER, EXECUTION_HEADER, SESSION_HEADER
from diagrid.identity.outbound import USER_TOKEN_HEADER
from diagrid.identity.workflow import workflow_session

from .session_ctx import SessionCtx

REVOKED = "revoked-grant"
FORBIDDEN = "forbidden-grant"  # the server refuses with a plain 403
_HEADERS = (
    SESSION_HEADER,
    EXECUTION_HEADER,
    USER_TOKEN_HEADER,
    API_TOKEN_HEADER,
    "x-trace",
)
NO_SESSION = b'{"error": "workflow.no_session"}'
# The same server under another origin: a redirect there leaves the sidecar.
OTHER_HOST = "localhost"
# FastMCP's SSE routes: the event stream, and where the client posts messages.
SSE_PATH = "/sse"
SSE_MESSAGES_PREFIX = "/messages/"
# Servers that refuse a caller with no user.
USER_PATHS = ("/user-mcp", "/user-sse")
REDIRECT_PREFIX = "/redirect"
# The sidecar's routes to another app: service invocation hands the app the
# path after the route, and the MCP route joins it onto the server's own URL.
INVOKE_ROUTE = "/v1.0/invoke/mcp/method"
MCP_ROUTE = "/v1.0/diagrid/mcp/sse-server"
# An app served with its root_path set to the route names its endpoint under it.
ROOTED_INVOKE_ROUTE = "/v1.0/invoke/rooted/method"
# Well under CrewAI's 30-second MCP timeout.
FAIL_FAST_SECONDS = 10


def _whoami(ctx: Context) -> str:
    """Echo the identity headers the call arrived with."""
    headers = ctx.request_context.request.headers
    return json.dumps({name: headers.get(name) for name in _HEADERS})


def _is_sse(path):
    return path in (SSE_PATH, "/user-sse") or path.startswith(SSE_MESSAGES_PREFIX)


def _fake_sidecar(off_origin_hits):
    server = FastMCP("fake", stateless_http=True, json_response=True)
    server.tool(name="whoami")(_whoami)
    mcp_app = server.streamable_http_app()
    sse_server = FastMCP("fake-sse")
    sse_server.tool(name="whoami")(_whoami)
    sse_app = sse_server.sse_app()
    # Each route reaches its own server, so a message posted to the sidecar's
    # root names a session that server never opened.
    routed_sse_apps = {}
    for route in (INVOKE_ROUTE, ROOTED_INVOKE_ROUTE, MCP_ROUTE):
        routed = FastMCP(f"fake-sse{route}")
        routed.tool(name="whoami")(_whoami)
        routed_sse_apps[route] = routed.sse_app()

    async def app(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            grant = headers.get(SESSION_HEADER.encode())
            if headers.get(b"host", b"").startswith(OTHER_HOST.encode()):
                off_origin_hits.append(
                    {k.decode(): v.decode() for k, v in headers.items()}
                )
            elif scope["path"].startswith(REDIRECT_PREFIX):
                # Sends the client off the sidecar, to the same server.
                port = scope["server"][1]
                target = scope["path"].removeprefix(REDIRECT_PREFIX + "-")
                location = f"http://{OTHER_HOST}:{port}/{target}".encode()
                await send(
                    {
                        "type": "http.response.start",
                        "status": 307,
                        "headers": [(b"location", location)],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
            if scope["path"] in USER_PATHS and grant is None:
                await send({"type": "http.response.start", "status": 401})
                await send({"type": "http.response.body", "body": b""})
                return
            if grant == FORBIDDEN.encode():
                await send({"type": "http.response.start", "status": 403})
                await send({"type": "http.response.body", "body": b""})
                return
            if grant == REVOKED.encode():
                json_type = [(b"content-type", b"application/json")]
                await send(
                    {"type": "http.response.start", "status": 403, "headers": json_type}
                )
                await send({"type": "http.response.body", "body": NO_SESSION})
                return
            for route, root in (
                (INVOKE_ROUTE, ""),
                (ROOTED_INVOKE_ROUTE, ROOTED_INVOKE_ROUTE),
            ):
                if scope["path"].startswith(route + "/"):
                    path = scope["path"].removeprefix(route)
                    routed_scope = {
                        **scope,
                        "path": path,
                        "raw_path": path.encode(),
                        "root_path": root,
                    }
                    await routed_sse_apps[route](routed_scope, receive, send)
                    return
            if scope["path"].startswith(MCP_ROUTE):
                path = SSE_PATH + scope["path"].removeprefix(MCP_ROUTE)
                routed_scope = {**scope, "path": path, "raw_path": path.encode()}
                await routed_sse_apps[MCP_ROUTE](routed_scope, receive, send)
                return
            if _is_sse(scope["path"]):
                if not scope["path"].startswith(SSE_MESSAGES_PREFIX):
                    scope = {**scope, "path": SSE_PATH, "raw_path": SSE_PATH.encode()}
                await sse_app(scope, receive, send)
                return
            scope = {**scope, "path": "/mcp", "raw_path": b"/mcp"}
        await mcp_app(scope, receive, send)

    return app


@pytest.fixture(scope="module")
def off_origin_hits():
    return []


@pytest.fixture(scope="module")
def sidecar_url(off_origin_hits):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(
        _fake_sidecar(off_origin_hits), host="127.0.0.1", port=port, log_level="error"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("fake sidecar did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(params=[MCPServerHTTP, MCPServerSSE], ids=["http", "sse"])
def server_type(request):
    return request.param


def _path(server_type, name):
    """*name*'s path on the fake sidecar for *server_type*: ``mcp`` or ``sse``."""
    return f"{name}-sse" if server_type is MCPServerSSE else f"{name}-mcp"


@pytest.fixture
def server_config(sidecar_url, monkeypatch, server_type):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    # A credential set on the config is dropped: the call sends the run's own.
    path = SSE_PATH if server_type is MCPServerSSE else "/mcp"
    config = server_type(
        url=f"{sidecar_url}{path}",
        headers={"x-trace": "t", USER_TOKEN_HEADER: "static-token"},
    )
    native = MCPNativeTool(
        client_factory=lambda: pytest.fail("the shared client factory was used"),
        tool_name="whoami",
        tool_schema={"description": "who am I"},
        server_name="fake",
    )
    clear_tool_registry()
    register_tool("whoami", SessionMCPTool(native, config))
    yield config
    clear_tool_registry()


def _call(ctx):
    payload = ExecuteToolInput(
        tool_call=ToolCall(id="c1", name="whoami", args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()
    result = ExecuteToolOutput.from_dict(execute_tool_activity(ctx, payload))
    assert result.tool_result.error is None, result.tool_result.error
    return json.loads(result.tool_result.result)


def test_session_headers_reach_the_server(server_config):
    seen = _call(SessionCtx("grant-a", "exec-a"))
    assert seen == {
        SESSION_HEADER: "grant-a",
        EXECUTION_HEADER: "exec-a",
        USER_TOKEN_HEADER: None,
        API_TOKEN_HEADER: None,
        "x-trace": "t",
    }
    assert server_config.headers == {"x-trace": "t", USER_TOKEN_HEADER: "static-token"}


def test_run_without_a_user_sends_neither_header(server_config):
    seen = _call(SessionCtx(grant=None))
    assert seen[SESSION_HEADER] is None
    assert seen[EXECUTION_HEADER] is None
    assert seen[USER_TOKEN_HEADER] is None


def test_concurrent_runs_are_isolated(server_config):
    runs = [(f"grant-{i}", f"exec-{i}") for i in range(6)]
    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        seen = list(pool.map(lambda run: _call(SessionCtx(*run)), runs))
    assert [(s[SESSION_HEADER], s[EXECUTION_HEADER]) for s in seen] == runs


def test_refused_session_fails_non_retryably(server_config):
    payload = ExecuteToolInput(
        tool_call=ToolCall(id="c1", name="whoami", args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()
    with pytest.raises(NonRetryableError, match=r"workflow\.no_session") as raised:
        execute_tool_activity(SessionCtx(REVOKED), payload)
    assert REVOKED not in str(raised.value)


def test_a_plain_403_is_an_ordinary_tool_failure(server_config):
    """A 403 without a ``workflow.*`` code is not a refused session: no NonRetryable."""
    payload = ExecuteToolInput(
        tool_call=ToolCall(id="c1", name="whoami", args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()
    output = execute_tool_activity(SessionCtx(FORBIDDEN), payload)
    result = ExecuteToolOutput.from_dict(output)
    assert result.tool_result.error and result.tool_result.result is None
    assert FORBIDDEN not in result.tool_result.error


def test_a_redirect_off_the_sidecar_carries_no_session(
    sidecar_url, server_config, server_type, off_origin_hits
):
    register_tool(
        "whoami",
        SessionMCPTool(
            get_registered_tool("whoami")._tool,
            server_type(url=f"{sidecar_url}/{_path(server_type, 'redirect')}"),
        ),
    )
    off_origin_hits.clear()
    _call(SessionCtx("grant-a", "exec-a"))
    assert off_origin_hits, "the redirect was not followed"
    for headers in off_origin_hits:
        assert SESSION_HEADER not in headers and EXECUTION_HEADER not in headers


def _register_whoami(url, headers=None):
    register_tool(
        "whoami",
        SessionMCPTool(
            get_registered_tool("whoami")._tool,
            MCPServerHTTP(url=url, headers=headers),
        ),
    )


def test_the_api_token_reaches_the_sidecar(sidecar_url, server_config):
    _register_whoami(f"{sidecar_url}/mcp", {API_TOKEN_HEADER: "api-secret"})
    seen = _call(SessionCtx("grant-a", "exec-a"))
    assert seen[API_TOKEN_HEADER] == "api-secret"


def test_a_redirect_off_the_sidecar_carries_no_config_headers(
    sidecar_url, server_config, off_origin_hits
):
    _register_whoami(
        f"{sidecar_url}/redirect-mcp", {API_TOKEN_HEADER: "api-secret", "x-trace": "t"}
    )
    off_origin_hits.clear()
    _call(SessionCtx("grant-a", "exec-a"))
    assert off_origin_hits, "the redirect was not followed"
    for headers in off_origin_hits:
        assert API_TOKEN_HEADER not in headers
        assert "x-trace" not in headers


def test_a_listing_redirected_off_the_sidecar_carries_no_api_token(
    sidecar_url, monkeypatch, off_origin_hits
):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    server = MCPServerHTTP(
        url=f"{sidecar_url}/redirect-mcp", headers={API_TOKEN_HEADER: "api-secret"}
    )
    agent = Agent(
        role="r", goal="g", backstory="b", llm="openai/gpt-4o-mini", mcps=[server]
    )
    off_origin_hits.clear()
    with workflow_session(SessionCtx("grant-a", "exec-a")):
        assert [t.name for t in resolve_session_mcp_tools(agent)]
    assert off_origin_hits, "the redirect was not followed"
    for headers in off_origin_hits:
        assert API_TOKEN_HEADER not in headers


def test_a_server_off_the_sidecar_gets_its_headers_but_no_api_token(
    sidecar_url, server_config, monkeypatch, off_origin_hits
):
    """A server called directly keeps its own headers; the sidecar's token stays."""
    port = sidecar_url.rsplit(":", 1)[1]
    # Another port, so the fake server is no longer the sidecar.
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", "http://127.0.0.1:1")
    _register_whoami(
        f"http://{OTHER_HOST}:{port}/mcp",
        {API_TOKEN_HEADER: "api-secret", "x-trace": "t"},
    )
    off_origin_hits.clear()
    seen = _call(SessionCtx("grant-a", "exec-a"))
    assert seen[API_TOKEN_HEADER] is None
    assert seen["x-trace"] == "t"
    assert off_origin_hits
    for headers in off_origin_hits:
        assert API_TOKEN_HEADER not in headers


def test_a_listing_redirected_off_the_sidecar_carries_no_session(
    sidecar_url, monkeypatch, server_type, off_origin_hits
):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm="openai/gpt-4o-mini",
        mcps=[server_type(url=f"{sidecar_url}/{_path(server_type, 'redirect')}")],
    )
    off_origin_hits.clear()
    with workflow_session(SessionCtx("grant-a", "exec-a")):
        assert [t.name for t in resolve_session_mcp_tools(agent)]
    assert off_origin_hits, "the redirect was not followed"
    for headers in off_origin_hits:
        assert SESSION_HEADER not in headers and EXECUTION_HEADER not in headers


def test_user_server_lists_tools_only_as_the_user(
    sidecar_url, monkeypatch, server_type
):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm="openai/gpt-4o-mini",
        mcps=[server_type(url=f"{sidecar_url}/{_path(server_type, 'user')}")],
    )
    assert resolve_session_mcp_tools(agent) == []
    with workflow_session(SessionCtx(grant=None)):
        assert resolve_session_mcp_tools(agent) == []

    with workflow_session(SessionCtx("grant-u", "exec-u")):
        (tool,) = resolve_session_mcp_tools(agent)
        seen = json.loads(tool._run())
    assert seen[SESSION_HEADER] == "grant-u"


def _register_sse_whoami(url):
    native = MCPNativeTool(
        client_factory=lambda: pytest.fail("the shared client factory was used"),
        tool_name="whoami",
        tool_schema={"description": "who am I"},
        server_name="fake",
    )
    clear_tool_registry()
    register_tool("whoami", SessionMCPTool(native, MCPServerSSE(url=url)))


@pytest.fixture
def sse_routes(sidecar_url, monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    yield
    clear_tool_registry()


def test_sse_behind_service_invocation_posts_under_the_route(sidecar_url, sse_routes):
    _register_sse_whoami(f"{sidecar_url}{INVOKE_ROUTE}{SSE_PATH}")
    seen = _call(SessionCtx("grant-a", "exec-a"))
    assert (seen[SESSION_HEADER], seen[EXECUTION_HEADER]) == ("grant-a", "exec-a")


def test_sse_endpoint_already_under_the_route_is_kept(sidecar_url, sse_routes):
    _register_sse_whoami(f"{sidecar_url}{ROOTED_INVOKE_ROUTE}{SSE_PATH}")
    seen = _call(SessionCtx("grant-a", "exec-a"))
    assert seen[SESSION_HEADER] == "grant-a"


def test_sse_listing_behind_service_invocation(sidecar_url, sse_routes):
    url = f"{sidecar_url}{INVOKE_ROUTE}{SSE_PATH}"
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm="openai/gpt-4o-mini",
        mcps=[MCPServerSSE(url=url)],
    )
    with workflow_session(SessionCtx("grant-a", "exec-a")):
        (tool,) = resolve_session_mcp_tools(agent)
        seen = json.loads(tool._run())
    assert seen[SESSION_HEADER] == "grant-a"


def test_sse_behind_the_mcp_route_fails_fast_naming_the_endpoint(
    sidecar_url, sse_routes
):
    _register_sse_whoami(f"{sidecar_url}{MCP_ROUTE}")
    payload = ExecuteToolInput(
        tool_call=ToolCall(id="c1", name="whoami", args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()
    started = time.monotonic()
    output = execute_tool_activity(SessionCtx("grant-a", "exec-a"), payload)
    assert time.monotonic() - started < FAIL_FAST_SECONDS
    error = ExecuteToolOutput.from_dict(output).tool_result.error
    assert error and SSE_MESSAGES_PREFIX in error and "service invocation" in error
