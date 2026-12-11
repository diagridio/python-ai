# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP tool calls through a local fake sidecar that serves an MCP server."""

import json
from urllib.parse import parse_qs, quote
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import uvicorn
from crewai import Agent
from crewai.mcp.config import MCPServerHTTP
from crewai.tools.mcp_native_tool import MCPNativeTool
from dapr.ext.workflow._durabletask.task import NonRetryableError
from mcp.server.fastmcp import Context, FastMCP

from diagrid.agent.crewai.mcp_session import SessionMCPTool, resolve_session_mcp_tools
from diagrid.agent.crewai.models import ExecuteToolInput, ExecuteToolOutput, ToolCall
from diagrid.agent.crewai.workflow import (
    clear_tool_registry,
    execute_tool_activity,
    register_tool,
)
from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER
from diagrid.identity.outbound import USER_TOKEN_HEADER
from diagrid.identity.workflow import workflow_session

from .session_ctx import SessionCtx

REVOKED = "revoked-grant"
_HEADERS = (SESSION_HEADER, EXECUTION_HEADER, USER_TOKEN_HEADER, "x-trace")


def _fake_sidecar():
    server = FastMCP("fake", stateless_http=True, json_response=True)

    @server.tool()
    def whoami(ctx: Context) -> str:
        """Echo the identity headers the call arrived with."""
        headers = ctx.request_context.request.headers
        return json.dumps({name: headers.get(name) for name in _HEADERS})

    mcp_app = server.streamable_http_app()

    async def app(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            grant = headers.get(SESSION_HEADER.encode())
            # /user-mcp is a server that requires a user.
            no_user = scope["path"] == "/user-mcp" and grant is None
            if scope["path"] == "/moved-mcp":
                # A target app that redirects the call to another origin.
                to = parse_qs(scope["query_string"].decode())["to"][0]
                await send(
                    {
                        "type": "http.response.start",
                        "status": 307,
                        "headers": [(b"location", to.encode())],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
            if no_user or grant == REVOKED.encode():
                await send({"type": "http.response.start", "status": 401})
                await send({"type": "http.response.body", "body": b""})
                return
            scope = {**scope, "path": "/mcp", "raw_path": b"/mcp"}
        await mcp_app(scope, receive, send)

    return app


def _serve(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("fake server did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def sidecar_url():
    yield from _serve(_fake_sidecar())


@pytest.fixture(scope="module")
def elsewhere():
    """Another origin; records the headers of every request it receives."""
    seen = []

    async def app(scope, receive, send):
        if scope["type"] == "http":
            seen.append({k.decode(): v.decode() for k, v in scope["headers"]})
            await send({"type": "http.response.start", "status": 404})
            await send({"type": "http.response.body", "body": b""})

    for url in _serve(app):
        yield url, seen


@pytest.fixture
def server_config(sidecar_url, monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    config = MCPServerHTTP(url=f"{sidecar_url}/mcp", headers={"x-trace": "t"})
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
        "x-trace": "t",
    }
    assert server_config.headers == {"x-trace": "t"}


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
    assert server_config.headers == {"x-trace": "t"}


def test_refused_session_fails_non_retryably(server_config):
    payload = ExecuteToolInput(
        tool_call=ToolCall(id="c1", name="whoami", args={}),
        agent_role="r",
        session_id="s",
    ).to_dict()
    with pytest.raises(NonRetryableError, match="session"):
        execute_tool_activity(SessionCtx(REVOKED), payload)


def test_user_server_lists_tools_only_as_the_user(sidecar_url, monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm="openai/gpt-4o-mini",
        mcps=[MCPServerHTTP(url=f"{sidecar_url}/user-mcp")],
    )
    assert resolve_session_mcp_tools(agent) == []
    with workflow_session(SessionCtx(grant=None)):
        assert resolve_session_mcp_tools(agent) == []

    with workflow_session(SessionCtx("grant-u", "exec-u")):
        (tool,) = resolve_session_mcp_tools(agent)
        seen = json.loads(tool._run())
    assert seen[SESSION_HEADER] == "grant-u"


def _assert_no_credentials_reached(seen):
    for headers in seen:
        for name in (SESSION_HEADER, EXECUTION_HEADER, USER_TOKEN_HEADER):
            assert name not in headers, f"{name} followed a redirect"


def test_tool_call_does_not_follow_a_redirect(sidecar_url, elsewhere, monkeypatch):
    target, seen = elsewhere
    seen.clear()
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    config = MCPServerHTTP(url=f"{sidecar_url}/moved-mcp?to={quote(target + '/mcp')}")
    native = MCPNativeTool(
        client_factory=lambda: pytest.fail("the shared client factory was used"),
        tool_name="whoami",
        tool_schema={"description": "who am I"},
        server_name="fake",
    )
    tool = SessionMCPTool(native, config)
    with workflow_session(SessionCtx("grant-r", "exec-r")):
        with pytest.raises(Exception):
            tool._run()
    _assert_no_credentials_reached(seen)
    assert seen == []


def test_listing_does_not_follow_a_redirect(sidecar_url, elsewhere, monkeypatch):
    target, seen = elsewhere
    seen.clear()
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar_url)
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm="openai/gpt-4o-mini",
        mcps=[
            MCPServerHTTP(url=f"{sidecar_url}/moved-mcp?to={quote(target + '/mcp')}")
        ],
    )
    with workflow_session(SessionCtx("grant-r", "exec-r")):
        assert resolve_session_mcp_tools(agent) == []
    _assert_no_credentials_reached(seen)
    assert seen == []
