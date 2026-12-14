# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""MCP servers registered with Diagrid, each reached through the sidecar."""

import asyncio
import contextlib
import socket
import threading
import time
from typing import Any, Iterator
from unittest.mock import patch

import pytest

pytest.importorskip("strands")
pytest.importorskip("httpx2")
uvicorn = pytest.importorskip("uvicorn")

from mcp.client.streamable_http import streamable_http_client  # noqa: E402
from mcp.server.fastmcp import Context, FastMCP  # noqa: E402
from strands.tools.mcp import MCPClient  # noqa: E402

from diagrid.agent.strands import mcp_client  # noqa: E402
from diagrid.agent.strands.activities import create_tool_activity  # noqa: E402
from diagrid.agent.strands.mcp import SidecarMCPClient  # noqa: E402
from diagrid.identity.http import AsyncClient  # noqa: E402
from diagrid.identity.outbound import (  # noqa: E402
    reset_current_token,
    set_current_token,
)

from ._session_helpers import ActivityCtx  # noqa: E402

SESSION_HEADER = "x-diagrid-workflow-session"
EXECUTION_HEADER = "x-diagrid-workflow-execution"
USER_TOKEN_HEADER = "x-diagrid-user-token"
API_TOKEN_HEADER = "dapr-api-token"
SERVER_HEADER = "x-test-server"
MCP_ROUTE = "/v1.0/diagrid/mcp/"
DIRECT = "direct"  # a server the app reaches without the sidecar's MCP route
MOVED = "moved"  # a server whose route answers with a redirect off it
USER_TOKEN = "user-token-must-not-leave"
STARTUP_SECONDS = 10


@pytest.fixture(scope="module")
def sidecar() -> Iterator[dict[str, Any]]:
    """One MCP server answering for every name under the sidecar's MCP route.

    ``whoami`` answers with the server name the request was routed to and the
    session it carried.  Every request is recorded as ``(server, path,
    session, execution, user token, api token)``.
    """
    state: dict[str, Any] = {"seen": []}
    server = FastMCP("fake", stateless_http=True, json_response=True)

    @server.tool()
    def whoami(ctx: Context) -> str:
        request: Any = ctx.request_context.request
        name = request.headers.get(SERVER_HEADER)
        return f"{name}:{request.headers.get(SESSION_HEADER, 'nobody')}"

    inner = server.streamable_http_app()

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            path = scope["path"]
            name = DIRECT
            if path.startswith(MCP_ROUTE):
                # Any path on a named server reaches the one MCP endpoint.
                name = path[len(MCP_ROUTE) :].partition("/")[0]
                scope = {**scope, "path": "/mcp", "raw_path": b"/mcp"}
            headers = {k.decode(): v.decode() for k, v in scope["headers"]}
            state["seen"].append(
                (
                    name,
                    path,
                    headers.get(SESSION_HEADER),
                    headers.get(EXECUTION_HEADER),
                    headers.get(USER_TOKEN_HEADER),
                    headers.get(API_TOKEN_HEADER),
                )
            )
            if name == MOVED:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 307,
                        "headers": [(b"location", b"/elsewhere")],
                    }
                )
                await send({"type": "http.response.body", "body": b""})
                return
            extra = (SERVER_HEADER.encode(), name.encode())
            scope = {**scope, "headers": [*scope["headers"], extra]}
        await inner(scope, receive, send)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + STARTUP_SECONDS
    while not srv.started:
        assert time.monotonic() < deadline, "fake sidecar did not start"
        time.sleep(0.01)
    state["url"] = f"http://127.0.0.1:{port}"
    yield state
    srv.should_exit = True
    thread.join(STARTUP_SECONDS)


@pytest.fixture
def seen(sidecar, monkeypatch) -> list[tuple]:
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar["url"])
    monkeypatch.delenv("DAPR_API_TOKEN", raising=False)
    sidecar["seen"].clear()
    return sidecar["seen"]


def _listed(client: MCPClient) -> Any:
    with client:
        (tool,) = client.list_tools_sync()
    return tool


def _call(activity: Any, grant: Any, run: str = "run-1") -> dict:
    tool_use = {"toolUseId": run, "name": "whoami", "input": {}}
    # The activity's thread holds a user token, as one serving a request would.
    token = set_current_token(USER_TOKEN)
    try:
        return asyncio.run(
            activity.execute(ActivityCtx(grant, run), {"tool_use": tool_use})
        )
    finally:
        reset_current_token(token)


def _calls(seen: list[tuple]) -> set[tuple]:
    """What every request carried, without its path."""
    return {(name, *rest) for name, _, *rest in seen}


def test_each_tool_calls_its_own_server_as_the_run_user_without_a_factory(seen):
    github = _listed(mcp_client("github"))
    jira = _listed(mcp_client("jira", path="/v2/mcp"))
    seen.clear()

    results = {
        name: _call(create_tool_activity(tool), "grant-a")
        for name, tool in (("github", github), ("jira", jira))
    }

    assert "github:grant-a" in str(results["github"])
    assert "jira:grant-a" in str(results["jira"])
    assert _calls(seen) == {
        ("github", "grant-a", "exec-run-1", None, None),
        ("jira", "grant-a", "exec-run-1", None, None),
    }
    assert {path for _, path, *_ in seen} == {
        f"{MCP_ROUTE}github/mcp",
        f"{MCP_ROUTE}jira/v2/mcp",
    }


def test_a_run_without_a_user_sends_no_credential(seen):
    tool = _listed(mcp_client("github"))
    seen.clear()

    result = _call(create_tool_activity(tool), None)

    assert "github:nobody" in str(result)
    assert _calls(seen) == {("github", None, None, None, None)}


def test_outside_a_session_a_helper_client_is_a_plain_client_with_no_user(seen):
    with mcp_client("github") as client:
        (tool,) = client.list_tools_sync()
        result = client.call_tool_sync("t1", tool.tool_name, {})

    assert "github:nobody" in str(result)
    assert _calls(seen) == {("github", None, None, None, None)}


def test_helper_tools_use_their_server_and_others_the_factory(sidecar, seen):
    built: list[MCPClient] = []

    def factory(auth: Any) -> MCPClient:
        @contextlib.asynccontextmanager
        async def transport() -> Any:
            async with AsyncClient(auth=auth, trust_env=False) as http:
                url = sidecar["url"] + "/mcp"
                async with streamable_http_client(url, http_client=http) as streams:
                    yield streams

        built.append(MCPClient(transport, startup_timeout=STARTUP_SECONDS))
        return built[-1]

    helper = _listed(mcp_client("github"))
    plain = _listed(factory(None))
    built.clear()
    seen.clear()

    by_helper = _call(create_tool_activity(helper, mcp_client_factory=factory), "g")
    assert built == [] and "github:g" in str(by_helper)
    by_factory = _call(create_tool_activity(plain, mcp_client_factory=factory), "g")
    assert len(built) == 1 and f"{DIRECT}:g" in str(by_factory)

    assert _calls(seen) == {
        ("github", "g", "exec-run-1", None, None),
        (DIRECT, "g", "exec-run-1", None, None),
    }


def test_the_session_client_keeps_the_helper_settings(seen, monkeypatch):
    monkeypatch.setenv("DAPR_API_TOKEN", "api-token")
    tool = _listed(mcp_client("github", startup_timeout=STARTUP_SECONDS))
    seen.clear()

    _call(create_tool_activity(tool), "grant-a")

    assert _calls(seen) == {("github", "grant-a", "exec-run-1", None, "api-token")}
    session_client = tool.mcp_client.for_session(None)
    assert type(session_client) is MCPClient
    assert session_client._startup_timeout == STARTUP_SECONDS


@pytest.mark.parametrize(
    ("endpoint", "kwargs", "url"),
    [
        ("http://sidecar:3500/", {}, "http://sidecar:3500/v1.0/diagrid/mcp/gh/mcp"),
        (
            "http://sidecar:3500",
            {"path": "sse"},
            "http://sidecar:3500/v1.0/diagrid/mcp/gh/sse",
        ),
        (
            "http://sidecar:3500",
            {"path": "/mcp/"},
            "http://sidecar:3500/v1.0/diagrid/mcp/gh/mcp/",
        ),
        (
            "http://ignored:1",
            {"sidecar_url": "https://other:443"},
            "https://other:443/v1.0/diagrid/mcp/gh/mcp",
        ),
    ],
)
def test_the_url_is_the_sidecar_mcp_route(monkeypatch, endpoint, kwargs, url):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", endpoint)
    client = mcp_client("gh", **kwargs)
    assert isinstance(client, SidecarMCPClient)
    assert client.server == "gh" and client.url == url


@pytest.mark.parametrize(
    "name", ["", "a/b", ".", "..", "a?x", "a#b", "%2e%2e", "a\\b", "a b"]
)
def test_a_server_name_must_be_one_path_segment(name):
    with pytest.raises(ValueError, match="server name"):
        mcp_client(name)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/",
        "//",
        "/../../v1.0/state/s/k",
        "/mcp/..",
        "/mcp/../",
        "/./mcp",
        "/mcp?x=1",
        "/a//b",
    ],
)
def test_a_path_cannot_leave_the_server_route(path):
    with pytest.raises(ValueError, match="MCP path"):
        mcp_client("gh", path=path)


def test_a_redirect_is_not_followed(seen, monkeypatch):
    monkeypatch.setenv("DAPR_API_TOKEN", "api-token")

    with pytest.raises(Exception):
        _listed(mcp_client(MOVED, startup_timeout=STARTUP_SECONDS))

    assert seen and all(name == MOVED for name, *_ in seen)


def test_the_helper_needs_the_identity_extra():
    with patch("importlib.util.find_spec", return_value=None):
        with pytest.raises(ImportError, match="identity"):
            mcp_client("github")
