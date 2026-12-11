# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tool activities against a fake sidecar serving a real MCP server."""

import asyncio
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterator

import pytest

pytest.importorskip("strands")
pytest.importorskip("httpx2")
uvicorn = pytest.importorskip("uvicorn")

from mcp.client.streamable_http import streamable_http_client  # noqa: E402
from mcp.server.fastmcp import Context, FastMCP  # noqa: E402
from strands.tools.mcp import MCPClient  # noqa: E402

from diagrid.agent.strands.activities import create_tool_activity  # noqa: E402
from diagrid.agent.strands.session import NonRetryableError  # noqa: E402
from diagrid.identity.http import AsyncClient  # noqa: E402

from ._session_helpers import ActivityCtx  # noqa: E402

HEADERS = ("x-diagrid-workflow-session", "x-diagrid-workflow-execution")
HEADERS += ("x-diagrid-user-token",)


@pytest.fixture(scope="module")
def sidecar() -> Iterator[dict[str, Any]]:
    """An MCP server that refuses a grant starting ``refused`` with 403."""
    state: dict[str, Any] = {"seen": []}
    server = FastMCP("fake", stateless_http=True, json_response=True)

    @server.tool()
    def whoami(ctx: Context) -> str:
        request: Any = ctx.request_context.request
        return request.headers.get(HEADERS[0], "nobody")

    inner = server.streamable_http_app()

    async def app(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = {k.decode(): v.decode() for k, v in scope["headers"]}
            state["seen"].append(tuple(headers.get(h) for h in HEADERS))
            if headers.get(HEADERS[0], "").startswith("refused"):
                await send({"type": "http.response.start", "status": 403})
                await send({"type": "http.response.body", "body": b""})
                return
        await inner(scope, receive, send)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.01)
    state["url"] = f"http://127.0.0.1:{port}"
    yield state
    srv.should_exit = True
    thread.join(5)


@pytest.fixture
def setup(sidecar, monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar["url"])
    sidecar["seen"].clear()
    clients: list[MCPClient] = []

    def factory(auth: Any) -> MCPClient:
        def transport() -> Any:
            http = AsyncClient(auth=auth, trust_env=False)
            return streamable_http_client(sidecar["url"] + "/mcp", http_client=http)

        client = MCPClient(transport, startup_timeout=10)
        clients.append(client)
        return client

    with factory(None) as shared:
        (tool,) = shared.list_tools_sync()
    sidecar["seen"].clear(), clients.clear()
    activity = create_tool_activity(tool, mcp_client_factory=factory)
    return activity, clients, sidecar["seen"]


def _call(activity: Any, grant: Any, run: str = "run-1") -> dict:
    tool_use = {"toolUseId": run, "name": "whoami", "input": {}}
    return asyncio.run(
        activity.execute(ActivityCtx(grant, run), {"tool_use": tool_use})
    )


@pytest.mark.parametrize(
    ("grant", "sent"),
    [("grant-a", ("grant-a", "exec-run-1", None)), (None, (None, None, None))],
)
def test_only_a_run_with_a_user_sends_its_session_and_never_a_token(setup, grant, sent):
    activity, clients, seen = setup
    result = _call(activity, grant)
    assert result["status"] == "success" and (grant or "nobody") in str(result)
    assert seen and set(seen) == {sent}
    assert len(clients) == 1


def test_two_concurrent_runs_never_share_a_client(setup):
    activity, clients, seen = setup
    runs = [("grant-a", "a"), ("grant-b", "b")] * 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda r: _call(activity, *r), runs))
    for (grant, _), result in zip(runs, results):
        assert grant in str(result)
    assert len({id(c) for c in clients}) == len(runs) == len(clients)
    assert set(seen) == {("grant-a", "exec-a", None), ("grant-b", "exec-b", None)}


def test_a_refused_session_fails_the_activity_as_non_retryable(setup):
    activity, _, _ = setup
    with pytest.raises(NonRetryableError, match=r"HTTP 403") as raised:
        _call(activity, "refused-secret")
    assert "refused-secret" not in str(raised.value)
