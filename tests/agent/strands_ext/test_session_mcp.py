# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tool activities against a fake sidecar serving a real MCP server."""

import asyncio
import contextlib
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
from strands.types.exceptions import MCPClientInitializationError  # noqa: E402

from diagrid.agent.strands.activities import create_tool_activity  # noqa: E402
from diagrid.agent.strands.session import NonRetryableError  # noqa: E402
from diagrid.identity.http import AsyncClient  # noqa: E402
from diagrid.identity.outbound import (  # noqa: E402
    reset_current_token,
    set_current_token,
)

from ._session_helpers import ActivityCtx  # noqa: E402

HEADERS = (
    "x-diagrid-workflow-session",
    "x-diagrid-workflow-execution",
    "x-diagrid-user-token",
)
USER_TOKEN = "user-token-must-not-leave"
REFUSED_PREFIX = "refused"  # the sidecar refuses the session on every request
CALL_REFUSED_PREFIX = "callrefused"  # ...only on the tool call
FORBIDDEN_PREFIX = "forbidden"  # the server refuses with a plain 403
NO_SESSION = (b"application/json", b'{"error": "workflow.no_session"}')
PLAIN = (b"text/plain", b"")
STARTUP_SECONDS = 10


async def _read_body(receive: Any) -> tuple[bytes, Any]:
    """The request body, and a ``receive`` that replays it."""
    messages = [await receive()]
    while messages[-1].get("more_body"):
        messages.append(await receive())
    replay = iter(messages)

    async def replayed() -> Any:
        return next(replay, None) or await receive()

    return b"".join(m.get("body", b"") for m in messages), replayed


async def _refuse(send: Any, answer: tuple[bytes, bytes]) -> None:
    content_type, body = answer
    headers = [(b"content-type", content_type)]
    await send({"type": "http.response.start", "status": 403, "headers": headers})
    await send({"type": "http.response.body", "body": body})


@pytest.fixture(scope="module")
def sidecar() -> Iterator[dict[str, Any]]:
    """An MCP server behind a fake sidecar that refuses grants by their prefix."""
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
            grant = headers.get(HEADERS[0], "")
            if grant.startswith(CALL_REFUSED_PREFIX):
                body, receive = await _read_body(receive)
                if b"tools/call" in body:
                    return await _refuse(send, NO_SESSION)
            elif grant.startswith(REFUSED_PREFIX):
                return await _refuse(send, NO_SESSION)
            elif grant.startswith(FORBIDDEN_PREFIX):
                return await _refuse(send, PLAIN)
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
def setup(sidecar, monkeypatch):
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar["url"])
    sidecar["seen"].clear()
    clients: list[MCPClient] = []

    def factory(auth: Any) -> MCPClient:
        @contextlib.asynccontextmanager
        async def transport() -> Any:
            async with AsyncClient(auth=auth, trust_env=False) as http:
                url = sidecar["url"] + "/mcp"
                async with streamable_http_client(url, http_client=http) as streams:
                    yield streams

        client = MCPClient(transport, startup_timeout=STARTUP_SECONDS)
        clients.append(client)
        return client

    with factory(None) as shared:
        (tool,) = shared.list_tools_sync()
    sidecar["seen"].clear()
    clients.clear()
    activity = create_tool_activity(tool, mcp_client_factory=factory)
    return activity, clients, sidecar["seen"]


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


@pytest.mark.parametrize("prefix", [REFUSED_PREFIX, CALL_REFUSED_PREFIX])
def test_a_refused_session_fails_the_activity_as_non_retryable(setup, prefix):
    activity, clients, _ = setup
    grant = f"{prefix}-secret"
    with pytest.raises(NonRetryableError, match=r"workflow\.no_session") as raised:
        _call(activity, grant)
    assert grant not in str(raised.value)
    assert len(clients) == 1


def test_a_plain_403_is_not_a_refused_session(setup):
    """A 403 without a ``workflow.*`` code stays an ordinary, retryable failure."""
    activity, _, _ = setup
    with pytest.raises(MCPClientInitializationError) as raised:
        _call(activity, f"{FORBIDDEN_PREFIX}-secret")
    assert not isinstance(raised.value, NonRetryableError)


def test_the_fake_sidecar_would_see_a_token_sent_outside_a_session(setup):
    """Control: the token the activity tests hold does reach the wire unscrubbed."""
    activity, _, seen = setup
    token = set_current_token(USER_TOKEN)
    try:
        with activity.mcp_client_factory(None) as client:
            client.list_tools_sync()
    finally:
        reset_current_token(token)
    assert (None, None, f"Bearer {USER_TOKEN}") in seen
