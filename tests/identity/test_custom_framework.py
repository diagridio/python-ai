# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The custom-framework example, against a fake sidecar and a fake MCP server.

The workflow client talks to the fake task hub in ``fake_sidecar``; the tool
activities talk to a fake HTTP sidecar that forwards its MCP route to a real
MCP server and answers service invocation itself.
"""

from __future__ import annotations

import asyncio
import importlib.util
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest
from dapr.ext.workflow._durabletask.task import NonRetryableError

from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER
from diagrid.identity.auth import workflow_session_headers
from diagrid.identity.errors import SessionExpiredError
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    clear_current_token,
    set_current_token,
)
from diagrid.identity.start import REQUIRE_SESSION_METADATA, USER_TOKEN_METADATA
from diagrid.identity.workflow import SESSION_PROPAGATION, workflow_session
from tests.identity.fake_sidecar import START, FakeSidecar
from tests.identity.test_start import FRESH
from tests.identity.test_workflow import _Ctx, _started

# Neither is in the ``identity`` extra; skip rather than break collection of
# the rest of ``tests/identity`` when only that extra is installed.
uvicorn = pytest.importorskip("uvicorn", reason="uvicorn not installed")
FastMCP = pytest.importorskip("mcp.server.fastmcp", reason="mcp not installed").FastMCP

EXAMPLE = Path(__file__).parents[2] / "examples" / "identity" / "custom_framework.py"
MCP_SERVER = "identity-tools"
MCP_PREFIX = f"/v1.0/diagrid/mcp/{MCP_SERVER}"
INVOKE_PATH = "/v1.0/invoke/identity-downstream/method/whoami"
GRANT = "grant-secret-value"
EXECUTION = "exec-1"
INBOUND_USER_TOKEN = "inbound-user-token"
STARTUP_TIMEOUT_SECONDS = 10.0
SHUTDOWN_TIMEOUT_SECONDS = 2
CREDENTIALS = (SESSION_HEADER, EXECUTION_HEADER, USER_TOKEN_HEADER)
EXAMPLE_ENV = (
    "DAPR_API_TOKEN",
    "DAPR_HTTP_ENDPOINT",
    "DAPR_HTTP_PORT",
    "DAPR_RUNTIME_HOST",
    "DOWNSTREAM_APP_ID",
    "MCP_PATH",
    "MCP_SERVER",
    "MCP_TOOL",
)


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("custom_framework", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


example = _load_example()


@dataclass
class FakeHttpSidecar:
    """Records the credential headers of every call and can refuse sessions."""

    url: str = ""
    seen: List[Tuple[str, Dict[str, Optional[str]]]] = field(default_factory=list)
    refuse_sessions: bool = False

    def credentials(self) -> List[Dict[str, Optional[str]]]:
        return [headers for _, headers in self.seen]

    def paths(self) -> List[str]:
        return [path for path, _ in self.seen]


def _fake_mcp_app() -> Any:
    server = FastMCP(
        "identity-tools",
        stateless_http=True,
        json_response=True,
        streamable_http_path="/mcp",
        log_level="WARNING",
    )

    @server.tool()
    def whoami() -> str:
        return "mcp-whoami"

    return server.streamable_http_app()


def _sidecar_app(sidecar: FakeHttpSidecar) -> Callable[..., Any]:
    mcp_app = _fake_mcp_app()

    async def app(scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await mcp_app(scope, receive, send)
            return
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        path = scope["path"]
        sidecar.seen.append(
            (path, {name: headers.get(name.lower()) for name in CREDENTIALS})
        )
        if sidecar.refuse_sessions and SESSION_HEADER in headers:
            await _respond(send, 401, b'{"error":"workflow.session_expired"}')
        elif path == INVOKE_PATH:
            await _respond(send, 200, b"http-whoami")
        elif path.startswith(MCP_PREFIX):
            # The sidecar's MCP route, cut down to its path rewrite.
            scope = dict(scope, path=path[len(MCP_PREFIX) :], raw_path=None)
            await mcp_app(scope, receive, send)
        else:
            await _respond(send, 404, b"")

    return app


async def _respond(send: Any, status: int, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json")],
        }
    )
    await send({"type": "http.response.body", "body": body})


@pytest.fixture(autouse=True)
def example_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the settings the example reads, so a developer's shell cannot leak in."""
    for name in EXAMPLE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")


@pytest.fixture
def http_sidecar(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHttpSidecar]:
    sidecar = FakeHttpSidecar()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    config = uvicorn.Config(
        _sidecar_app(sidecar),
        log_level="warning",
        timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SECONDS,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, args=([sock],), daemon=True)
    thread.start()
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline
        time.sleep(0.01)
    sidecar.url = f"http://127.0.0.1:{port}"
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar.url)
    monkeypatch.setenv("MCP_SERVER", MCP_SERVER)
    try:
        yield sidecar
    finally:
        server.should_exit = True
        thread.join(timeout=STARTUP_TIMEOUT_SECONDS)
        sock.close()
        assert not thread.is_alive()


@pytest.fixture(autouse=True)
def inbound_user_token() -> Iterator[None]:
    """A caller's token in context, which a tool call must never send."""
    set_current_token(INBOUND_USER_TOKEN)
    yield
    clear_current_token()


def _run_ctx(grant: Optional[str]) -> _Ctx:
    return _Ctx(("run-1", [_started(execution=EXECUTION, grant=grant)]))


def _call_tools(ctx: _Ctx) -> Tuple[str, str]:
    mcp_text = asyncio.run(example.call_mcp_tool(ctx, {"tool": "whoami"}))
    http_text = example.call_http_tool(ctx, None)
    return mcp_text, http_text


# Start metadata


def test_start_carries_the_user_only_as_metadata(
    fake_sidecar: Tuple[FakeSidecar, str],
) -> None:
    sidecar, port = fake_sidecar
    example.start_run(example.workflow_client("127.0.0.1", port), FRESH)
    [metadata] = sidecar.metadata_of(START)
    assert metadata[USER_TOKEN_METADATA] == FRESH
    assert REQUIRE_SESSION_METADATA not in metadata
    [workflow_input] = sidecar.start_inputs
    assert FRESH not in workflow_input


def test_start_without_a_user_carries_no_token(
    fake_sidecar: Tuple[FakeSidecar, str],
) -> None:
    sidecar, port = fake_sidecar
    example.start_run(example.workflow_client("127.0.0.1", port), None)
    [metadata] = sidecar.metadata_of(START)
    assert USER_TOKEN_METADATA not in metadata


# The workflow


def test_every_tool_is_scheduled_with_session_propagation() -> None:
    scheduled: List[Tuple[Any, Dict[str, Any]]] = []

    class _WorkflowCtx:
        def call_activity(self, activity: Any, **kwargs: Any) -> str:
            scheduled.append((activity, kwargs))
            return activity.__name__

    run = example.tool_run(_WorkflowCtx(), {"tool": "whoami"})
    task = next(run)
    with pytest.raises(StopIteration) as done:
        while True:
            task = run.send(f"{task} result")
    assert done.value.value == {
        "mcp": "call_mcp_tool result",
        "http": "call_http_tool result",
    }
    assert [activity for activity, _ in scheduled] == [
        example.call_mcp_tool,
        example.call_http_tool,
    ]
    for _, kwargs in scheduled:
        assert kwargs["propagation"] is SESSION_PROPAGATION


# Header output


@pytest.mark.parametrize(
    ("grant", "expected"),
    [
        (GRANT, {SESSION_HEADER: GRANT, EXECUTION_HEADER: EXECUTION}),
        (None, {}),
    ],
    ids=["with-user", "without-user"],
)
def test_session_headers_replace_the_user_token(
    grant: Optional[str],
    expected: Dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = "http://127.0.0.1:3500"
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", sidecar)
    with workflow_session(_run_ctx(grant)):
        assert workflow_session_headers(sidecar + "/v1.0/invoke/x") == expected
        assert workflow_session_headers("https://tools.example/mcp") == {}


# Tool calls through the fake sidecar


def test_tool_calls_carry_the_session_and_never_a_user_token(
    http_sidecar: FakeHttpSidecar,
) -> None:
    assert _call_tools(_run_ctx(GRANT)) == ("mcp-whoami", "http-whoami")

    assert any(path.startswith(MCP_PREFIX) for path in http_sidecar.paths())
    assert INVOKE_PATH in http_sidecar.paths()
    for headers in http_sidecar.credentials():
        assert headers == {
            SESSION_HEADER: GRANT,
            EXECUTION_HEADER: EXECUTION,
            USER_TOKEN_HEADER: None,
        }


def test_tool_calls_without_a_user_carry_no_credential(
    http_sidecar: FakeHttpSidecar,
) -> None:
    assert _call_tools(_run_ctx(None)) == ("mcp-whoami", "http-whoami")

    assert http_sidecar.seen
    for headers in http_sidecar.credentials():
        assert headers == dict.fromkeys(CREDENTIALS)


def test_refused_session_fails_the_activity_without_retry(
    http_sidecar: FakeHttpSidecar,
) -> None:
    http_sidecar.refuse_sessions = True
    ctx = _run_ctx(GRANT)
    with pytest.raises(NonRetryableError, match="session_expired") as mcp_failure:
        asyncio.run(example.call_mcp_tool(ctx, {"tool": "whoami"}))
    with pytest.raises(NonRetryableError, match="session_expired") as http_failure:
        example.call_http_tool(ctx, None)
    for failure in (mcp_failure.value, http_failure.value):
        assert GRANT not in str(failure)


def test_a_refusal_beside_another_error_is_still_found() -> None:
    refusal = SessionExpiredError()
    group = ExceptionGroup(
        "task group", [OSError("reset"), ExceptionGroup("inner", [refusal])]
    )
    assert example._first_session_error(group) is refusal
    assert example._first_session_error(ExceptionGroup("g", [OSError()])) is None
