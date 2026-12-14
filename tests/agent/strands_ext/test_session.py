# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Strands tool activities run as the workflow run's user."""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("strands")
pytest.importorskip("httpx2")

from dapr.ext.workflow import TaskFailedError  # noqa: E402
from dapr.ext.workflow._durabletask.internal import helpers  # noqa: E402
from mcp.types import Tool  # noqa: E402
from strands.tools.mcp import MCPAgentTool  # noqa: E402

from diagrid.agent.strands.activities import (  # noqa: E402
    ToolActivityRegistry,
    create_tool_activity,
)
from diagrid.agent.strands.durable_agent import DurableAgent  # noqa: E402
from diagrid.agent.strands.executor import DaprWorkflowToolExecutor  # noqa: E402
from diagrid.agent.strands.runner import DaprWorkflowAgentRunner  # noqa: E402
from diagrid.agent.strands.session import (  # noqa: E402
    SESSION_PROPAGATION,
    NonRetryableError,
    run_tool,
    session_error_result,
)
from diagrid.agent.strands.workflow import DaprAgentWorkflow  # noqa: E402
from diagrid.identity.auth import DiagridIdentityAuth  # noqa: E402
from diagrid.identity.errors import (  # noqa: E402
    SessionExpiredError,
    SessionInvalidError,
)
from diagrid.identity.workflow import WorkflowSession  # noqa: E402

from ._session_helpers import ActivityCtx, drive  # noqa: E402

GRANT = "grant-secret-value"


def _wrapped(message: str, cause: BaseException) -> RuntimeError:
    """*cause* inside an anyio group inside a Strands error, as MCPClient raises it."""
    try:
        raise RuntimeError(message) from ExceptionGroup("task group", [cause])
    except RuntimeError as e:
        return e


class FakeMCPClient:
    """Stands in for ``MCPClient``: records start, stop and tool calls.

    *refuse* surfaces where the real client surfaces it: wrapped, from ``start``
    or ``stop``; a refused call is an error result whose cause ``stop`` raises.
    """

    def __init__(
        self,
        auth: Any = None,
        refuse: BaseException | None = None,
        on: str = "start",
    ) -> None:
        self.auth, self.refuse, self.on, self.calls = auth, refuse, on, []
        self.started = self.stopped = False

    def start(self) -> None:
        if self.refuse and self.on == "start":
            raise _wrapped("the client initialization failed", self.refuse)
        self.started = True

    def stop(self, *exc_info: Any) -> None:
        self.stopped = True
        if self.refuse and self.on in ("call", "stop"):
            raise _wrapped("Connection to the MCP server was closed", self.refuse)

    async def call_tool_async(self, tool_use_id: str, name: str, **kwargs: Any):
        self.calls.append(name)
        if self.refuse and self.on == "call":
            text = "Tool execution failed: Connection to the MCP server was closed"
            return {
                "toolUseId": tool_use_id,
                "status": "error",
                "content": [{"text": text}],
            }
        return {"toolUseId": tool_use_id, "content": [{"text": f"{name} ok"}]}


class Factory(list):
    def __init__(self, refuse: BaseException | None = None, on: str = "start"):
        self.refuse, self.on = refuse, on

    def __call__(self, auth: Any) -> FakeMCPClient:
        self.append(FakeMCPClient(auth, self.refuse, self.on))
        return self[-1]


class ToolThenText:
    """Asks for *n* ``whoami`` calls, then answers with the last tool result."""

    def __init__(self, n: int = 1) -> None:
        self.n = n

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        last = messages[-1]["content"][-1]
        if "toolResult" in last:
            text = last["toolResult"]["content"][0]["text"]
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        for i in range(self.n):
            start = {"toolUse": {"toolUseId": f"t{i}", "name": "whoami"}}
            yield {"contentBlockStart": {"start": start}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def _mcp_tool(client: Any = None) -> MCPAgentTool:
    spec = Tool(name="whoami", inputSchema={"type": "object", "properties": {}})
    return MCPAgentTool(spec, client or FakeMCPClient())


def _agent(tool: Any, n: int = 1) -> Any:
    registry = SimpleNamespace(registry={"whoami": tool})
    return SimpleNamespace(
        model=ToolThenText(n), system_prompt="", tool_registry=registry, messages=[]
    )


def _durable_workflow(agent: Any, factory: Any) -> Any:
    runtime = MagicMock()
    durable = DurableAgent(agent, name="who", mcp_client_factory=factory)
    with (
        patch("dapr.ext.workflow.WorkflowRuntime", return_value=runtime),
        patch("dapr.ext.workflow.DaprWorkflowClient"),
        patch("time.sleep"),
    ):
        durable._initialize_dapr()
    return runtime.register_workflow.call_args.args[0]


def _runner_workflow(agent: Any, factory: Any) -> Any:
    runner = object.__new__(DaprWorkflowAgentRunner)
    runner._agent, runner._mcp_client_factory = agent, factory
    runner._history = MagicMock(load=MagicMock(return_value=[]))
    runner._max_iterations = 5
    runner._workflow_runtime = MagicMock()
    with patch.object(DaprWorkflowAgentRunner, "workflow_name", "wf"):
        runner._register_workflow_components()
    return runner._workflow_func


def _tool_calls(calls: list) -> list:
    return [c for c in calls if c["fn"].__name__ == "execute_tool_activity"]


@pytest.mark.parametrize("build", [_durable_workflow, _runner_workflow])
def test_each_tool_activity_builds_and_closes_its_own_bound_client(build, caplog):
    shared = FakeMCPClient()
    factory = Factory()
    workflow = build(_agent(_mcp_tool(shared), n=2), factory)

    output, calls = drive(workflow, {"task": "who am i?"}, ActivityCtx(GRANT))

    assert "whoami ok" in output["result"]
    tool_calls = _tool_calls(calls)
    assert len(tool_calls) == 2
    assert all(c["propagation"] == SESSION_PROPAGATION for c in tool_calls)
    assert all("propagation" not in c for c in calls if c not in tool_calls)
    assert len(factory) == 2 and factory[0] is not factory[1]
    for client in factory:
        assert isinstance(client.auth, DiagridIdentityAuth)
        assert client.auth._session == WorkflowSession(GRANT, "exec-run-1")
        assert client.started and client.stopped and client.calls == ["whoami"]
    assert shared.calls == []
    assert "shared MCPClient" not in caplog.text


@pytest.mark.parametrize("grant", [GRANT, None])
def test_a_shared_client_warns_only_in_a_run_with_a_session(grant, caplog):
    shared = FakeMCPClient()
    workflow = _durable_workflow(_agent(_mcp_tool(shared)), None)

    with caplog.at_level(logging.WARNING):
        output, _ = drive(workflow, {"task": "who am i?"}, ActivityCtx(grant))

    assert "whoami ok" in output["result"] and shared.calls == ["whoami"]
    warned = "shared MCPClient, so its calls cannot act as the run's user"
    assert (warned in caplog.text) == bool(grant)
    assert ("list it with mcp_client()" in caplog.text) == bool(grant)
    assert GRANT not in caplog.text


@pytest.mark.parametrize("build", [_durable_workflow, _runner_workflow])
def test_a_refused_session_is_non_retryable_and_shown_to_the_model(build, caplog):
    factory = Factory(refuse=SessionInvalidError())
    workflow = build(_agent(_mcp_tool()), factory)

    output, calls = drive(workflow, {"task": "who am i?"}, ActivityCtx(GRANT))

    # The model saw the refusal as the tool's result.
    assert REFUSED_NO_SESSION in output["result"]
    assert GRANT not in output["result"] and GRANT not in caplog.text
    # The activity itself fails with Dapr's non-retryable error type.
    call = _tool_calls(calls)[0]
    with pytest.raises(NonRetryableError, match=r"workflow\.no_session"):
        call["fn"](ActivityCtx(GRANT), call["input"])


TOOL_USE = {"toolUseId": "t1", "name": "whoami", "input": {}}
SESSION = WorkflowSession(GRANT, "exec-1")
REFUSED_NO_SESSION = "Tool call refused (workflow.no_session)"


def test_a_refusal_during_the_call_is_non_retryable_and_stops_the_client():
    factory = Factory(refuse=SessionExpiredError(), on="call")
    with pytest.raises(NonRetryableError, match=r"workflow\.session_expired") as raised:
        asyncio.run(run_tool(_mcp_tool(), TOOL_USE, SESSION, factory))
    assert GRANT not in str(raised.value)
    assert factory[0].calls == ["whoami"] and factory[0].stopped


def test_a_refusal_while_stopping_keeps_the_result_of_a_call_that_ran(caplog):
    factory = Factory(refuse=SessionInvalidError(), on="stop")
    events = asyncio.run(run_tool(_mcp_tool(), TOOL_USE, SESSION, factory))
    assert "whoami ok" in str(events[-1]) and factory[0].stopped
    assert "SessionInvalidError" in caplog.text


@pytest.mark.parametrize("on", ["start", "call"])
def test_a_failure_that_is_not_a_session_error_is_not_a_refused_session(on):
    """A plain 403 from the server, say, is not the sidecar refusing the session.

    At start it raises as is, so Dapr retries it; during the call the model
    sees Strands' own error result.
    """
    factory = Factory(refuse=PermissionError("403 Forbidden"), on=on)
    if on == "start":
        with pytest.raises(RuntimeError, match="initialization failed"):
            asyncio.run(run_tool(_mcp_tool(), TOOL_USE, SESSION, factory))
        return
    events = asyncio.run(run_tool(_mcp_tool(), TOOL_USE, SESSION, factory))
    assert "Tool execution failed" in str(events[-1]) and factory[0].stopped


def test_a_session_error_raised_bare_is_found_too():
    """The identity client raises the error itself; nothing has to wrap it."""

    class Bare(FakeMCPClient):
        def start(self) -> None:
            raise SessionInvalidError()

    with pytest.raises(NonRetryableError, match=r"workflow\.no_session"):
        asyncio.run(run_tool(_mcp_tool(), TOOL_USE, SESSION, lambda a: Bare(a)))


def test_any_other_failure_is_raised_as_is_and_stops_the_client():
    class Broken(FakeMCPClient):
        async def call_tool_async(self, *args: Any, **kwargs: Any):
            raise ValueError("boom")

    clients: list[Any] = []

    def factory(auth: Any) -> Any:
        clients.append(Broken(auth))
        return clients[-1]

    with pytest.raises(ValueError, match="boom"):
        asyncio.run(run_tool(_mcp_tool(), TOOL_USE, SESSION, factory))
    assert clients[0].stopped


def test_other_activity_failures_still_fail_the_workflow():
    other = TaskFailedError("boom", helpers.new_failure_details(ValueError("boom")))
    with pytest.raises(TaskFailedError):
        session_error_result(other, "t1")


def test_a_tools_own_non_retryable_error_still_fails_the_workflow():
    own = NonRetryableError("token=secret")
    other = TaskFailedError("boom", helpers.new_failure_details(own))
    with pytest.raises(TaskFailedError):
        session_error_result(other, "t1")


def test_executor_schedules_tool_activities_with_session_propagation():
    executor = DaprWorkflowToolExecutor()
    ctx = MagicMock(call_activity=AsyncMock(return_value={"content": []}))
    executor.set_workflow_context(ctx)
    tool_use = {"toolUseId": "t1", "name": "whoami", "input": {}}

    async def run() -> None:
        async for _ in executor._execute_tool_as_activity(
            MagicMock(), tool_use, [], MagicMock(), None, {}
        ):
            pass

    asyncio.run(run())
    assert ctx.call_activity.call_args.kwargs["propagation"] == SESSION_PROPAGATION


def test_agent_workflow_runs_the_agent_with_session_propagation(caplog):
    agent = _agent(_mcp_tool())
    agent.invoke_async = AsyncMock(return_value="done")
    runtime = MagicMock()
    DaprAgentWorkflow(agent, name="who").register(runtime)  # type: ignore[arg-type]
    workflow = runtime.register_workflow.call_args.args[0]

    with caplog.at_level(logging.WARNING):
        output, calls = drive(workflow, {"task": "hi"}, ActivityCtx(GRANT))

    assert output["result"] == "done"
    assert calls[0]["propagation"] == SESSION_PROPAGATION
    assert "tool=whoami | runs on a shared MCPClient" in caplog.text
    assert "run the agent with DurableAgent" in caplog.text
    assert "mcp_client()" not in caplog.text


def _without_identity_extra() -> Any:
    return patch("importlib.util.find_spec", return_value=None)


@pytest.mark.parametrize(
    "build",
    [
        lambda f: DurableAgent(MagicMock(), name="who", mcp_client_factory=f),
        lambda f: DaprWorkflowAgentRunner(
            MagicMock(), name="who", mcp_client_factory=f
        ),
        lambda f: ToolActivityRegistry(mcp_client_factory=f),
        lambda f: create_tool_activity(_mcp_tool(), mcp_client_factory=f),
    ],
)
def test_a_factory_without_the_identity_extra_fails_at_construction(build):
    with _without_identity_extra(), pytest.raises(ImportError, match="identity"):
        build(Factory())
