import logging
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
from diagrid.identity.outbound import reset_current_token, set_current_token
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


def _tool_call(name, call_id="call-1"):
    return {
        "tool_call": {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        },
        "instance_id": "run-1",
    }


def _agent(tools, tool_call_headers):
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

    with pytest.warns(DeprecationWarning):
        return MCPClient(persistent_connections=persistent)


def test_session_tool_call_headers_accepts_ephemeral_clients():
    clients = [_mcp_client(False), _mcp_client(False)]
    assert session_tool_call_headers(*clients) is session_headers_from_start
    assert session_tool_call_headers() is session_headers_from_start


def test_session_tool_call_headers_refuses_persistent_connections():
    with pytest.raises(SessionConfigurationError, match="persistent_connections"):
        session_tool_call_headers(_mcp_client(False), _mcp_client(True))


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
