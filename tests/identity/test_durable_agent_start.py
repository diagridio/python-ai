# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A DurableAgent run started inside ``acting_as`` sends the user only on its start.

The run goes through dapr-agents' ``AgentRunner`` on a real ``DaprWorkflowClient``
built by :func:`diagrid.identity.start.workflow_client`, against a fake sidecar.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, List, Optional, Tuple
from unittest import mock

import pytest

from diagrid.identity import acting_as
from diagrid.identity.durable_agent import session_tool_call_headers
from diagrid.identity.start import USER_TOKEN_METADATA, workflow_client
from tests.identity.fake_sidecar import (
    COMPLETED_OUTPUT,
    GET,
    START,
    TERMINATE,
    WAIT,
    FakeSidecar,
)
from tests.identity.test_acting import API_AUDIENCE, jwt_with
from tests.identity.test_durable_agent import _agent

pytest.importorskip("dapr_agents")

Sidecar = Tuple[FakeSidecar, str]
TASK = {"task": "hi"}
INSTANCE_ID = "run-1"
# Bounds the runner's wait, so a fake that never completes fails the test.
RUN_TIMEOUT_SECONDS = 10
FRESH = jwt_with(aud=API_AUDIENCE, iat=time.time())


def _run(
    port: str, wait: bool, then: Optional[Callable[[Any], None]] = None
) -> str:
    """Run the agent through a runner on the interceptor client.

    *then*, when given, makes further calls on that client after the run.
    """
    from dapr_agents import AgentRunner
    from dapr_agents.agents.configs import AgentMCPConfig

    agent = _agent(
        [],
        session_tool_call_headers(),
        # No real runtime or MCP discovery: only the start is under test.
        runtime=mock.MagicMock(),
        mcp=AgentMCPConfig(enabled=False),
    )
    client = workflow_client(host="127.0.0.1", port=port)
    runner = AgentRunner(wf_client=client, timeout_in_seconds=RUN_TIMEOUT_SECONDS)
    try:
        result = asyncio.run(
            runner.run(agent, TASK, instance_id=INSTANCE_ID, wait=wait, log=False)
        )
        if then is not None:
            then(client)
        return result
    finally:
        runner.shutdown(agent)
        # The runner leaves a client it was handed open.
        client.close()


def _calls_with_token(sidecar: FakeSidecar) -> List[str]:
    """The calls that sent the user's token, under its own key or any other."""
    return [
        name
        for name, md in sidecar.calls
        if USER_TOKEN_METADATA in md or FRESH in md.values()
    ]


def test_run_inside_acting_as_sends_the_token_only_on_start(
    fake_sidecar: Sidecar,
) -> None:
    sidecar, port = fake_sidecar
    with acting_as(FRESH):
        output = _run(port, wait=True)

    assert output == COMPLETED_OUTPUT
    [start_md] = sidecar.metadata_of(START)
    assert start_md[USER_TOKEN_METADATA] == FRESH
    assert sidecar.metadata_of(WAIT), "the runner never waited on the run"
    assert _calls_with_token(sidecar) == [START]
    assert all(FRESH not in value for value in sidecar.start_inputs)


def test_other_calls_inside_acting_as_send_no_token(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar

    def query_and_terminate(client: Any) -> None:
        client.get_workflow_state(INSTANCE_ID)
        client.terminate_workflow(INSTANCE_ID)

    with acting_as(FRESH):
        _run(port, wait=True, then=query_and_terminate)

    assert sidecar.metadata_of(GET) and sidecar.metadata_of(TERMINATE)
    assert _calls_with_token(sidecar) == [START]


def test_run_outside_acting_as_sends_no_token(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    _run(port, wait=True)

    assert sidecar.metadata_of(START)
    assert _calls_with_token(sidecar) == []


def test_detached_run_inside_acting_as_sends_the_token(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    with acting_as(FRESH):
        instance_id = _run(port, wait=False)

    assert instance_id
    [start_md] = sidecar.metadata_of(START)
    assert start_md[USER_TOKEN_METADATA] == FRESH
    assert _calls_with_token(sidecar) == [START]
