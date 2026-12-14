# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A DurableAgent run started inside ``acting_as`` sends the user only on its start.

The run goes through dapr-agents' ``AgentRunner`` on a real ``DaprWorkflowClient``
built by :func:`diagrid.identity.start.workflow_client`, against a fake sidecar.
"""

from __future__ import annotations

import asyncio
import time
from typing import List, Tuple
from unittest import mock

import pytest

from diagrid.identity import acting_as
from diagrid.identity.durable_agent import session_tool_call_headers
from diagrid.identity.start import USER_TOKEN_METADATA, workflow_client
from tests.identity.fake_sidecar import COMPLETED_OUTPUT, START, WAIT, FakeSidecar
from tests.identity.test_acting import API_AUDIENCE, jwt_with
from tests.identity.test_durable_agent import _agent

pytest.importorskip("dapr_agents")

Sidecar = Tuple[FakeSidecar, str]
TASK = {"task": "hi"}
FRESH = jwt_with(aud=API_AUDIENCE, iat=time.time())


def _run(port: str, wait: bool) -> str:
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
    runner = AgentRunner(wf_client=client)
    try:
        return asyncio.run(runner.run(agent, TASK, wait=wait, log=False))
    finally:
        runner.shutdown()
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
