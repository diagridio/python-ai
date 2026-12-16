# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""DurableAgent starts its runs as the user, through a real workflow client."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any, Iterator, Tuple
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("strands")
pytest.importorskip("jwt")

from diagrid.agent.strands.durable_agent import DurableAgent  # noqa: E402
from diagrid.identity import acting_as  # noqa: E402
from diagrid.identity.start import (  # noqa: E402
    REQUIRE_SESSION_METADATA,
    USER_TOKEN_METADATA,
)
from tests.identity.fake_sidecar import (  # noqa: E402
    GET,
    START,
    FakeSidecar,
    fake_sidecar,  # noqa: F401
)
from tests.identity.test_start import FRESH  # noqa: E402

RESULT = "done"
Sidecar = Tuple[FakeSidecar, str]


def _agent() -> Any:
    return SimpleNamespace(
        model=MagicMock(),
        system_prompt="",
        tool_registry=SimpleNamespace(registry={}),
        messages=[],
    )


@pytest.fixture
def runtime() -> Iterator[MagicMock]:
    """The workflow runtime ``DurableAgent.start`` builds, never started for real."""
    runtime = MagicMock()
    with (
        patch("dapr.ext.workflow.WorkflowRuntime", return_value=runtime),
        patch("time.sleep"),
    ):
        yield runtime


@pytest.fixture
def sidecar(
    fake_sidecar: Sidecar,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> FakeSidecar:
    """A fake sidecar the agent's default workflow client connects to."""
    sidecar, port = fake_sidecar
    monkeypatch.delenv("DAPR_GRPC_ENDPOINT", raising=False)
    monkeypatch.setenv("DAPR_RUNTIME_HOST", "127.0.0.1")
    monkeypatch.setenv("DAPR_GRPC_PORT", port)
    sidecar.completed_output = json.dumps({"result": RESULT, "messages": None})
    return sidecar


def test_run_inside_acting_as_starts_as_the_user(
    sidecar: FakeSidecar, runtime: MagicMock
) -> None:
    durable = DurableAgent(_agent(), name="who")
    with acting_as(FRESH):
        assert durable("hi") == RESULT

    [start_md] = sidecar.metadata_of(START)
    assert start_md[USER_TOKEN_METADATA] == FRESH
    assert REQUIRE_SESSION_METADATA not in start_md
    gets = sidecar.metadata_of(GET)
    assert gets
    for metadata in gets:
        assert USER_TOKEN_METADATA not in metadata
    # The token reaches the sidecar as start metadata, never as workflow input.
    assert all(FRESH not in body for body in sidecar.start_inputs)


def test_started_outside_acting_as_then_run_inside_starts_as_the_user(
    sidecar: FakeSidecar, runtime: MagicMock
) -> None:
    # The example's order: the worker and client start with no user, and the
    # user is read when the run starts, not when the client was built.
    durable = DurableAgent(_agent(), name="who")
    durable.start()
    with acting_as(FRESH):
        assert durable("hi") == RESULT

    [start_md] = sidecar.metadata_of(START)
    assert start_md[USER_TOKEN_METADATA] == FRESH
    assert REQUIRE_SESSION_METADATA not in start_md


def test_run_outside_acting_as_starts_with_no_user(
    sidecar: FakeSidecar, runtime: MagicMock
) -> None:
    durable = DurableAgent(_agent(), name="who")
    assert durable("hi") == RESULT

    [start_md] = sidecar.metadata_of(START)
    assert USER_TOKEN_METADATA not in start_md
    assert REQUIRE_SESSION_METADATA not in start_md


def test_start_runs_the_worker_without_running_a_task(
    sidecar: FakeSidecar, runtime: MagicMock
) -> None:
    durable = DurableAgent(_agent(), name="who")
    durable.start()
    durable.start()

    runtime.start.assert_called_once()
    runtime.register_workflow.assert_called_once()
    assert sidecar.calls == []

    assert durable("hi") == RESULT
    runtime.start.assert_called_once()
    assert len(sidecar.metadata_of(START)) == 1


def test_concurrent_first_calls_start_the_worker_once(
    sidecar: FakeSidecar, runtime: MagicMock
) -> None:
    durable = DurableAgent(_agent(), name="who")
    barrier = threading.Barrier(8)

    def go() -> None:
        barrier.wait()
        durable.start()

    threads = [threading.Thread(target=go) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    runtime.start.assert_called_once()
    runtime.register_workflow.assert_called_once()
