# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tests for the start interceptor, through a real DaprWorkflowClient."""

from __future__ import annotations

import contextvars
import threading
import time
import traceback
from typing import Any, List, Tuple

import grpc
import pytest
from dapr.ext.workflow import DaprWorkflowClient

from diagrid.identity import UserTokenErrorCodes, UserTokenRejectedError, acting_as
from diagrid.identity.acting import STALE_AFTER_SECONDS
from diagrid.identity.start import (
    REQUIRE_SESSION_METADATA,
    USER_TOKEN_METADATA,
    start_interceptors,
    workflow_client,
)
from tests.identity.fake_sidecar import (
    GET,
    PURGE,
    RAISE_EVENT,
    START,
    TERMINATE,
    FakeSidecar,
)
from tests.identity.test_acting import API_AUDIENCE, jwt_with

WORKFLOW = "dapr.test.Agent.workflow"
FRESH = jwt_with(aud=API_AUDIENCE, iat=time.time())
STALE = jwt_with(aud=API_AUDIENCE, iat=time.time() - STALE_AFTER_SECONDS - 60)


def client_for(port: str, require_user: bool = False) -> DaprWorkflowClient:
    return DaprWorkflowClient(
        host="127.0.0.1",
        port=port,
        interceptors=start_interceptors(require_user=require_user),
    )


def start(client: DaprWorkflowClient) -> str:
    return client.schedule_new_workflow(WORKFLOW, input={"task": "hi"})


Sidecar = Tuple[FakeSidecar, str]


def test_only_start_instance_carries_the_token(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    client = client_for(port)
    with acting_as(FRESH):
        instance_id = start(client)
        client.get_workflow_state(instance_id)
        client.raise_workflow_event(instance_id, "approve", data={})
        client.terminate_workflow(instance_id)
        client.purge_workflow(instance_id)

    [start_md] = sidecar.metadata_of(START)
    assert start_md[USER_TOKEN_METADATA] == FRESH
    assert REQUIRE_SESSION_METADATA not in start_md
    for method in (GET, RAISE_EVENT, TERMINATE, PURGE):
        for metadata in sidecar.metadata_of(method):
            assert USER_TOKEN_METADATA not in metadata, method


def test_no_block_starts_with_no_user(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    start(client_for(port))
    [start_md] = sidecar.metadata_of(START)
    assert USER_TOKEN_METADATA not in start_md


def test_token_never_goes_in_workflow_input(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    with acting_as(FRESH):
        start(client_for(port))
    [workflow_input] = sidecar.start_inputs
    assert FRESH not in workflow_input


def test_provider_is_called_for_each_start(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    calls: List[int] = []

    def provider() -> str:
        calls.append(1)
        return FRESH

    client = client_for(port)
    with acting_as(provider):
        start(client)
        start(client)
        client.get_workflow_state("x")
    assert len(calls) == 2
    assert [md[USER_TOKEN_METADATA] for md in sidecar.metadata_of(START)] == [
        FRESH,
        FRESH,
    ]


def test_required_sends_require_session(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    with acting_as(FRESH, required=True):
        start(client_for(port))
    [start_md] = sidecar.metadata_of(START)
    assert start_md[REQUIRE_SESSION_METADATA] == "true"


def test_require_user_refuses_a_start_with_no_block(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    with pytest.raises(UserTokenRejectedError) as excinfo:
        start(client_for(port, require_user=True))
    assert excinfo.value.code == UserTokenErrorCodes.MISSING
    assert sidecar.metadata_of(START) == []


def test_require_user_matches_required(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    with acting_as(FRESH):
        start(client_for(port, require_user=True))
    [start_md] = sidecar.metadata_of(START)
    assert start_md[USER_TOKEN_METADATA] == FRESH
    assert start_md[REQUIRE_SESSION_METADATA] == "true"


def test_unusable_token_never_reaches_the_sidecar(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    with acting_as(STALE):
        with pytest.raises(UserTokenRejectedError) as excinfo:
            start(client_for(port))
    assert excinfo.value.code == UserTokenErrorCodes.STALE
    assert sidecar.metadata_of(START) == []


def test_sidecar_refusal_is_user_token_rejected(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    sidecar.refuse_start = (grpc.StatusCode.UNAUTHENTICATED, "user token rejected")
    with acting_as(FRESH):
        with pytest.raises(UserTokenRejectedError) as excinfo:
            start(client_for(port))
    error = excinfo.value
    assert error.code == "UNAUTHENTICATED"
    assert "user token rejected" in str(error)
    assert "refreshed" in str(error)
    assert error.__cause__ is None
    assert error.__suppress_context__


def test_sidecar_refusal_never_echoes_the_token(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    sidecar.refuse_start = (grpc.StatusCode.UNAUTHENTICATED, f"bad token {FRESH}")
    with acting_as(FRESH):
        with pytest.raises(UserTokenRejectedError) as excinfo:
            start(client_for(port))
    assert FRESH not in str(excinfo.value)
    assert FRESH not in "".join(traceback.format_exception(excinfo.value))


def test_failed_precondition_maps_only_when_required(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    sidecar.refuse_start = (grpc.StatusCode.FAILED_PRECONDITION, "no session")
    with acting_as(FRESH, required=True):
        with pytest.raises(UserTokenRejectedError) as excinfo:
            start(client_for(port))
    assert excinfo.value.code == "FAILED_PRECONDITION"

    with acting_as(FRESH):
        with pytest.raises(grpc.RpcError):
            start(client_for(port))


def test_unavailable_stays_a_transient_rpc_error(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    sidecar.refuse_start = (grpc.StatusCode.UNAVAILABLE, "try again")
    with acting_as(FRESH):
        with pytest.raises(grpc.RpcError) as excinfo:
            start(client_for(port))
    assert not isinstance(excinfo.value, UserTokenRejectedError)


def test_refusal_without_a_token_passes_through(fake_sidecar: Sidecar) -> None:
    sidecar, port = fake_sidecar
    sidecar.refuse_start = (grpc.StatusCode.UNAUTHENTICATED, "denied")
    with pytest.raises(grpc.RpcError):
        start(client_for(port))


class TestThreadHops:
    def _start_on_thread(self, client: DaprWorkflowClient, target: Any) -> None:
        errors: List[BaseException] = []

        def run() -> None:
            try:
                target()
            except BaseException as err:  # pragma: no cover - surfaced below
                errors.append(err)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        assert not errors, errors

    def test_thread_that_did_not_open_the_block_sends_no_token(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        client = client_for(port)
        with acting_as(FRESH):
            self._start_on_thread(client, lambda: start(client))
        [start_md] = sidecar.metadata_of(START)
        assert USER_TOKEN_METADATA not in start_md

    def test_copy_context_carries_the_block_to_the_thread(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        client = client_for(port)
        with acting_as(FRESH):
            context = contextvars.copy_context()
            self._start_on_thread(client, lambda: context.run(start, client))
        [start_md] = sidecar.metadata_of(START)
        assert start_md[USER_TOKEN_METADATA] == FRESH

    def test_concurrent_blocks_each_send_their_own_user(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        client = client_for(port)
        tokens = [f"opaque-{i}" for i in range(8)]
        barrier = threading.Barrier(len(tokens))

        def run(token: str) -> None:
            with acting_as(token):
                barrier.wait()
                start(client)

        threads = [threading.Thread(target=run, args=(t,)) for t in tokens]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        sent = sorted(md[USER_TOKEN_METADATA] for md in sidecar.metadata_of(START))
        assert sent == sorted(tokens)


class _ClientWithoutInterceptors:
    """A workflow client as in a dapr release without ``interceptors=``."""

    def __init__(self, host: Any = None, port: Any = None) -> None:
        self.host = host
        self.port = port
        self.started: List[str] = []

    def schedule_new_workflow(self, workflow: str, **kwargs: Any) -> str:
        self.started.append(workflow)
        return "instance"


class TestWorkflowClient:
    def test_passes_the_interceptor_when_the_client_takes_it(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        client = workflow_client(host="127.0.0.1", port=port, require_user=True)
        with acting_as(FRESH):
            start(client)
        [start_md] = sidecar.metadata_of(START)
        assert start_md[USER_TOKEN_METADATA] == FRESH
        assert start_md[REQUIRE_SESSION_METADATA] == "true"

    def test_older_client_starts_runs_with_no_user(self) -> None:
        client = workflow_client(_ClientWithoutInterceptors, host="h", port="1")
        assert (client.host, client.port) == ("h", "1")
        assert client.schedule_new_workflow(WORKFLOW) == "instance"
        assert client.started == [WORKFLOW]

    def test_older_client_refuses_a_start_inside_acting_as(self) -> None:
        client = workflow_client(_ClientWithoutInterceptors)
        with acting_as(FRESH):
            with pytest.raises(RuntimeError, match="interceptors"):
                client.schedule_new_workflow(WORKFLOW)
        assert client.started == []

    def test_older_client_refuses_require_user(self) -> None:
        with pytest.raises(RuntimeError, match="require_user"):
            workflow_client(_ClientWithoutInterceptors, require_user=True)
