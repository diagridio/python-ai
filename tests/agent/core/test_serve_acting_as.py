# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Runs started through each runner entry point carry the user to the sidecar."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, Iterator, Tuple
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from diagrid.agent.core.workflow.runner import BaseWorkflowRunner
from diagrid.identity import OAuthConfig, acting_as
from diagrid.identity.start import REQUIRE_SESSION_METADATA, USER_TOKEN_METADATA
from tests.identity.fake_sidecar import START, FakeSidecar
from tests.identity.test_acting import API_AUDIENCE, jwt_with

IDP_ISSUER = "https://login.example.com/tenant/v2.0"
DP_SENTRY_ISSUER = "https://oidc.dataplane.example.com/org/region"
USER_HEADER = "X-Diagrid-User-Token"
Sidecar = Tuple[FakeSidecar, str]


def fresh_token(issuer: str = IDP_ISSUER) -> str:
    return jwt_with(aud=API_AUDIENCE, iat=time.time(), iss=issuer, sub="user-1")


class StartingRunner(BaseWorkflowRunner):
    """A runner whose entry points start a workflow on the real client."""

    def __init__(self, port: str, **kwargs: Any) -> None:
        super().__init__(
            "agent", framework="test", host="127.0.0.1", port=port, **kwargs
        )

    def _setup_telemetry(self) -> None:
        pass

    def _setup_serve_defaults(self) -> None:
        pass

    def _register_workflow_components(self) -> None:
        pass

    def invoke(self, task: str) -> str:
        assert self._workflow_client is not None
        return self._workflow_client.schedule_new_workflow(
            "dapr.test.Agent.workflow", input={"task": task}
        )

    async def run_async(self, task: str) -> AsyncIterator[Dict[str, Any]]:
        yield {"type": "workflow_started", "workflow_id": self.invoke(task)}
        yield {"type": "workflow_completed", "workflow_id": "done"}

    async def _serve_run(
        self,
        request: dict,
        session_id: str,  # type: ignore[type-arg]
    ) -> AsyncIterator[Dict[str, Any]]:
        async for event in self.run_async(request.get("task", "")):
            yield event


class FakeVerifier:
    """Accepts any token and returns its unverified claims."""

    def verify(self, raw_token: str) -> Dict[str, Any]:
        from diagrid.identity.acting import _unverified_claims

        return _unverified_claims(raw_token)


@pytest.fixture(autouse=True)
def _no_runtime() -> Iterator[None]:
    with (
        mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime"),
        mock.patch(
            "diagrid.agent.core.workflow.runner.discover_components"
        ) as discover,
    ):
        discover.return_value = mock.MagicMock(
            runtime_conf=None, memory_store_name=None
        )
        yield


@pytest.fixture
def verifier() -> Iterator[None]:
    with mock.patch(
        "diagrid.identity.asgi.build_verifier", return_value=FakeVerifier()
    ):
        yield


def serve_client(runner: BaseWorkflowRunner, **kwargs: Any) -> TestClient:
    return TestClient(runner._build_serve_app(**kwargs))


class TestInvokeAndRunAsync:
    def test_invoke_inside_acting_as_carries_the_token(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        runner.start()
        token = fresh_token()
        with acting_as(token):
            runner.invoke("hi")
        [md] = sidecar.metadata_of(START)
        assert md[USER_TOKEN_METADATA] == token

    def test_run_async_inside_acting_as_carries_the_token(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        runner.start()
        token = fresh_token()

        async def drive() -> None:
            async for _ in runner.run_async("hi"):
                pass

        with acting_as(token):
            runner._run_sync(drive())
        [md] = sidecar.metadata_of(START)
        assert md[USER_TOKEN_METADATA] == token

    def test_invoke_without_acting_as_starts_with_no_user(
        self, fake_sidecar: Sidecar
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        runner.start()
        runner.invoke("hi")
        [md] = sidecar.metadata_of(START)
        assert USER_TOKEN_METADATA not in md

    def test_executor_hop_needs_copy_context(self, fake_sidecar: Sidecar) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        runner.start()
        token = fresh_token()
        with acting_as(token), ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(runner.invoke, "plain").result()
            context = contextvars.copy_context()
            pool.submit(context.run, runner.invoke, "copied").result()
        plain, copied = sidecar.metadata_of(START)
        assert USER_TOKEN_METADATA not in plain
        assert copied[USER_TOKEN_METADATA] == token

    def test_require_user_refuses_invoke_outside_acting_as(
        self, fake_sidecar: Sidecar
    ) -> None:
        from diagrid.identity import UserTokenErrorCodes, UserTokenRejectedError

        sidecar, port = fake_sidecar
        runner = StartingRunner(port, require_user=True)
        runner.start()
        with pytest.raises(UserTokenRejectedError) as excinfo:
            runner.invoke("hi")
        assert excinfo.value.code == UserTokenErrorCodes.MISSING
        assert sidecar.metadata_of(START) == []


class TestServe:
    def test_without_oauth_behaviour_is_unchanged(self, fake_sidecar: Sidecar) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        with serve_client(runner) as client:
            response = client.post(
                "/agent/run", json={"task": "hi"}, headers={USER_HEADER: fresh_token()}
            )
        assert response.status_code == 200
        [md] = sidecar.metadata_of(START)
        assert USER_TOKEN_METADATA not in md

    def test_oauth_starts_the_run_as_the_verified_caller(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        token = fresh_token()
        with serve_client(runner, oauth=OAuthConfig(issuer=IDP_ISSUER)) as client:
            response = client.post(
                "/agent/run",
                json={"task": "hi"},
                headers={USER_HEADER: f"Bearer {token}"},
            )
        assert response.status_code == 200, response.text
        [md] = sidecar.metadata_of(START)
        assert md[USER_TOKEN_METADATA] == token

    def test_oauth_refuses_a_request_without_a_token(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        with serve_client(runner, oauth=OAuthConfig(issuer=IDP_ISSUER)) as client:
            response = client.post("/agent/run", json={"task": "hi"})
        assert response.status_code == 401
        assert sidecar.metadata_of(START) == []

    def test_oauth_leaves_pubsub_routes_to_the_sidecar(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        _, port = fake_sidecar
        runner = StartingRunner(port)
        app = runner._build_serve_app(
            pubsub_name="pubsub",
            subscribe_topic="tasks",
            oauth=OAuthConfig(issuer=IDP_ISSUER),
        )
        with TestClient(app) as client:
            assert client.get("/dapr/subscribe").status_code == 200

    def test_pubsub_event_without_a_user_is_dropped_when_required(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port, require_user=True)
        app = runner._build_serve_app(
            pubsub_name="pubsub",
            subscribe_topic="tasks",
            oauth=OAuthConfig(issuer=IDP_ISSUER),
        )
        with TestClient(app) as client:
            response = client.post("/events/tasks", json={"data": {"task": "hi"}})
        assert response.status_code == 200
        assert response.json() == {"status": "DROP"}
        assert sidecar.metadata_of(START) == []

    def test_dp_sentry_caller_starts_with_no_user(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port)
        with serve_client(runner, oauth=OAuthConfig()) as client:
            response = client.post(
                "/agent/run",
                json={"task": "hi"},
                headers={USER_HEADER: fresh_token(DP_SENTRY_ISSUER)},
            )
        assert response.status_code == 200
        [md] = sidecar.metadata_of(START)
        assert USER_TOKEN_METADATA not in md

    def test_dp_sentry_caller_is_refused_when_a_user_is_required(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port, require_user=True)
        with serve_client(runner, oauth=OAuthConfig()) as client:
            response = client.post(
                "/agent/run",
                json={"task": "hi"},
                headers={USER_HEADER: fresh_token(DP_SENTRY_ISSUER)},
            )
        assert response.status_code == 403
        assert response.json()["error"] == "user_token.not_startable"
        assert sidecar.metadata_of(START) == []

    def test_require_user_sends_require_session(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        sidecar, port = fake_sidecar
        runner = StartingRunner(port, require_user=True)
        with serve_client(runner, oauth=OAuthConfig(issuer=IDP_ISSUER)) as client:
            response = client.post(
                "/agent/run", json={"task": "hi"}, headers={USER_HEADER: fresh_token()}
            )
        assert response.status_code == 200, response.text
        [md] = sidecar.metadata_of(START)
        assert md[REQUIRE_SESSION_METADATA] == "true"

    def test_sidecar_refusal_is_a_401_without_the_token(
        self, fake_sidecar: Sidecar, verifier: None
    ) -> None:
        import grpc

        sidecar, port = fake_sidecar
        sidecar.refuse_start = (grpc.StatusCode.UNAUTHENTICATED, "user token rejected")
        runner = StartingRunner(port)
        token = fresh_token()
        with serve_client(runner, oauth=OAuthConfig(issuer=IDP_ISSUER)) as client:
            response = client.post(
                "/agent/run", json={"task": "hi"}, headers={USER_HEADER: token}
            )
        assert response.status_code == 401
        assert response.json()["error"] == "UNAUTHENTICATED"
        assert token not in response.text


@pytest.mark.parametrize(
    "module, runner_name",
    [
        ("diagrid.agent.langgraph.runner", "DaprWorkflowGraphRunner"),
        ("diagrid.agent.crewai.runner", "DaprWorkflowAgentRunner"),
        ("diagrid.agent.strands.runner", "DaprWorkflowAgentRunner"),
    ],
)
def test_adapter_runners_use_the_shared_client_and_app(
    module: str, runner_name: str
) -> None:
    """Every adapter start goes through the base runner's intercepted client."""
    runner_cls = getattr(importlib.import_module(module), runner_name)
    assert runner_cls.start is BaseWorkflowRunner.start
    assert runner_cls._build_serve_app is BaseWorkflowRunner._build_serve_app


def test_langgraph_serve_forwards_oauth() -> None:
    from diagrid.agent.langgraph.runner import DaprWorkflowGraphRunner

    runner = DaprWorkflowGraphRunner.__new__(DaprWorkflowGraphRunner)
    oauth = OAuthConfig(issuer=IDP_ISSUER)
    with mock.patch.object(BaseWorkflowRunner, "serve") as base_serve:
        runner.serve(oauth=oauth)
    assert base_serve.call_args.kwargs["oauth"] is oauth


def test_event_loop_task_sees_the_block(fake_sidecar: Sidecar) -> None:
    """A task created inside the block copies the context, so it sees the user."""
    sidecar, port = fake_sidecar
    runner = StartingRunner(port)
    runner.start()
    token = fresh_token()

    async def main() -> None:
        with acting_as(token):
            await asyncio.get_running_loop().run_in_executor(
                None, contextvars.copy_context().run, runner.invoke, "hi"
            )

    asyncio.run(main())
    [md] = sidecar.metadata_of(START)
    assert md[USER_TOKEN_METADATA] == token
