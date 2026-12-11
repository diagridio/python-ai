# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Who may reach the routes that name a run.

The resume route is opt-in, and ``serve(authorize=...)`` guards every route
that takes a workflow id before the run is looked up.
"""

import unittest
from typing import Any, Dict, List, Tuple
from unittest import mock

from fastapi.testclient import TestClient

from .streaming_helpers import _chat_graph, serve_app
from .test_runner import _RunnerTestCase

_ROUTES = [
    ("get", "/agent/run/wf-1", {}),
    ("get", "/agent/run/wf-1/stream", {}),
    ("post", "/agent/run/wf-1/resume", {"json": {"resume": "yes"}}),
]


class TestRunRouteAccess(_RunnerTestCase):
    def _client(self, **serve_kwargs: Any) -> Tuple[TestClient, Any]:
        runner = _chat_graph(name="route-access")
        runner._started = True
        runner._workflow_client = mock.Mock()
        runner._workflow_client.get_workflow_state.return_value = None
        return TestClient(serve_app(runner, **serve_kwargs)), runner

    def test_the_resume_route_is_off_by_default(self):
        http, runner = self._client(enable_resume_route=False)
        response = http.post("/agent/run/wf-1/resume", json={"resume": "yes"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Not Found")
        runner._workflow_client.get_workflow_state.assert_not_called()

    def test_the_resume_route_is_off_when_serve_is_not_given_the_flag(self):
        runner = _chat_graph(name="route-access-default")
        runner._started = True
        runner._workflow_client = mock.Mock()
        captured: Dict[str, Any] = {}
        with (
            mock.patch("uvicorn.run", lambda app, **kw: captured.update(app=app)),
            mock.patch.object(runner, "_setup_telemetry"),
            mock.patch.object(runner, "_setup_serve_defaults"),
        ):
            runner.serve()
        http = TestClient(captured["app"])
        response = http.post("/agent/run/wf-1/resume", json={"resume": "yes"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Not Found")
        runner._workflow_client.get_workflow_state.assert_not_called()

    def test_a_refused_request_gets_403_before_the_run_is_looked_up(self):
        seen: List[Tuple[str, str]] = []

        def authorize(request: Any, workflow_id: str) -> bool:
            seen.append((request.url.path, workflow_id))
            return False

        http, runner = self._client(authorize=authorize)
        for method, path, kw in _ROUTES:
            with self.subTest(path=path):
                self.assertEqual(getattr(http, method)(path, **kw).status_code, 403)
        self.assertEqual([wf for _, wf in seen], ["wf-1"] * len(_ROUTES))
        runner._workflow_client.get_workflow_state.assert_not_called()

    def test_an_async_authorizer_that_allows_lets_the_request_through(self):
        async def authorize(request: Any, workflow_id: str) -> bool:
            return request.headers.get("x-user") == "owner"

        http, _ = self._client(authorize=authorize)
        for method, path, kw in _ROUTES:
            with self.subTest(path=path):
                allowed = getattr(http, method)(path, headers={"x-user": "owner"}, **kw)
                # through the check: the run is unknown
                self.assertEqual(allowed.status_code, 404)
                self.assertEqual(allowed.json()["detail"], "Workflow not found")
                refused = getattr(http, method)(path, **kw)
                self.assertEqual(refused.status_code, 403)


if __name__ == "__main__":
    unittest.main()
