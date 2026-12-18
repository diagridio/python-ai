# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tests for BaseWorkflowRunner."""

import asyncio
import inspect
from typing import Any, AsyncIterator
from unittest import TestCase, mock

from diagrid.agent.core.workflow.naming import build_workflow_name
from diagrid.agent.core.workflow.runner import BaseWorkflowRunner
from diagrid.identity.start import UserTokenStartInterceptor


def assert_client_built(
    mock_client_cls: mock.MagicMock, *, require_user: bool = False
) -> None:
    """The runner built one workflow client carrying the start interceptor."""
    mock_client_cls.assert_called_once()
    kwargs = mock_client_cls.call_args.kwargs
    assert kwargs["host"] is None and kwargs["port"] is None
    [interceptor] = kwargs["interceptors"]
    assert isinstance(interceptor, UserTokenStartInterceptor)
    assert interceptor._require_user is require_user


# DaprWorkflowClient as released before it took ``interceptors=``.
_OLD_CLIENT_SIGNATURE = inspect.Signature(
    [
        inspect.Parameter("host", inspect.Parameter.KEYWORD_ONLY, default=None),
        inspect.Parameter("port", inspect.Parameter.KEYWORD_ONLY, default=None),
    ]
)


class ConcreteRunner(BaseWorkflowRunner):
    """Minimal concrete subclass for testing."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("framework", "test")
        super().__init__(kwargs.pop("name", "test_agent"), **kwargs)

    def _setup_telemetry(self) -> None:
        pass

    def _setup_serve_defaults(self) -> None:
        pass

    async def _serve_run(
        self,
        request: dict,
        session_id: str,  # type: ignore[type-arg]
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "workflow_completed", "workflow_id": "test"}

    def _register_workflow_components(self) -> None:
        pass


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestBaseWorkflowRunnerLifecycle(TestCase):
    """Tests for start/shutdown lifecycle."""

    def test_start(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()

        mock_runtime_cls.return_value.start.assert_called_once()
        assert_client_built(mock_client_cls)
        self.assertTrue(runner.is_running)

    def test_require_user_reaches_the_interceptor(
        self, mock_runtime_cls, mock_client_cls
    ):
        ConcreteRunner(require_user=True).start()

        assert_client_built(mock_client_cls, require_user=True)

    def test_require_user_setter_before_start(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.require_user = True
        runner.start()

        self.assertTrue(runner.require_user)
        assert_client_built(mock_client_cls, require_user=True)

    def test_dapr_without_interceptors_starts_without_require_user(
        self, mock_runtime_cls, mock_client_cls
    ):
        mock_client_cls.__signature__ = _OLD_CLIENT_SIGNATURE
        runner = ConcreteRunner()
        runner.start()

        self.assertTrue(runner.is_running)
        self.assertNotIn("interceptors", mock_client_cls.call_args.kwargs)

    def test_dapr_without_interceptors_refuses_require_user(
        self, mock_runtime_cls, mock_client_cls
    ):
        mock_client_cls.__signature__ = _OLD_CLIENT_SIGNATURE
        runner = ConcreteRunner(require_user=True)

        with self.assertRaisesRegex(RuntimeError, "interceptors"):
            runner.start()
        mock_runtime_cls.return_value.start.assert_not_called()
        self.assertFalse(runner.is_running)

    def test_require_user_setter_after_start_is_refused(
        self, mock_runtime_cls, mock_client_cls
    ):
        runner = ConcreteRunner()
        runner.start()

        with self.assertRaises(RuntimeError):
            runner.require_user = True

    def test_start_idempotent(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()
        runner.start()

        mock_runtime_cls.return_value.start.assert_called_once()

    def test_shutdown(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()
        runner.shutdown()

        mock_runtime_cls.return_value.shutdown.assert_called_once()
        self.assertFalse(runner.is_running)

    def test_shutdown_when_not_started(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.shutdown()  # Should not error

        mock_runtime_cls.return_value.shutdown.assert_not_called()

    def test_shutdown_closes_state_store(self, mock_runtime_cls, mock_client_cls):
        mock_store = mock.MagicMock()
        runner = ConcreteRunner(state_store=mock_store)
        runner.start()
        runner.shutdown()

        mock_store.close.assert_called_once()


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestWorkflowManagement(TestCase):
    """Tests for workflow status/terminate/purge."""

    def test_get_workflow_status(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()

        mock_state = mock.MagicMock()
        mock_state.runtime_status = "COMPLETED"
        mock_state.serialized_custom_status = None
        mock_state.created_at = None
        mock_state.last_updated_at = None
        mock_client_cls.return_value.get_workflow_state.return_value = mock_state

        status = runner.get_workflow_status("wf-1")
        self.assertIsNotNone(status)
        self.assertEqual(status["workflow_id"], "wf-1")
        self.assertEqual(status["status"], "COMPLETED")

    def test_get_workflow_status_not_found(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()

        mock_client_cls.return_value.get_workflow_state.return_value = None
        status = runner.get_workflow_status("wf-missing")
        self.assertIsNone(status)

    def test_get_workflow_status_not_started(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        with self.assertRaises(RuntimeError):
            runner.get_workflow_status("wf-1")

    def test_terminate_workflow(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()
        runner.terminate_workflow("wf-1")

        mock_client_cls.return_value.terminate_workflow.assert_called_once_with(
            instance_id="wf-1"
        )

    def test_terminate_not_started(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        with self.assertRaises(RuntimeError):
            runner.terminate_workflow("wf-1")

    def test_purge_workflow(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()
        runner.purge_workflow("wf-1")

        mock_client_cls.return_value.purge_workflow.assert_called_once_with(
            instance_id="wf-1"
        )

    def test_purge_not_started(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        with self.assertRaises(RuntimeError):
            runner.purge_workflow("wf-1")


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestPollWorkflow(TestCase):
    """Tests for the shared polling loop."""

    def _run_async(self, coro):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    def test_poll_completed(self, mock_runtime_cls, mock_client_cls):
        from dapr.ext.workflow import WorkflowStatus

        runner = ConcreteRunner()
        runner.start()

        mock_state = mock.MagicMock()
        mock_state.runtime_status = WorkflowStatus.COMPLETED
        mock_state.serialized_custom_status = None
        mock_state.serialized_output = '{"result": "done"}'
        mock_client_cls.return_value.get_workflow_state.return_value = mock_state

        async def _collect():
            events = []
            async for event in runner._poll_workflow(
                "wf-1", "sess-1", poll_interval=0.01
            ):
                events.append(event)
            return events

        events = self._run_async(_collect())
        types = [e["type"] for e in events]
        self.assertIn("workflow_status_changed", types)
        self.assertIn("workflow_completed", types)

    def test_poll_failed(self, mock_runtime_cls, mock_client_cls):
        from dapr.ext.workflow import WorkflowStatus

        runner = ConcreteRunner()
        runner.start()

        mock_fd = mock.MagicMock()
        mock_fd.message = "some error"
        mock_fd.error_type = "RuntimeError"
        mock_fd.stack_trace = None

        mock_state = mock.MagicMock()
        mock_state.runtime_status = WorkflowStatus.FAILED
        mock_state.serialized_custom_status = None
        mock_state.failure_details = mock_fd
        mock_client_cls.return_value.get_workflow_state.return_value = mock_state

        async def _collect():
            events = []
            async for event in runner._poll_workflow(
                "wf-1", "sess-1", poll_interval=0.01
            ):
                events.append(event)
            return events

        events = self._run_async(_collect())
        failed_events = [e for e in events if e["type"] == "workflow_failed"]
        self.assertEqual(len(failed_events), 1)
        self.assertEqual(failed_events[0]["error"]["message"], "some error")

    def test_poll_terminated(self, mock_runtime_cls, mock_client_cls):
        from dapr.ext.workflow import WorkflowStatus

        runner = ConcreteRunner()
        runner.start()

        mock_state = mock.MagicMock()
        mock_state.runtime_status = WorkflowStatus.TERMINATED
        mock_state.serialized_custom_status = None
        mock_client_cls.return_value.get_workflow_state.return_value = mock_state

        async def _collect():
            events = []
            async for event in runner._poll_workflow(
                "wf-1", "sess-1", poll_interval=0.01
            ):
                events.append(event)
            return events

        events = self._run_async(_collect())
        types = [e["type"] for e in events]
        self.assertIn("workflow_terminated", types)

    def test_poll_state_not_found(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        runner.start()

        mock_client_cls.return_value.get_workflow_state.return_value = None

        async def _collect():
            events = []
            async for event in runner._poll_workflow(
                "wf-1", "sess-1", poll_interval=0.01
            ):
                events.append(event)
            return events

        events = self._run_async(_collect())
        self.assertEqual(events[0]["type"], "workflow_error")


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestRunSync(TestCase):
    """Tests for _run_sync helper."""

    def test_run_sync(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()

        async def _coro():
            return 42

        result = runner._run_sync(_coro())
        self.assertEqual(result, 42)

    def test_run_sync_timeout(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()

        async def _slow():
            await asyncio.sleep(10)
            return 42

        with self.assertRaises(asyncio.TimeoutError):
            runner._run_sync(_slow(), timeout=0.01)


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestConstructor(TestCase):
    """Tests for constructor arguments."""

    def test_default_args(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner()
        self.assertIsNone(runner._host)
        self.assertIsNone(runner._port)
        self.assertEqual(runner._max_iterations, 25)
        self.assertIsNone(runner._state_store)
        self.assertFalse(runner.is_running)

    def test_custom_args(self, mock_runtime_cls, mock_client_cls):
        mock_store = mock.MagicMock()
        runner = ConcreteRunner(
            host="localhost",
            port="50001",
            max_iterations=50,
            state_store=mock_store,
        )
        self.assertEqual(runner._host, "localhost")
        self.assertEqual(runner._port, "50001")
        self.assertEqual(runner._max_iterations, 50)
        self.assertIs(runner._state_store, mock_store)

    def test_workflow_runtime_created_with_host_port(
        self, mock_runtime_cls, mock_client_cls
    ):
        ConcreteRunner(host="myhost", port="12345")
        mock_runtime_cls.assert_called_once_with(host="myhost", port="12345")


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestWorkflowNameProperty(TestCase):
    """workflow_name must delegate to build_workflow_name (single source of truth)."""

    def test_delegates_to_builder(self, mock_runtime_cls, mock_client_cls):
        runner = ConcreteRunner(name="catering-coordinator", framework="LangGraph")
        self.assertEqual(
            runner.workflow_name,
            build_workflow_name("LangGraph", "catering-coordinator"),
        )
        self.assertEqual(
            runner.workflow_name, "dapr.langgraph.CateringCoordinator.workflow"
        )


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestBaseWorkflowRunnerUsageReporting(TestCase):
    """Constructing a runner reports one anonymous usage event."""

    def test_reports_usage_for_the_diagrid_package(
        self, mock_runtime_cls, mock_client_cls
    ):
        with mock.patch("diagrid.agent.core.workflow.runner.report_usage") as report:
            ConcreteRunner()

        report.assert_called_once_with(
            "diagrid", kind="agent", framework="test", framework_version=None
        )


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestAgentWorkerEnv(TestCase):
    """``AGENT_WORKER`` decides whether the process starts the workflow runtime."""

    def test_is_worker_by_value(self, mock_runtime_cls, mock_client_cls):
        cases = {
            "false": False,
            "0": False,
            " False ": False,
            "FALSE": False,
            "true": True,
            "1": True,
            "": True,
            "no": True,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                with mock.patch.dict("os.environ", {"AGENT_WORKER": value}):
                    self.assertIs(ConcreteRunner().is_worker, expected)

    def test_is_worker_when_unset(self, mock_runtime_cls, mock_client_cls):
        with mock.patch.dict("os.environ", clear=True):
            self.assertTrue(ConcreteRunner().is_worker)

    def test_not_worker_starts_only_the_client(self, mock_runtime_cls, mock_client_cls):
        with mock.patch.dict("os.environ", {"AGENT_WORKER": "false"}):
            runner = ConcreteRunner()
        runner.start()

        mock_runtime_cls.return_value.start.assert_not_called()
        assert_client_built(mock_client_cls)
        self.assertTrue(runner.is_running)

    def test_not_worker_shutdown_skips_the_runtime(
        self, mock_runtime_cls, mock_client_cls
    ):
        mock_store = mock.MagicMock()
        with mock.patch.dict("os.environ", {"AGENT_WORKER": "0"}):
            runner = ConcreteRunner(state_store=mock_store)
        runner.start()
        runner.shutdown()

        mock_runtime_cls.return_value.shutdown.assert_not_called()
        mock_store.close.assert_called_once()
        self.assertFalse(runner.is_running)


class TestFrameworkVersion(TestCase):
    """The ``framework_version`` dimension comes from the installed distribution."""

    def test_known_framework_reports_the_installed_distribution(self):
        from importlib import metadata

        from diagrid.agent.core.workflow.runner import _framework_version

        self.assertEqual(_framework_version("LangGraph"), metadata.version("langgraph"))

    def test_unknown_framework_is_none(self):
        from diagrid.agent.core.workflow.runner import _framework_version

        self.assertIsNone(_framework_version("test"))

    def test_missing_distribution_is_none(self):
        from importlib import metadata

        from diagrid.agent.core.workflow.runner import _framework_version

        with mock.patch(
            "diagrid.agent.core.workflow.runner.metadata.version",
            side_effect=metadata.PackageNotFoundError("crewai"),
        ):
            self.assertIsNone(_framework_version("CrewAI"))
