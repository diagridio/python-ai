# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tests for DaprWorkflowToolExecutor."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from diagrid.agent.strands.executor import DaprWorkflowToolExecutor


class TestDaprWorkflowToolExecutor:
    """Tests for the DaprWorkflowToolExecutor class."""

    def test_init_defaults(self):
        """Test default initialization."""
        executor = DaprWorkflowToolExecutor()

        assert executor.activity_prefix == "strands_tool_"
        assert executor.concurrent is True
        assert executor.workflow_context_var is None
        assert executor._workflow_context is None

    def test_init_custom_settings(self):
        """Test initialization with custom settings."""
        executor = DaprWorkflowToolExecutor(
            activity_prefix="custom_",
            concurrent=False,
            workflow_context_var="my_ctx",
        )

        assert executor.activity_prefix == "custom_"
        assert executor.concurrent is False
        assert executor.workflow_context_var == "my_ctx"

    def test_set_workflow_context(self):
        """Test setting workflow context."""
        executor = DaprWorkflowToolExecutor()
        mock_ctx = MagicMock()

        executor.set_workflow_context(mock_ctx)

        assert executor._workflow_context is mock_ctx
        assert executor.is_workflow_mode is True

    def test_clear_workflow_context(self):
        """Test clearing workflow context."""
        executor = DaprWorkflowToolExecutor()
        executor.set_workflow_context(MagicMock())

        executor.clear_workflow_context()

        assert executor._workflow_context is None
        assert executor.is_workflow_mode is False

    def test_is_workflow_mode(self):
        """Test workflow mode detection."""
        executor = DaprWorkflowToolExecutor()

        # Initially not in workflow mode
        assert executor.is_workflow_mode is False

        # After setting context
        executor.set_workflow_context(MagicMock())
        assert executor.is_workflow_mode is True

        # After clearing context
        executor.clear_workflow_context()
        assert executor.is_workflow_mode is False

    def test_get_activity_name(self):
        """Test activity name generation."""
        executor = DaprWorkflowToolExecutor(activity_prefix="test_")

        assert executor._get_activity_name("search") == "test_search"
        assert executor._get_activity_name("calculate") == "test_calculate"
        assert executor._get_activity_name("get_weather") == "test_get_weather"

    def test_get_activity_name_default_prefix(self):
        """Test activity name with default prefix."""
        executor = DaprWorkflowToolExecutor()

        assert executor._get_activity_name("my_tool") == "strands_tool_my_tool"


def _make_mock_agent():
    """Create a mock agent."""
    agent = MagicMock()
    agent.tool_registry = MagicMock()
    agent.tool_registry.registry = {}
    agent.tool_registry.dynamic_tools = {}
    agent.tool_registry.get_all_tool_specs = MagicMock(return_value=[])
    agent.messages = []
    agent.system_prompt = "Test prompt"
    agent.model = MagicMock()
    agent.hooks = MagicMock()
    agent.hooks.invoke_callbacks_async = AsyncMock(return_value=(MagicMock(), []))
    agent.event_loop_metrics = MagicMock()
    agent.trace_attributes = {}
    return agent


def _make_mock_tool_use():
    """Create a mock tool use."""
    return {
        "name": "test_tool",
        "toolUseId": "test-123",
        "input": {"arg": "value"},
    }


async def _async_generator(items):
    """Create an async generator from a list."""
    for item in items:
        yield item


async def _collect_execute(executor, agent, tool_uses, tool_results):
    """Run executor._execute and collect events."""
    events = []
    async for event in executor._execute(
        agent=agent,
        tool_uses=tool_uses,
        tool_results=tool_results,
        cycle_trace=MagicMock(),
        cycle_span=MagicMock(),
        invocation_state={},
    ):
        events.append(event)
    return events


class TestDaprWorkflowToolExecutorAsync:
    """Async tests for DaprWorkflowToolExecutor."""

    def test_execute_direct_mode(self):
        """Test execution in direct mode (no workflow context)."""

        async def _run():
            executor = DaprWorkflowToolExecutor()
            mock_agent = _make_mock_agent()
            mock_tool_use = _make_mock_tool_use()

            with patch.object(
                DaprWorkflowToolExecutor,
                "_execute_direct",
            ) as mock_execute_direct:
                mock_execute_direct.return_value = _async_generator([])

                tool_results = []
                await _collect_execute(
                    executor, mock_agent, [mock_tool_use], tool_results
                )

                mock_execute_direct.assert_called_once()

        asyncio.run(_run())

    def test_execute_workflow_mode_activity_call(self):
        """Test that workflow mode calls activities."""

        async def _run():
            executor = DaprWorkflowToolExecutor()
            mock_agent = _make_mock_agent()
            mock_tool_use = _make_mock_tool_use()

            mock_ctx = MagicMock()
            mock_ctx.call_activity = AsyncMock(
                return_value={"status": "success", "content": [{"text": "result"}]}
            )
            executor.set_workflow_context(mock_ctx)

            tool_results = []
            await _collect_execute(executor, mock_agent, [mock_tool_use], tool_results)

            mock_ctx.call_activity.assert_called_once()
            call_args = mock_ctx.call_activity.call_args

            assert call_args[0][0] == "strands_tool_test_tool"

            activity_input = call_args[1]["input"]
            assert activity_input["tool_name"] == "test_tool"
            assert activity_input["tool_use"]["name"] == "test_tool"

        asyncio.run(_run())

    def test_execute_workflow_mode_activity_error(self):
        """Test error handling when activity fails."""

        async def _run():
            executor = DaprWorkflowToolExecutor()
            mock_agent = _make_mock_agent()
            mock_tool_use = _make_mock_tool_use()

            mock_ctx = MagicMock()
            mock_ctx.call_activity = AsyncMock(side_effect=Exception("Activity failed"))
            executor.set_workflow_context(mock_ctx)

            tool_results = []
            events = await _collect_execute(
                executor, mock_agent, [mock_tool_use], tool_results
            )

            assert len(events) == 1
            assert len(tool_results) == 1
            assert tool_results[0]["status"] == "error"
            assert "Activity failed" in tool_results[0]["content"][0]["text"]

        asyncio.run(_run())


class TestExecutorIntegration:
    """Integration tests for the executor."""

    def test_concurrent_mode_multiple_tools(self):
        """Test concurrent execution of multiple tools."""

        async def _run():
            executor = DaprWorkflowToolExecutor(concurrent=True)

            activity_calls = []

            async def mock_call_activity(name, input, propagation=None):
                activity_calls.append(name)
                await asyncio.sleep(0.01)
                return {
                    "status": "success",
                    "content": [{"text": f"result from {name}"}],
                }

            mock_ctx = MagicMock()
            mock_ctx.call_activity = mock_call_activity
            executor.set_workflow_context(mock_ctx)

            mock_agent = MagicMock()
            mock_agent.tool_registry = MagicMock()
            mock_agent.tool_registry.registry = {}
            mock_agent.tool_registry.dynamic_tools = {}

            tool_uses = [
                {"name": "tool1", "toolUseId": "1", "input": {}},
                {"name": "tool2", "toolUseId": "2", "input": {}},
                {"name": "tool3", "toolUseId": "3", "input": {}},
            ]

            tool_results = []
            await _collect_execute(executor, mock_agent, tool_uses, tool_results)

            assert len(activity_calls) == 3
            assert "strands_tool_tool1" in activity_calls
            assert "strands_tool_tool2" in activity_calls
            assert "strands_tool_tool3" in activity_calls

        asyncio.run(_run())

    def test_sequential_mode_multiple_tools(self):
        """Test sequential execution of multiple tools."""

        async def _run():
            executor = DaprWorkflowToolExecutor(concurrent=False)

            call_order = []

            async def mock_call_activity(name, input, propagation=None):
                call_order.append(name)
                return {"status": "success", "content": [{"text": "ok"}]}

            mock_ctx = MagicMock()
            mock_ctx.call_activity = mock_call_activity
            executor.set_workflow_context(mock_ctx)

            mock_agent = MagicMock()
            mock_agent.tool_registry = MagicMock()
            mock_agent.tool_registry.registry = {}
            mock_agent.tool_registry.dynamic_tools = {}

            tool_uses = [
                {"name": "first", "toolUseId": "1", "input": {}},
                {"name": "second", "toolUseId": "2", "input": {}},
            ]

            tool_results = []
            await _collect_execute(executor, mock_agent, tool_uses, tool_results)

            assert call_order == ["strands_tool_first", "strands_tool_second"]

        asyncio.run(_run())


def _recording_stream(calls):
    """Build a stand-in for ToolExecutor._stream_with_trace that records kwargs."""

    async def _stream(*args, **kwargs):
        calls.append(kwargs)
        return
        yield  # pragma: no cover - makes this an async generator

    return _stream


async def _collect_with_context(executor, tool_uses, **extra):
    """Run executor._execute in direct mode, passing any extra kwargs."""
    async for _ in executor._execute(
        agent=_make_mock_agent(),
        tool_uses=tool_uses,
        tool_results=[],
        cycle_trace=MagicMock(),
        cycle_span=MagicMock(),
        invocation_state={},
        **extra,
    ):
        pass


class TestInvocationContextForwarding:
    """invocation_context (strands >= 1.64) reaches the underlying executor."""

    def _run_direct(self, tool_uses, concurrent, **extra):
        calls: list[dict] = []

        async def _run():
            executor = DaprWorkflowToolExecutor(concurrent=concurrent)
            with patch(
                "diagrid.agent.strands.executor.ToolExecutor._stream_with_trace",
                _recording_stream(calls),
            ):
                await _collect_with_context(executor, tool_uses, **extra)

        asyncio.run(_run())
        return calls

    def test_forwarded_when_supplied_single_tool(self):
        ctx = object()
        calls = self._run_direct(
            [_make_mock_tool_use()], concurrent=False, invocation_context=ctx
        )

        assert len(calls) == 1
        assert calls[0]["invocation_context"] is ctx

    def test_forwarded_when_supplied_concurrent_tools(self):
        ctx = object()
        tool_uses = [
            {"name": "a", "toolUseId": "1", "input": {}},
            {"name": "b", "toolUseId": "2", "input": {}},
        ]
        calls = self._run_direct(tool_uses, concurrent=True, invocation_context=ctx)

        assert len(calls) == 2
        assert all(c["invocation_context"] is ctx for c in calls)

    def test_forwarded_when_supplied_sequential_tools(self):
        ctx = object()
        tool_uses = [
            {"name": "a", "toolUseId": "1", "input": {}},
            {"name": "b", "toolUseId": "2", "input": {}},
        ]
        calls = self._run_direct(tool_uses, concurrent=False, invocation_context=ctx)

        assert len(calls) == 2
        assert all(c["invocation_context"] is ctx for c in calls)

    def test_not_forwarded_when_none(self):
        """Older strands never passes the argument, so none may be forwarded."""
        calls = self._run_direct([_make_mock_tool_use()], concurrent=False)

        assert len(calls) == 1
        assert "invocation_context" not in calls[0]

    def test_not_forwarded_when_none_concurrent(self):
        tool_uses = [
            {"name": "a", "toolUseId": "1", "input": {}},
            {"name": "b", "toolUseId": "2", "input": {}},
        ]
        calls = self._run_direct(tool_uses, concurrent=True)

        assert len(calls) == 2
        assert all("invocation_context" not in c for c in calls)
