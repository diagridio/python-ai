# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tests for workflow functions."""

import os
import unittest
from unittest import mock

from langsmith.run_helpers import get_current_run_tree
from langsmith.run_trees import RunTree

from diagrid.agent.langgraph.models import (
    ChannelState,
    ExecuteNodeInput,
    ExecuteNodeOutput,
    EvaluateConditionInput,
    EvaluateConditionOutput,
    NodeWrite,
)
from diagrid.agent.langgraph.workflow import (
    register_node,
    register_condition,
    register_channel_reducer,
    get_registered_node,
    get_registered_condition,
    get_channel_reducer,
    clear_registries,
    _reconstruct_state,
    _result_to_writes,
    _serialize_value,
    _apply_write,
    execute_node_activity,
    make_node_activity,
    node_activity_name,
    evaluate_condition_activity,
)
from langgraph.types import Send


class _AsyncOnlyRunnable:
    """Like a RunnableCallable built from an ``async def``: no sync ``func``,
    and ``invoke()`` refuses to run it."""

    func = None

    def __init__(self, result):
        self._result = result

    async def afunc(self, state):
        return self._result

    def invoke(self, state, config=None):
        raise TypeError("No synchronous function provided")

    async def ainvoke(self, state, config=None):
        return self._result


class _FakeActivityCtx:
    """Minimal stand-in for WorkflowActivityContext with real attribute values.

    ``mock.Mock`` works for the legacy tests but produces repr strings; these
    runtime-injection tests need concrete ``workflow_id`` / ``task_id`` values
    to assert on.
    """

    def __init__(self, workflow_id: str = "wf-123", task_id: int = 7):
        self.workflow_id = workflow_id
        self.task_id = task_id

    def get_propagated_history(self):
        return None


def _mock_ctx() -> mock.Mock:
    """A ``mock.Mock`` activity context with no propagated history."""
    return mock.Mock(**{"get_propagated_history.return_value": None})


class _RuntimeCapturingNode:
    """A RunnableCallable-like node that records the injected runtime/config.

    ``execute_node_activity`` calls ``.invoke(state, config=...)`` on objects
    that expose ``invoke``; this fake captures what it was handed.
    """

    def __init__(self, result=None):
        self.captured_runtime = None
        self.captured_config = None
        self._result = result if result is not None else {"result": "ok"}

    def invoke(self, state, config=None):
        self.captured_config = config or {}
        configurable = self.captured_config.get("configurable", {})
        self.captured_runtime = configurable.get("__pregel_runtime")
        return self._result


class TestRegistries(unittest.TestCase):
    """Tests for registry functions."""

    def setUp(self):
        clear_registries()

    def tearDown(self):
        clear_registries()

    def test_register_node(self):
        def my_node(state):
            return {"value": 1}

        register_node("my_node", my_node)
        retrieved = get_registered_node("my_node")

        self.assertEqual(retrieved, my_node)

    def test_get_unregistered_node(self):
        result = get_registered_node("nonexistent")
        self.assertIsNone(result)

    def test_register_condition(self):
        def my_condition(state):
            return "next_node"

        register_condition("my_cond", my_condition)
        retrieved = get_registered_condition("my_cond")

        self.assertEqual(retrieved, my_condition)

    def test_register_channel_reducer(self):
        def my_reducer(a, b):
            return a + b

        register_channel_reducer("messages", my_reducer)
        retrieved = get_channel_reducer("messages")

        self.assertEqual(retrieved, my_reducer)

    def test_clear_registries(self):
        register_node("test", lambda x: x)
        register_condition("test", lambda x: "a")
        register_channel_reducer("test", lambda a, b: a)

        clear_registries()

        self.assertIsNone(get_registered_node("test"))
        self.assertIsNone(get_registered_condition("test"))
        self.assertIsNone(get_channel_reducer("test"))


class TestReconstructState(unittest.TestCase):
    """Tests for _reconstruct_state."""

    def test_simple_values(self):
        channel_state = ChannelState(
            values={"messages": ["hello"], "count": 5},
            versions={"messages": 1, "count": 1},
        )
        state = _reconstruct_state(channel_state)

        self.assertEqual(state["messages"], ["hello"])
        self.assertEqual(state["count"], 5)

    def test_empty_state(self):
        channel_state = ChannelState()
        state = _reconstruct_state(channel_state)

        self.assertEqual(state, {})


class TestResultToWrites(unittest.TestCase):
    """Tests for _result_to_writes."""

    def test_dict_result(self):
        result = {"messages": ["updated"], "count": 10}
        writes = _result_to_writes(result)

        self.assertEqual(len(writes), 2)
        channel_names = [w.channel for w in writes]
        self.assertIn("messages", channel_names)
        self.assertIn("count", channel_names)

    def test_none_result(self):
        writes = _result_to_writes(None)
        self.assertEqual(len(writes), 0)

    def test_non_dict_result(self):
        result = "just a string"
        writes = _result_to_writes(result)

        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0].channel, "__result__")


class TestSerializeValue(unittest.TestCase):
    """Tests for _serialize_value."""

    def test_primitives(self):
        self.assertIsNone(_serialize_value(None))
        self.assertEqual(_serialize_value("hello"), "hello")
        self.assertEqual(_serialize_value(42), 42)
        self.assertEqual(_serialize_value(3.14), 3.14)
        self.assertEqual(_serialize_value(True), True)

    def test_list(self):
        result = _serialize_value([1, "two", 3.0])
        self.assertEqual(result, [1, "two", 3.0])

    def test_dict(self):
        result = _serialize_value({"a": 1, "b": "two"})
        self.assertEqual(result, {"a": 1, "b": "two"})

    def test_nested(self):
        result = _serialize_value(
            {
                "list": [1, 2, {"nested": True}],
                "dict": {"inner": [1, 2]},
            }
        )
        self.assertEqual(result["list"][2]["nested"], True)


class TestApplyWrite(unittest.TestCase):
    """Tests for _apply_write."""

    def setUp(self):
        clear_registries()

    def tearDown(self):
        clear_registries()

    def test_simple_write(self):
        channel_state = ChannelState(
            values={},
            versions={},
        )
        _apply_write(channel_state, "messages", ["hello"])

        self.assertEqual(channel_state.values["messages"], ["hello"])
        self.assertEqual(channel_state.versions["messages"], 1)

    def test_overwrite(self):
        channel_state = ChannelState(
            values={"count": 5},
            versions={"count": 1},
        )
        _apply_write(channel_state, "count", 10)

        self.assertEqual(channel_state.values["count"], 10)
        self.assertEqual(channel_state.versions["count"], 2)

    def test_with_reducer(self):
        def list_reducer(a, b):
            return a + b

        register_channel_reducer("messages", list_reducer)

        channel_state = ChannelState(
            values={"messages": ["hello"]},
            versions={"messages": 1},
        )
        _apply_write(channel_state, "messages", [" world"])

        self.assertEqual(channel_state.values["messages"], ["hello", " world"])


class TestExecuteNodeActivity(unittest.TestCase):
    """Tests for execute_node_activity."""

    def setUp(self):
        clear_registries()

    def tearDown(self):
        clear_registries()

    def test_node_not_found(self):
        ctx = _mock_ctx()
        input_data = ExecuteNodeInput(
            node_name="nonexistent",
            channel_state=ChannelState(),
        ).to_dict()

        result = execute_node_activity(ctx, input_data)
        output = ExecuteNodeOutput.from_dict(result)

        self.assertEqual(output.node_name, "nonexistent")
        self.assertIsNotNone(output.error)
        self.assertIn("not found", output.error)

    def test_successful_execution(self):
        def my_node(state):
            return {"result": state.get("input", 0) + 1}

        register_node("my_node", my_node)

        ctx = _mock_ctx()
        input_data = ExecuteNodeInput(
            node_name="my_node",
            channel_state=ChannelState(values={"input": 5}),
        ).to_dict()

        result = execute_node_activity(ctx, input_data)
        output = ExecuteNodeOutput.from_dict(result)

        self.assertEqual(output.node_name, "my_node")
        self.assertIsNone(output.error)
        self.assertEqual(len(output.writes), 1)
        self.assertEqual(output.writes[0].channel, "result")
        self.assertEqual(output.writes[0].value, 6)

    def test_node_error(self):
        def failing_node(state):
            raise ValueError("Test error")

        register_node("failing", failing_node)

        ctx = _mock_ctx()
        input_data = ExecuteNodeInput(
            node_name="failing",
            channel_state=ChannelState(),
        ).to_dict()

        # Errors now propagate so Dapr's retry policy can handle them
        with self.assertRaises(ValueError) as cm:
            execute_node_activity(ctx, input_data)
        self.assertIn("Test error", str(cm.exception))

    def test_async_only_runnable_node(self):
        register_node("async_node", _AsyncOnlyRunnable({"result": "from async"}))

        input_data = ExecuteNodeInput(
            node_name="async_node",
            channel_state=ChannelState(),
        ).to_dict()
        output = ExecuteNodeOutput.from_dict(
            execute_node_activity(_FakeActivityCtx(), input_data)
        )

        self.assertIsNone(output.error)
        self.assertEqual(output.writes[0].channel, "result")
        self.assertEqual(output.writes[0].value, "from async")


class TestEvaluateConditionActivity(unittest.TestCase):
    """Tests for evaluate_condition_activity."""

    def setUp(self):
        clear_registries()

    def tearDown(self):
        clear_registries()

    def test_condition_not_found(self):
        ctx = _mock_ctx()
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="nonexistent",
            channel_state=ChannelState(),
        ).to_dict()

        result = evaluate_condition_activity(ctx, input_data)
        output = EvaluateConditionOutput.from_dict(result)

        self.assertIsNotNone(output.error)
        self.assertIn("not found", output.error)

    def test_condition_returns_string(self):
        def my_condition(state):
            return "next_node"

        register_condition("my_cond", my_condition)

        ctx = _mock_ctx()
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="my_cond",
            channel_state=ChannelState(),
        ).to_dict()

        result = evaluate_condition_activity(ctx, input_data)
        output = EvaluateConditionOutput.from_dict(result)

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["next_node"])

    def test_condition_returns_list(self):
        def my_condition(state):
            return ["node_b", "node_c"]

        register_condition("multi_cond", my_condition)

        ctx = _mock_ctx()
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="multi_cond",
            channel_state=ChannelState(),
        ).to_dict()

        result = evaluate_condition_activity(ctx, input_data)
        output = EvaluateConditionOutput.from_dict(result)

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["node_b", "node_c"])

    def test_condition_based_on_state(self):
        def routing_condition(state):
            if state.get("count", 0) > 5:
                return "high_path"
            return "low_path"

        register_condition("router", routing_condition)

        ctx = _mock_ctx()

        # Test low path
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="router",
            channel_state=ChannelState(values={"count": 3}),
        ).to_dict()

        result = evaluate_condition_activity(ctx, input_data)
        output = EvaluateConditionOutput.from_dict(result)
        self.assertEqual(output.next_nodes, ["low_path"])

        # Test high path
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="router",
            channel_state=ChannelState(values={"count": 10}),
        ).to_dict()

        result = evaluate_condition_activity(ctx, input_data)
        output = EvaluateConditionOutput.from_dict(result)
        self.assertEqual(output.next_nodes, ["high_path"])

    def test_condition_runnable_receives_runtime(self):
        """A Runnable condition gets a populated Runtime injected via config."""

        class _RuntimeCapturingCondition:
            def __init__(self):
                self.captured_runtime = None

            def invoke(self, state, config=None):
                configurable = (config or {}).get("configurable", {})
                self.captured_runtime = configurable.get("__pregel_runtime")
                return "next_node"

        cond = _RuntimeCapturingCondition()
        register_condition("runnable_cond", cond)

        ctx = _FakeActivityCtx(workflow_id="wf-c")
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="runnable_cond",
            channel_state=ChannelState(),
            config={"thread_id": "thread-c"},
        ).to_dict()

        result = evaluate_condition_activity(ctx, input_data)
        output = EvaluateConditionOutput.from_dict(result)

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["next_node"])
        self.assertIsNotNone(cond.captured_runtime)
        self.assertIsNotNone(cond.captured_runtime.execution_info)
        self.assertEqual(cond.captured_runtime.execution_info.thread_id, "thread-c")

    def _evaluate(self, condition, path_map=None):
        register_condition("cond", condition)
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="cond",
            channel_state=ChannelState(),
            path_map=path_map,
        ).to_dict()
        return EvaluateConditionOutput.from_dict(
            evaluate_condition_activity(_mock_ctx(), input_data)
        )

    def test_path_map_maps_label_to_node(self):
        output = self._evaluate(lambda state: "continue", {"continue": "tools"})

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["tools"])

    def test_path_map_maps_each_label_in_list(self):
        output = self._evaluate(
            lambda state: ["left", "right"], {"left": "node_b", "right": "node_c"}
        )

        self.assertEqual(output.next_nodes, ["node_b", "node_c"])

    def test_label_missing_from_path_map_is_an_error(self):
        output = self._evaluate(lambda state: "stop", {"continue": "tools"})

        self.assertEqual(output.next_nodes, [])
        self.assertIn("returned 'stop', which is not in its path_map", output.error)

    def test_send_bypasses_path_map(self):
        output = self._evaluate(
            lambda state: [Send("worker", {"item": 1})], {"continue": "tools"}
        )

        self.assertIsNone(output.error)
        # a Send is a task of its own, not a node name
        self.assertEqual(output.next_nodes, [])
        self.assertEqual([s["node"] for s in output.sends], ["worker"])

    def test_async_only_runnable_condition(self):
        output = self._evaluate(_AsyncOnlyRunnable("next_node"))

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["next_node"])


class TestEvaluateConditionLangSmithParent(unittest.TestCase):
    """A traced condition must nest under the workflow's "LangGraph" trace,
    not land in LangSmith as a top-level trace of its own."""

    ROOT_RUN_ID = "00000000-0000-4000-8000-000000000001"

    def setUp(self):
        clear_registries()

    def tearDown(self):
        clear_registries()

    def _evaluate_traced(self, config):
        # A private LangGraph module; importing it here keeps a move from
        # breaking every test in this file.
        from langgraph._internal._runnable import RunnableCallable

        seen = {}

        def route(state):
            run = get_current_run_tree()
            seen["trace_id"] = str(run.trace_id) if run else None
            seen["parent_run_id"] = str(run.parent_run_id) if run else None
            return "next_node"

        # add_conditional_edges wraps every path in a RunnableCallable, which
        # traces itself when LANGSMITH_TRACING is on.
        register_condition("cond", RunnableCallable(route))
        input_data = EvaluateConditionInput(
            source_node="node_a",
            condition_name="cond",
            channel_state=ChannelState(),
            config=config,
        ).to_dict()
        env = {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-not-a-key"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(RunTree, "post"),
            mock.patch.object(RunTree, "patch"),
        ):
            output = EvaluateConditionOutput.from_dict(
                evaluate_condition_activity(_mock_ctx(), input_data)
            )
        return output, seen

    def test_condition_nests_under_parent_trace(self):
        output, seen = self._evaluate_traced(
            {
                "langsmith_dotted_order": f"20261016T000000000000Z{self.ROOT_RUN_ID}",
                "langsmith_run_id": self.ROOT_RUN_ID,
            }
        )

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["next_node"])
        self.assertEqual(seen["trace_id"], self.ROOT_RUN_ID)
        self.assertEqual(seen["parent_run_id"], self.ROOT_RUN_ID)

    def test_condition_without_parent_trace_still_evaluates(self):
        output, _ = self._evaluate_traced({})

        self.assertIsNone(output.error)
        self.assertEqual(output.next_nodes, ["next_node"])


class TestExecuteNodeRuntimeInjection(unittest.TestCase):
    """execute_node_activity must inject a Runtime carrying the thread_id."""

    def setUp(self):
        clear_registries()

    def tearDown(self):
        clear_registries()

    def _run(self, *, config=None, thread_id=None, ctx=None, node_name="rnode"):
        node = _RuntimeCapturingNode()
        register_node(node_name, node)
        ctx = ctx or _FakeActivityCtx()
        input_data = ExecuteNodeInput(
            node_name=node_name,
            channel_state=ChannelState(values={"input": 1}),
            config=config,
            thread_id=thread_id,
        ).to_dict()
        execute_node_activity(ctx, input_data)
        return node

    def test_runtime_injected_with_execution_info(self):
        node = self._run(
            config={"thread_id": "thread-abc"},
            ctx=_FakeActivityCtx(workflow_id="wf-123", task_id=7),
        )
        rt = node.captured_runtime
        self.assertIsNotNone(rt)
        self.assertIsNotNone(rt.execution_info)
        self.assertEqual(rt.execution_info.thread_id, "thread-abc")
        self.assertEqual(rt.execution_info.checkpoint_ns, "rnode")
        self.assertEqual(rt.execution_info.checkpoint_id, "wf-123")
        self.assertEqual(rt.execution_info.task_id, "7")

    def test_first_class_thread_id_wins(self):
        node = self._run(config={"thread_id": "t-cfg"}, thread_id="t-field")
        self.assertEqual(node.captured_runtime.execution_info.thread_id, "t-field")

    def test_configurable_thread_id_set(self):
        node = self._run(config={"thread_id": "thread-abc"})
        self.assertEqual(
            node.captured_config["configurable"]["thread_id"], "thread-abc"
        )

    def test_thread_id_falls_back_to_workflow_id(self):
        node = self._run(ctx=_FakeActivityCtx(workflow_id="wf-xyz"))
        self.assertEqual(node.captured_runtime.execution_info.thread_id, "wf-xyz")

    def test_existing_pregel_runtime_not_overwritten(self):
        sentinel = object()
        node = self._run(config={"configurable": {"__pregel_runtime": sentinel}})
        self.assertIs(node.captured_runtime, sentinel)

    def test_config_not_mutated(self):
        original = {"configurable": {"existing": "v"}}
        node = _RuntimeCapturingNode()
        register_node("rnode", node)
        input_data = ExecuteNodeInput(
            node_name="rnode",
            channel_state=ChannelState(),
            config=original,
        ).to_dict()
        execute_node_activity(_FakeActivityCtx(), input_data)
        self.assertNotIn("__pregel_runtime", original["configurable"])
        self.assertNotIn("thread_id", original["configurable"])

    def test_fallback_when_execution_info_unavailable(self):
        node = _RuntimeCapturingNode()
        register_node("rnode", node)
        input_data = ExecuteNodeInput(
            node_name="rnode",
            channel_state=ChannelState(),
            config={"thread_id": "t"},
        ).to_dict()
        with mock.patch("diagrid.agent.langgraph.workflow.ExecutionInfo", None):
            execute_node_activity(_FakeActivityCtx(), input_data)
        rt = node.captured_runtime
        self.assertIsNotNone(rt)
        self.assertIsNone(rt.execution_info)


class TestBuildNodeRuntime(unittest.TestCase):
    """Unit tests for the _build_node_runtime helper."""

    def test_build_node_runtime_populates_fields(self):
        from diagrid.agent.langgraph.workflow import _build_node_runtime

        rt = _build_node_runtime("t1", _FakeActivityCtx("wf-1", 9), "model")
        self.assertIsNotNone(rt.execution_info)
        self.assertEqual(rt.execution_info.thread_id, "t1")
        self.assertEqual(rt.execution_info.checkpoint_id, "wf-1")
        self.assertEqual(rt.execution_info.task_id, "9")
        self.assertEqual(rt.execution_info.checkpoint_ns, "model")

    def test_build_node_runtime_none_thread_id(self):
        from diagrid.agent.langgraph.workflow import _build_node_runtime

        rt = _build_node_runtime(None, _FakeActivityCtx(), "model")
        self.assertIsNotNone(rt.execution_info)
        self.assertIsNone(rt.execution_info.thread_id)


class TestNodeActivityName(unittest.TestCase):
    def test_node_named_after_itself(self):
        self.assertEqual(node_activity_name("check_venues"), "check_venues")

    def test_generic_names_fall_back_to_execute_node_activity(self):
        for name in ("execute_node_activity", "evaluate_condition_activity"):
            self.assertEqual(node_activity_name(name), "execute_node_activity")

    def test_each_node_gets_its_own_activity_function(self):
        first = make_node_activity("check_venues")
        second = make_node_activity("compare_options")

        self.assertIsNot(first, second)

    def test_node_activity_runs_the_node(self):
        clear_registries()
        register_node("check_venues", lambda state: {"value": 2})
        input_data = ExecuteNodeInput(
            node_name="check_venues",
            channel_state=ChannelState(values={"value": 1}),
        ).to_dict()

        result = make_node_activity("check_venues")(_FakeActivityCtx(), input_data)

        self.assertEqual(result, execute_node_activity(_FakeActivityCtx(), input_data))
        clear_registries()


if __name__ == "__main__":
    unittest.main()
