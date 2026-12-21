# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tests for DaprWorkflowGraphRunner, running real graphs end to end in-process.

``_run`` drives ``agent_workflow`` with a stand-in workflow context that executes
each activity inline and JSON round-trips its input and output, as Dapr does, so
whole graphs run through the durable runtime without a sidecar.
"""

import json
import unittest
from typing import Any, Dict, List, Literal, Optional, TypedDict
from unittest import mock

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime

from diagrid.agent.langgraph import DaprWorkflowGraphRunner
from diagrid.identity.workflow import SESSION_PROPAGATION
from diagrid.agent.langgraph.models import (
    ChannelState,
    GraphWorkflowInput,
    GraphWorkflowOutput,
)
from diagrid.agent.langgraph.workflow import (
    agent_workflow,
    clear_registries,
    evaluate_condition_activity,
    execute_node_activity,
    get_registered_node,
)


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _clear_dapr_registration() -> None:
    """Remove Dapr's registration markers so the workflow can be re-registered."""
    for fn in (agent_workflow, execute_node_activity, evaluate_condition_activity):
        fn.__dict__.pop("_workflow_registered", None)
        fn.__dict__.pop("_activity_registered", None)
        fn.__dict__.pop("_dapr_alternate_name", None)
    clear_registries()


class _ActivityCtx:
    workflow_id = "wf-test"
    task_id = 1

    def get_propagated_history(self):
        return None


def _activity_registry(runner: DaprWorkflowGraphRunner) -> Any:
    """The durabletask registry behind the runner's ``WorkflowRuntime``.

    dapr-ext-workflow exposes no public lookup, so this reads a private
    attribute and fails loudly if a dapr upgrade moves it.
    """
    worker = getattr(runner._workflow_runtime, "_WorkflowRuntime__worker", None)
    registry = getattr(worker, "_registry", None)
    if registry is None or not hasattr(registry, "get_activity"):
        raise AssertionError(
            "WorkflowRuntime internals changed: cannot find its activity registry"
        )
    return registry


class _InlineWorkflowContext:
    """Runs activities inline, crossing JSON both ways like the Dapr engine.

    An activity scheduled by name is looked up in the runner's workflow runtime,
    so a name the runner never registered fails the run. ``scheduled`` records
    the name of every activity in order. ``patched`` is what ``is_patched``
    answers: ``False`` stands in for replaying an instance started before a patch.
    """

    is_replaying = False
    instance_id = "wf-test"

    def __init__(self, runner: DaprWorkflowGraphRunner, patched: bool = True):
        self._registry = _activity_registry(runner)
        self._patched = patched
        self.scheduled: List[str] = []
        self.propagations: List[Any] = []

    def is_patched(self, patch_name: str) -> bool:
        return self._patched

    def call_activity(
        self,
        activity: Any,
        *,
        input: Any,
        retry_policy: Any = None,
        propagation: Any = None,
    ):
        self.propagations.append(propagation)
        if isinstance(activity, str):
            registered = self._registry.get_activity(activity)
            if registered is None:
                raise AssertionError(f"activity {activity!r} is not registered")
            self.scheduled.append(activity)
            result = registered(_ActivityCtx(), json.loads(json.dumps(input)))
        else:
            self.scheduled.append(activity.__name__)
            result = activity(_ActivityCtx(), json.loads(json.dumps(input)))
        return json.loads(json.dumps(result))


def _run(
    runner: DaprWorkflowGraphRunner,
    graph_input: Dict[str, Any],
    ctx: Optional[_InlineWorkflowContext] = None,
):
    """Run the graph through ``agent_workflow`` and return its output."""
    workflow_input = GraphWorkflowInput(
        graph_config=runner.graph_config,
        channel_state=ChannelState(
            values=runner._serialize_input(graph_input),
            versions={k: 1 for k in graph_input},
            updated_channels=list(graph_input),
        ),
        step=0,
        max_steps=20,
        thread_id="thread-test",
    )
    with mock.patch("diagrid.agent.langgraph.workflow.when_all", side_effect=list):
        workflow = agent_workflow(
            ctx or _InlineWorkflowContext(runner),
            json.loads(json.dumps(workflow_input.to_dict())),
        )
        result = None
        try:
            while True:
                result = workflow.send(result)
        except StopIteration as stop:
            return GraphWorkflowOutput.from_dict(stop.value)


def _call_add_then_answer(state: MessagesState) -> dict:
    """Model stand-in: request ``add(2, 3)``, then answer once it has the result."""
    if any(isinstance(m, ToolMessage) for m in state["messages"]):
        return {"messages": [AIMessage(content="done")]}
    call = {"name": "add", "args": {"a": 2, "b": 3}, "id": "call-1"}
    return {"messages": [AIMessage(content="", tool_calls=[call])]}


class _ScriptedChatModel(BaseChatModel):
    """Chat model that calls ``add(2, 3)`` once, then answers."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        state: MessagesState = {"messages": messages}
        message = _call_add_then_answer(state)["messages"][0]
        return ChatResult(generations=[ChatGeneration(message=message)])


class _Value(TypedDict, total=False):
    value: int
    path: str


def _value_graph(router: Any, path_map: Any = None) -> Any:
    """START -> classify -> (router) -> high | low -> END."""
    graph = StateGraph(_Value)
    graph.add_node("classify", lambda state: {"path": ""})
    graph.add_node("high", lambda state: {"path": "high"})
    graph.add_node("low", lambda state: {"path": "low"})
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", router, path_map)
    graph.add_edge("high", END)
    graph.add_edge("low", END)
    return graph.compile()


def _by_size(state: _Value) -> str:
    return "big" if state["value"] > 100 else "small"


def _by_size_typed(state: _Value) -> Literal["high", "low"]:
    return "high" if state["value"] > 100 else "low"


class _RunnerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        _clear_dapr_registration()

    def tearDown(self) -> None:
        _clear_dapr_registration()


class TestNodeRegistration(_RunnerTestCase):
    """Nodes are registered as their Runnable wrappers, not the raw functions."""

    def test_function_node_registered_as_runnable(self):
        graph = StateGraph(MessagesState)
        graph.add_node("agent", _call_add_then_answer)
        graph.add_edge(START, "agent")
        DaprWorkflowGraphRunner(graph=graph.compile(), name="reg-function")

        self.assertTrue(hasattr(get_registered_node("agent"), "invoke"))

    def test_tool_node_registered_as_itself(self):
        tool_node = ToolNode([add])
        graph = StateGraph(MessagesState)
        graph.add_node("tools", tool_node)
        graph.add_edge(START, "tools")
        DaprWorkflowGraphRunner(graph=graph.compile(), name="reg-toolnode")

        self.assertIs(get_registered_node("tools"), tool_node)

    def test_async_node_registered(self):
        async def node(state: _Value) -> dict:
            return {"value": 1}

        graph = StateGraph(_Value)
        graph.add_node("node", node)
        graph.add_edge(START, "node")
        DaprWorkflowGraphRunner(graph=graph.compile(), name="reg-async")

        self.assertIsNotNone(get_registered_node("node"))


class TestRegistryHints(_RunnerTestCase):
    """Runner arguments reach the registry mapper as hints on the graph."""

    def test_instructions_hint(self):
        graph = StateGraph(_Value)
        graph.add_node("node", lambda state: state)
        graph.add_edge(START, "node")
        runner = DaprWorkflowGraphRunner(
            graph=graph.compile(), name="hint-instructions", instructions="Be brief."
        )

        self.assertEqual(runner._graph._diagrid_instructions, "Be brief.")

    def test_no_instructions_hint_by_default(self):
        graph = StateGraph(_Value)
        graph.add_node("node", lambda state: state)
        graph.add_edge(START, "node")
        runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="hint-none")

        self.assertFalse(hasattr(runner._graph, "_diagrid_instructions"))

    def test_empty_instructions_set_no_hint(self):
        graph = StateGraph(_Value)
        graph.add_node("node", lambda state: state)
        graph.add_edge(START, "node")
        runner = DaprWorkflowGraphRunner(
            graph=graph.compile(), name="hint-empty", instructions=""
        )

        self.assertFalse(hasattr(runner._graph, "_diagrid_instructions"))


class TestConditionalEdgePathMap(_RunnerTestCase):
    """The conditional edge's path_map is carried into the graph config."""

    def _condition_edge(self, compiled: Any):
        runner = DaprWorkflowGraphRunner(graph=compiled, name="path-map-config")
        (edge,) = [e for e in runner.graph_config.edges if e.condition]
        return edge

    def test_dict_path_map_recorded(self):
        edge = self._condition_edge(
            _value_graph(_by_size, {"big": "high", "small": "low"})
        )
        self.assertEqual(edge.path_map, {"big": "high", "small": "low"})

    def test_list_path_map_recorded(self):
        edge = self._condition_edge(_value_graph(_by_size_typed, ["high", "low"]))
        self.assertEqual(edge.path_map, {"high": "high", "low": "low"})

    def test_path_map_inferred_from_literal_return(self):
        edge = self._condition_edge(_value_graph(_by_size_typed))
        self.assertEqual(edge.path_map, {"high": "high", "low": "low"})

    def test_no_path_map(self):
        edge = self._condition_edge(_value_graph(_by_size))
        self.assertIsNone(edge.path_map)


class TestRunGraph(_RunnerTestCase):
    """Whole graphs run through the durable runtime."""

    def test_tool_node_graph(self):
        graph = StateGraph(MessagesState)
        graph.add_node("agent", _call_add_then_answer)
        graph.add_node("tools", ToolNode([add]))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_edge("tools", "agent")
        runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="run-toolnode")

        out = _run(runner, {"messages": [{"role": "user", "content": "2 + 3?"}]})

        self.assertEqual(out.status, "completed", out.error)
        messages = out.output["messages"]
        tool_results = [m for m in messages if m["type"] == "tool"]
        self.assertEqual([m["content"] for m in tool_results], ["5"])
        self.assertEqual(messages[-1]["content"], "done")

    def test_node_with_runtime_parameter(self):
        def capture(state: _Value, runtime: Runtime) -> dict:
            info = runtime.execution_info
            return {"path": info.thread_id if info else "no execution info"}

        graph = StateGraph(_Value)
        graph.add_node("capture", capture)
        graph.add_edge(START, "capture")
        graph.add_edge("capture", END)
        runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="run-runtime")

        out = _run(runner, {"value": 1})

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(out.output["path"], "thread-test")

    def test_async_node(self):
        async def double(state: _Value) -> dict:
            return {"value": state["value"] * 2}

        graph = StateGraph(_Value)
        graph.add_node("double", double)
        graph.add_edge(START, "double")
        graph.add_edge("double", END)
        runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="run-async")

        out = _run(runner, {"value": 21})

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(out.output["value"], 42)

    def test_async_condition(self):
        async def route(state: _Value) -> str:
            return "high" if state["value"] > 100 else "low"

        runner = DaprWorkflowGraphRunner(
            graph=_value_graph(route), name="run-async-condition"
        )

        out = _run(runner, {"value": 150})

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(out.output["path"], "high")

    def test_path_map_labels_route_to_nodes(self):
        runner = DaprWorkflowGraphRunner(
            graph=_value_graph(_by_size, {"big": "high", "small": "low"}),
            name="run-path-map",
        )

        self.assertEqual(_run(runner, {"value": 150}).output["path"], "high")
        self.assertEqual(_run(runner, {"value": 5}).output["path"], "low")

    def test_label_missing_from_path_map_is_an_error(self):
        runner = DaprWorkflowGraphRunner(
            graph=_value_graph(_by_size, {"big": "high"}), name="run-bad-label"
        )

        out = _run(runner, {"value": 5})

        self.assertEqual(out.status, "error")
        self.assertIn("returned 'small', which is not in its path_map", out.error)

    def test_create_agent_graph(self):
        from langchain.agents import create_agent

        from diagrid.agent.deepagents import DaprWorkflowDeepAgentRunner

        runner = DaprWorkflowDeepAgentRunner(
            agent=create_agent(_ScriptedChatModel(), [add]), name="run-create-agent"
        )

        out = _run(runner, {"messages": [{"role": "user", "content": "2 + 3?"}]})

        self.assertEqual(out.status, "completed", out.error)
        messages = out.output["messages"]
        self.assertEqual([m["content"] for m in messages if m["type"] == "tool"], ["5"])
        self.assertEqual(messages[-1]["content"], "done")


def _booking_graph() -> StateGraph:
    """Three nodes in a line, named like the try-agent sample's steps."""
    graph = StateGraph(_Value)
    graph.add_node("check_venues", lambda state: {"value": state["value"] + 1})
    graph.add_node("compare_options", lambda state: {"value": state["value"] * 2})
    graph.add_node("confirm_booking", lambda state: {"path": "booked"})
    graph.add_edge(START, "check_venues")
    graph.add_edge("check_venues", "compare_options")
    graph.add_edge("compare_options", "confirm_booking")
    graph.add_edge("confirm_booking", END)
    return graph


class TestNodeActivityNames(_RunnerTestCase):
    """Each node runs as an activity named after it, so the workflow UI shows it."""

    def test_nodes_scheduled_under_their_own_names(self):
        runner = DaprWorkflowGraphRunner(
            graph=_booking_graph().compile(), name="names-new"
        )
        ctx = _InlineWorkflowContext(runner)

        out = _run(runner, {"value": 1}, ctx)

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(out.output["value"], 4)
        self.assertEqual(
            ctx.scheduled, ["check_venues", "compare_options", "confirm_booking"]
        )
        self.assertEqual(ctx.propagations, [SESSION_PROPAGATION] * 3)

    def test_instance_started_before_the_patch_keeps_the_generic_activity(self):
        runner = DaprWorkflowGraphRunner(
            graph=_booking_graph().compile(), name="names-old"
        )
        ctx = _InlineWorkflowContext(runner, patched=False)

        out = _run(runner, {"value": 1}, ctx)

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(ctx.scheduled, ["execute_node_activity"] * 3)

    def test_node_name_with_spaces_and_unicode(self):
        graph = StateGraph(_Value)
        graph.add_node("Check Venues ✓", lambda state: {"value": 3})
        graph.add_edge(START, "Check Venues ✓")
        graph.add_edge("Check Venues ✓", END)
        runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="names-unicode")
        ctx = _InlineWorkflowContext(runner)

        out = _run(runner, {"value": 1}, ctx)

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(ctx.scheduled, ["Check Venues ✓"])

    def test_node_named_like_a_generic_activity_runs_through_it(self):
        graph = StateGraph(_Value)
        graph.add_node("execute_node_activity", lambda state: {"value": 7})
        graph.add_edge(START, "execute_node_activity")
        graph.add_edge("execute_node_activity", END)
        runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="names-clash")
        ctx = _InlineWorkflowContext(runner)

        out = _run(runner, {"value": 1}, ctx)

        self.assertEqual(out.status, "completed", out.error)
        self.assertEqual(out.output["value"], 7)
        self.assertEqual(ctx.scheduled, ["execute_node_activity"])


class TestServeRoutes(_RunnerTestCase):
    """The app built by ``serve()`` exposes health routes next to ``/agent/run``."""

    def _serve_app(self, oauth: Any = None) -> Any:
        graph = StateGraph(_Value)
        graph.add_node("node", lambda state: {"value": 1})
        graph.add_edge(START, "node")
        graph.add_edge("node", END)
        # Pin worker mode: the runner reads AGENT_WORKER at construction, and
        # only a worker starts the workflow runtime.
        with mock.patch.dict("os.environ", {"AGENT_WORKER": "true"}):
            runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="serve-routes")
        runner._workflow_runtime = mock.MagicMock()

        async def fake_serve_run(request: dict, session_id: str) -> Any:
            yield {"type": "workflow_started", "workflow_id": "wf-1"}
            yield {"type": "workflow_completed", "workflow_id": "wf-1", "output": {}}

        # Stay patched while requests run: the lifespan's start() builds a
        # workflow client, and /agent/run looks up _serve_run per request.
        for patcher in (
            mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient"),
            mock.patch.object(runner, "_serve_run", fake_serve_run),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

        captured: Dict[str, Any] = {}
        with (
            mock.patch.object(runner, "_setup_telemetry"),
            mock.patch(
                "uvicorn.run", side_effect=lambda app, **kw: captured.update(app=app)
            ),
        ):
            runner.serve(port=5001, oauth=oauth)
        self.runner = runner
        return captured["app"]

    def test_health_routes_return_200_after_startup(self):
        from fastapi.testclient import TestClient

        with TestClient(self._serve_app()) as client:
            self.runner._workflow_runtime.start.assert_called_once()
            for path in ("/", "/healthz"):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200, path)
                self.assertEqual(resp.json(), {"status": "ok"})

    def test_health_routes_return_503_after_shutdown(self):
        from fastapi.testclient import TestClient

        with TestClient(self._serve_app()) as client:
            self.runner.shutdown()
            for path in ("/", "/healthz"):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 503, path)
                self.assertEqual(resp.json(), {"detail": "not ready"})

    def test_agent_run_routes_unchanged(self):
        from fastapi.testclient import TestClient

        with TestClient(self._serve_app()) as client:
            resp = client.post("/agent/run", json={"task": "hi"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["instance_id"], "wf-1")
            self.assertEqual(resp.json()["type"], "workflow_completed")

            with mock.patch.object(
                self.runner, "get_workflow_status", return_value=None
            ):
                self.assertEqual(client.get("/agent/run/missing").status_code, 404)
            with mock.patch.object(
                self.runner,
                "get_workflow_status",
                return_value={"workflow_id": "wf-1", "status": "COMPLETED"},
            ):
                resp = client.get("/agent/run/wf-1")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["status"], "COMPLETED")

    def test_health_routes_skip_oauth_middleware(self):
        # Platform probes carry no user token: with oauth on, the health
        # routes must still answer 200 while /agent/run refuses the call.
        from fastapi.testclient import TestClient

        from diagrid.identity import OAuthConfig

        app = self._serve_app(oauth=OAuthConfig(require_auth=True))
        with TestClient(app) as client:
            for path in ("/", "/healthz"):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200, path)
                self.assertEqual(resp.json(), {"status": "ok"})

            resp = client.post("/agent/run", json={"task": "hi"})
            self.assertEqual(resp.status_code, 401)


@mock.patch("diagrid.agent.core.workflow.runner.DaprWorkflowClient")
@mock.patch("diagrid.agent.core.workflow.runner.WorkflowRuntime")
class TestShutdownAgentWorker(_RunnerTestCase):
    """``shutdown`` stops the workflow runtime only in a worker."""

    def _runner(self, worker: str) -> DaprWorkflowGraphRunner:
        graph = StateGraph(_Value)
        graph.add_node("node", lambda state: state)
        graph.add_edge(START, "node")
        with mock.patch.dict("os.environ", {"AGENT_WORKER": worker}):
            return DaprWorkflowGraphRunner(graph=graph.compile(), name="shutdown")

    def test_worker_stops_the_runtime(self, mock_runtime_cls, mock_client_cls):
        runner = self._runner("true")
        runner.start()
        runner.shutdown()

        mock_runtime_cls.return_value.shutdown.assert_called_once()
        self.assertFalse(runner.is_running)

    def test_not_worker_skips_the_runtime(self, mock_runtime_cls, mock_client_cls):
        runner = self._runner("false")
        runner.start()
        runner.shutdown()

        mock_runtime_cls.return_value.start.assert_not_called()
        mock_runtime_cls.return_value.shutdown.assert_not_called()
        self.assertFalse(runner.is_running)


if __name__ == "__main__":
    unittest.main()
