"""E2E tests for durable Pydantic AI agents on a real Dapr sidecar.

The `integration` tests drive the agent with a `FunctionModel`, so their runs are deterministic and
need no LLM: what they test is that model requests and tool calls run as Dapr Workflow activities,
and what Dapr does with those activities. The `ollama` test runs the agent on a real model.
"""

import json
import threading
import uuid
from collections.abc import Generator
from datetime import timedelta
from typing import Any

import pytest
from dapr.ext.workflow import (
    DaprWorkflowClient,
    DaprWorkflowContext,
    RetryPolicy,
    WorkflowRuntime,
    WorkflowStatus,
)
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from diagrid.agent.pydantic_ai import (
    DaprWorkflowAgentRunner,
    DaprWorkflowDurability,
    run_durable,
)


def _calls_in_turn(*calls: tuple[str, dict]) -> FunctionModel:
    """A model that makes each tool call in its own response, one after the other."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = (len(messages) - 1) // 2
        if turn < len(calls):
            name, args = calls[turn]
            return ModelResponse(parts=[ToolCallPart(name, args)])
        return ModelResponse(parts=[TextPart("all steps done")])

    return FunctionModel(respond)


def _run_in_workflow(agent: Agent, prompt: str, *, timeout: int = 120) -> Any:
    """Run the agent in a Dapr workflow on the test sidecar and return its output."""

    def agent_workflow(ctx: DaprWorkflowContext, task: str) -> Generator[Any, Any, Any]:
        result = yield from run_durable(ctx, lambda: agent.run(task))
        return result.output

    agent_workflow.__name__ = f"{agent.name}_workflow"
    runtime = WorkflowRuntime()
    runtime.register_workflow(agent_workflow)
    DaprWorkflowDurability.register_agent(agent, runtime)
    runtime.start()
    try:
        client = DaprWorkflowClient()
        instance_id = client.schedule_new_workflow(
            agent_workflow,
            input=prompt,
            instance_id=f"e2e-pydantic-{uuid.uuid4().hex[:8]}",
        )
        state = client.wait_for_workflow_completion(
            instance_id, timeout_in_seconds=timeout
        )
        assert state is not None, "workflow state not found"
        assert state.runtime_status == WorkflowStatus.COMPLETED, (
            f"workflow ended as {state.runtime_status}: {state.failure_details}"
        )
        return json.loads(state.serialized_output)
    finally:
        runtime.shutdown()


@pytest.mark.integration
def test_pydantic_ai_durable_lifecycle() -> None:
    """A durable agent's model requests and tool calls complete as workflow activities."""
    executed: list[str] = []
    agent = Agent(
        _calls_in_turn(("get_weather", {"city": "Tokyo"})),
        name=f"e2e-pydantic-{uuid.uuid4().hex[:6]}",
        instructions="When asked about weather, use the get_weather tool.",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool
    async def get_weather(ctx: RunContext[None], city: str) -> str:
        """Get the current weather for a city."""
        executed.append(city)
        return f"The weather in {city} is sunny and 22 degrees Celsius"

    assert _run_in_workflow(agent, "What is the weather in Tokyo?") == "all steps done"
    assert executed == ["Tokyo"]


@pytest.mark.integration
def test_pydantic_ai_activity_retry() -> None:
    """Dapr retries a failed tool activity without running completed activities again."""
    lock = threading.Lock()
    executed: list[str] = []
    agent = Agent(
        _calls_in_turn(("step_one", {}), ("step_two", {}), ("step_three", {})),
        name=f"e2e-pydantic-retry-{uuid.uuid4().hex[:6]}",
        capabilities=[
            DaprWorkflowDurability(
                tool_retry_policy=RetryPolicy(
                    first_retry_interval=timedelta(seconds=1),
                    max_number_of_attempts=3,
                )
            )
        ],
    )

    def record(step: str) -> int:
        with lock:
            executed.append(step)
            return executed.count(step)

    @agent.tool_plain
    async def step_one() -> str:
        record("step_one")
        return "step one done"

    @agent.tool_plain
    async def step_two() -> str:
        if record("step_two") <= 2:
            raise ConnectionError("Simulated transient failure")
        return "step two done"

    @agent.tool_plain
    async def step_three() -> str:
        record("step_three")
        return "step three done"

    assert _run_in_workflow(agent, "Run all steps.") == "all steps done"
    assert executed == [
        "step_one",
        "step_two",
        "step_two",
        "step_two",
        "step_three",
    ]


@pytest.mark.integration
def test_pydantic_ai_runner_lifecycle() -> None:
    """`DaprWorkflowAgentRunner`, the Catalyst layer, runs a durable agent on the sidecar."""
    executed: list[str] = []
    agent = Agent(
        _calls_in_turn(("get_weather", {"city": "Paris"})),
        name=f"e2e-pydantic-runner-{uuid.uuid4().hex[:6]}",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain
    async def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        executed.append(city)
        return f"The weather in {city} is cloudy"

    runner = DaprWorkflowAgentRunner(agent)
    try:
        runner.start()
        result = runner.run_sync(
            "What is the weather in Paris?",
            session_id=f"e2e-pydantic-{uuid.uuid4().hex[:8]}",
            timeout=120,
        )
        assert result == "all steps done"
        assert executed == ["Paris"]
    finally:
        runner.shutdown()


@pytest.mark.ollama
@pytest.mark.integration
def test_pydantic_ai_ollama_lifecycle(ollama_model: str) -> None:
    """A durable agent on a real model completes a workflow that calls a tool."""
    try:
        import pydantic_ai.models.openai  # noqa: F401
    except ImportError:
        pytest.skip(
            "Pydantic AI's OpenAI model needs openai 3, which this environment holds back: "
            "crewai caps openai below 3."
        )

    agent = Agent(
        f"openai:{ollama_model}",
        name=f"e2e-pydantic-ollama-{uuid.uuid4().hex[:6]}",
        instructions=(
            "You are a helpful weather assistant. "
            "When asked about weather, use the get_weather tool."
        ),
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return f"The weather in {city} is sunny and 22 degrees Celsius"

    output = _run_in_workflow(agent, "What is the weather in Tokyo?", timeout=180)
    assert output, "the workflow completed without an answer"
