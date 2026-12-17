# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""DaprWorkflowDurability, driven through real Dapr Workflow histories in process."""

from __future__ import annotations

from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any

import pytest
from dapr.ext.workflow import DaprWorkflowContext, RetryPolicy, WorkflowRuntime
from pydantic import BaseModel, Json, Secret, SecretBytes, SecretStr
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults, RunContext
from pydantic_ai.capabilities import BatchModelRequests
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry, UserError
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models.batch import Batch, EncodedBatchRequest
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

from .workflow_harness import InMemoryWorkflows, agent_workflow, run_agent


@pytest.fixture
def workflows() -> Iterator[InMemoryWorkflows]:
    harness = InMemoryWorkflows()
    yield harness
    harness.close()


@dataclass
class Deps:
    user: str


class Forecast(BaseModel):
    city: str
    temperature: int


class Query(BaseModel):
    text: str
    limit: int = 3


def call_tools(
    *calls: tuple[str, dict[str, Any]], final: str = "done"
) -> FunctionModel:
    """A model that makes the given tool calls in its first response, then answers `final`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[ToolCallPart(name, args) for name, args in calls]
            )
        return ModelResponse(parts=[TextPart(final)])

    return FunctionModel(respond)


def call_tools_in_turn(*names: str) -> FunctionModel:
    """A model that calls each tool in its own response, one after the other, then answers."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        turn = (len(messages) - 1) // 2
        if turn < len(names):
            return ModelResponse(parts=[ToolCallPart(names[turn], {})])
        return ModelResponse(parts=[TextPart("all steps done")])

    return FunctionModel(respond)


def test_model_requests_and_tool_calls_run_as_activities(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("get_weather", {"city": "Tokyo"}), final="Sunny"),
        name="weather",
        instructions="Answer questions about the weather.",
        capabilities=[DaprWorkflowDurability()],
    )
    calls: list[str] = []

    @agent.tool
    async def get_weather(ctx: RunContext[None], city: str) -> str:
        calls.append(city)
        return f"Sunny in {city}"

    result = run_agent(workflows, agent, "Weather in Tokyo?")

    assert result.output == "Sunny"
    assert workflows.activity_calls == [
        "weather__model.request",
        "weather__function_toolset__<agent>.call_tool",
        "weather__model.request",
    ]
    # The workflow replayed from its history after each activity; the tool still ran once.
    assert calls == ["Tokyo"]


class ProcessCrash(BaseException):
    """The app process dying, which nothing in the process catches."""


def test_resumes_after_a_crash_without_repeating_completed_work() -> None:
    executed: list[str] = []

    def build_agent(*, crash_in_step_two: bool) -> Agent[None, str]:
        agent = Agent(
            call_tools_in_turn("step_one", "step_two", "step_three"),
            name="steps",
            capabilities=[DaprWorkflowDurability()],
        )
        for step in ("step_one", "step_two", "step_three"):

            async def run_step(step: str = step) -> str:
                executed.append(step)
                if step == "step_two" and crash_in_step_two:
                    raise ProcessCrash
                return f"{step} done"

            agent.tool_plain(name=step)(run_step)
        return agent

    first = InMemoryWorkflows()
    agent = build_agent(crash_in_step_two=True)
    first.register(agent)
    first.runtime.register_workflow(agent_workflow(agent, name="steps_workflow"))
    instance_id = first.schedule("steps_workflow")
    with pytest.raises(ProcessCrash):
        first.run_until_idle()

    # A new process with the same agent picks the workflow up from the sidecar's history.
    second = first.restart()
    agent = build_agent(crash_in_step_two=False)
    second.register(agent)
    second.runtime.register_workflow(agent_workflow(agent, name="steps_workflow"))
    assert second.output(instance_id) == "all steps done"
    second.close()

    # Step one completed before the crash, so it isn't run again. Step two never reported its
    # result, so it runs again: activities run at least once, which is why they must be idempotent.
    assert executed == ["step_one", "step_two", "step_two", "step_three"]


def test_parallel_tool_calls_run_as_concurrent_activities(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("lookup", {"key": "a"}), ("lookup", {"key": "b"})),
        name="parallel",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain
    async def lookup(key: str) -> str:
        return key.upper()

    workflow = agent_workflow(agent)
    workflows.register(agent)
    workflows.runtime.register_workflow(workflow)
    instance_id = workflows.schedule(workflow)
    workflows.step()  # The workflow schedules the first model request.
    workflows.step()  # The model request runs.
    workflows.step()  # The workflow schedules both tool calls before either completes.
    assert [name for _, name, _, _ in workflows.activity_queue] == [
        "parallel__function_toolset__<agent>.call_tool",
        "parallel__function_toolset__<agent>.call_tool",
    ]
    assert workflows.output(instance_id) == "done"


def test_deps_are_rebuilt_inside_activities(workflows: InMemoryWorkflows) -> None:
    agent = Agent(
        call_tools(("whoami", {})),
        name="deps",
        deps_type=Deps,
        capabilities=[DaprWorkflowDurability()],
    )
    seen: list[Deps] = []

    @agent.tool
    async def whoami(ctx: RunContext[Deps]) -> str:
        seen.append(ctx.deps)
        return ctx.deps.user

    run_agent(workflows, agent, deps=Deps(user="ada"))
    assert seen == [Deps(user="ada")]


def test_structured_output_and_instruction_functions(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        TestModel(),
        name="forecast",
        output_type=Forecast,
        instructions="Forecast the weather.",
        capabilities=[DaprWorkflowDurability()],
    )
    prompts: list[str] = []

    @agent.instructions
    def today(ctx: RunContext[None]) -> str:
        # A sync instruction function runs in the workflow itself, on the workflow's thread.
        prompts.append("today")
        return "Today is Monday."

    @agent.output_validator
    def check(ctx: RunContext[None], output: Forecast) -> Forecast:
        return output

    result = run_agent(workflows, agent)
    assert isinstance(result.output, Forecast)
    assert prompts


def test_sync_tools_run_in_their_activity(workflows: InMemoryWorkflows) -> None:
    agent = Agent(
        call_tools(("add", {"a": 1, "b": 2})),
        name="sync_tools",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain
    def add(a: int, b: int) -> int:
        return a + b

    result = run_agent(workflows, agent)
    tool_returns = [
        part.content
        for message in result.all_messages()
        for part in message.parts
        if part.part_kind == "tool-return"
    ]
    assert tool_returns == [3]


def test_agent_toolsets_and_model_arguments_run_as_activities(
    workflows: InMemoryWorkflows,
) -> None:
    toolset = FunctionToolset(id="search")

    @toolset.tool_plain
    async def search(query: Query) -> str:
        return f"{query.text}:{query.limit}"

    @toolset.tool_plain
    async def count_keys(data: Json[dict[str, int]]) -> int:
        return len(data)

    agent = Agent(
        call_tools(
            ("search", {"text": "pydantic"}),
            ("count_keys", {"data": '{"a": 1, "b": 2}'}),
        ),
        name="toolsets",
        toolsets=[toolset],
        capabilities=[DaprWorkflowDurability()],
    )

    result = run_agent(workflows, agent)
    tool_returns = sorted(
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if part.part_kind == "tool-return"
    )
    assert tool_returns == ["2", "pydantic:3"]
    assert workflows.activity_calls == [
        "toolsets__model.request",
        "toolsets__function_toolset__search.call_tool",
        "toolsets__function_toolset__search.call_tool",
        "toolsets__model.request",
    ]


def test_tool_opted_out_of_its_activity_runs_in_the_workflow(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("plan", {}), ("fetch", {})),
        name="opt_out",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain(durable=False)
    async def plan() -> str:
        return "planned"

    @agent.tool_plain(metadata={"dapr_workflow": False})
    async def fetch() -> str:
        return "fetched"

    run_agent(workflows, agent)
    assert not any("call_tool" in name for name in workflows.activity_calls)


def test_retry_policy_retries_a_failed_activity(workflows: InMemoryWorkflows) -> None:
    agent = Agent(
        call_tools_in_turn("step_one", "flaky"),
        name="retry",
        capabilities=[
            DaprWorkflowDurability(
                tool_retry_policy=RetryPolicy(
                    first_retry_interval=timedelta(seconds=1),
                    max_number_of_attempts=3,
                )
            )
        ],
    )
    executed: list[str] = []

    @agent.tool_plain
    async def step_one() -> str:
        executed.append("step_one")
        return "ok"

    @agent.tool_plain
    async def flaky() -> str:
        executed.append("flaky")
        if executed.count("flaky") < 3:
            raise ConnectionError("transient failure")
        return "ok"

    result = run_agent(workflows, agent)
    assert result.output == "all steps done"
    assert executed == ["step_one", "flaky", "flaky", "flaky"]


def test_activity_that_keeps_failing_fails_the_workflow(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("broken", {})),
        name="failing",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool_plain
    async def broken() -> str:
        raise ConnectionError("still down")

    workflow = agent_workflow(agent)
    workflows.register(agent)
    workflows.runtime.register_workflow(workflow)
    record = workflows.wait(workflows.schedule(workflow))
    assert record.status == "FAILED"
    assert record.failure.errorType == "TaskFailedError"
    assert "still down" in record.failure.errorMessage


def test_user_error_in_an_activity_is_not_retried(workflows: InMemoryWorkflows) -> None:
    agent = Agent(
        call_tools(("misconfigured", {})),
        name="user_error",
        capabilities=[
            DaprWorkflowDurability(
                tool_retry_policy=RetryPolicy(
                    first_retry_interval=timedelta(seconds=1),
                    max_number_of_attempts=5,
                )
            )
        ],
    )
    attempts: list[int] = []

    @agent.tool_plain
    async def misconfigured() -> str:
        attempts.append(1)
        raise UserError("the tool is misconfigured")

    workflow = agent_workflow(agent)
    workflows.register(agent)
    workflows.runtime.register_workflow(workflow)
    record = workflows.wait(workflows.schedule(workflow))
    assert record.status == "FAILED"
    assert record.failure.errorType == "UserError"
    assert "the tool is misconfigured" in record.failure.errorMessage
    assert attempts == [1]


def test_event_stream_handler_runs_in_activities(workflows: InMemoryWorkflows) -> None:
    events: list[str] = []

    async def handler(ctx: RunContext[None], stream: Any) -> None:
        async for event in stream:
            events.append(type(event).__name__)

    # With an event stream handler, model requests stream, which `TestModel` supports.
    agent = Agent(
        TestModel(),
        name="events",
        capabilities=[DaprWorkflowDurability(event_stream_handler=handler)],
    )

    @agent.tool_plain
    async def ping() -> str:
        return "pong"

    run_agent(workflows, agent)
    assert "FunctionToolCallEvent" in events
    assert "FunctionToolResultEvent" in events
    assert any("event_stream_handler" in name for name in workflows.activity_calls)


def test_run_ids_are_unique_per_run_and_stable_across_replays(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("run_id", {})), name="ids", capabilities=[DaprWorkflowDurability()]
    )

    @agent.tool
    async def run_id(ctx: RunContext[None]) -> str:
        assert ctx.run_id is not None
        return ctx.run_id

    def two_runs(
        ctx: DaprWorkflowContext, payload: object
    ) -> Generator[Any, Any, list[str]]:
        ids: list[str] = []
        for prompt in ("first", "second"):
            result = yield from run_durable(ctx, lambda: agent.run(prompt))
            ids.extend(
                str(part.content)
                for message in result.all_messages()
                for part in message.parts
                if part.part_kind == "tool-return"
            )
        return ids

    workflows.register(agent)
    workflows.runtime.register_workflow(two_runs)
    instance_id = workflows.schedule(two_runs, instance_id="ids-instance")
    # The instance, the agent, when the execution started its first run, and the run's number.
    assert workflows.output(instance_id) == [
        "ids-instance:ids:20260101T000000.000000Z:0",
        "ids-instance:ids:20260101T000000.000000Z:1",
    ]


def tool_returns(result: Any) -> list[str]:
    return [
        str(part.content)
        for message in result.all_messages()
        for part in message.parts
        if part.part_kind == "tool-return"
    ]


def test_run_ids_stay_unique_across_continue_as_new(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("run_id", {})),
        name="generations",
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool
    async def run_id(ctx: RunContext[None]) -> str:
        assert ctx.run_id is not None
        return ctx.run_id

    def generations(
        ctx: DaprWorkflowContext, state: dict[str, Any]
    ) -> Generator[Any, Any, list[str] | None]:
        result = yield from run_durable(ctx, lambda: agent.run("Hi"))
        ids = [*state["ids"], *tool_returns(result)]
        if state["generation"] == 0:
            # The next generation keeps the instance ID, and its run numbers start again.
            ctx.continue_as_new({"generation": 1, "ids": ids})
            return None
        return ids

    workflows.register(agent)
    workflows.runtime.register_workflow(generations)
    instance_id = workflows.schedule(
        generations, input={"generation": 0, "ids": []}, instance_id="gen-instance"
    )
    assert workflows.output(instance_id) == [
        "gen-instance:generations:20260101T000000.000000Z:0",
        "gen-instance:generations:20260101T000001.000000Z:0",
    ]


def test_agent_runs_normally_outside_a_workflow() -> None:
    agent = Agent(TestModel(), name="plain", capabilities=[DaprWorkflowDurability()])
    assert agent.run_sync("Hi").output == "success (no tool calls)"


def test_activities_can_be_registered_on_more_than_one_runtime() -> None:
    agent = Agent(TestModel(), name="twice", capabilities=[DaprWorkflowDurability()])
    capability = DaprWorkflowDurability.from_agent(agent)
    assert capability is not None
    capability.register(WorkflowRuntime())
    capability.register(WorkflowRuntime())


def test_register_agent_needs_the_capability() -> None:
    agent = Agent(TestModel(), name="plain")
    with pytest.raises(UserError, match="has no `DaprWorkflowDurability` capability"):
        DaprWorkflowDurability.register_agent(agent, WorkflowRuntime())


def test_register_needs_a_bound_capability() -> None:
    with pytest.raises(UserError, match="Bind `DaprWorkflowDurability` to an agent"):
        DaprWorkflowDurability().register(WorkflowRuntime())


def test_mcp_server_tools_run_as_activities(workflows: InMemoryWorkflows) -> None:
    # `pydantic_ai.mcp` needs the fastmcp client, which this repo's environment doesn't install.
    fastmcp = pytest.importorskip("fastmcp")
    from pydantic_ai.mcp import MCPToolset

    server = fastmcp.FastMCP("math")
    calls: list[tuple[int, int]] = []

    @server.tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        calls.append((a, b))
        return a + b

    agent = Agent(
        call_tools(("add", {"a": 1, "b": 2})),
        name="mcp_agent",
        toolsets=[MCPToolset(server, id="math")],
        capabilities=[DaprWorkflowDurability()],
    )

    run_agent(workflows, agent)
    assert calls == [(1, 2)]
    assert workflows.activity_calls == [
        "mcp_agent__mcp_server__math.get_tools",
        "mcp_agent__model.request",
        "mcp_agent__mcp_server__math.call_tool",
        "mcp_agent__model.request",
    ]


class SlowBatchTestModel(TestModel):
    """Reports each batch as in progress for `pending_checks` status checks, recording batch calls."""

    def __init__(self, pending_checks: int) -> None:
        super().__init__()
        self.pending_checks = pending_checks
        self.created: list[Batch] = []
        self.status_checks = 0

    async def batch_create(self, requests: Sequence[EncodedBatchRequest]) -> Batch:
        batch = await super().batch_create(requests)
        self.created.append(batch)
        return replace(batch, status="in_progress")

    async def batch_status(self, batch: Batch) -> Batch:
        self.status_checks += 1
        if self.status_checks <= self.pending_checks:
            return replace(batch, status="in_progress")
        return await super().batch_status(batch)


def test_batched_model_request_waits_on_durable_timers_and_recovers_its_batch() -> None:
    model = SlowBatchTestModel(pending_checks=2)
    fast = timedelta(milliseconds=1)

    def make_agent() -> Agent[None, str]:
        return Agent(
            model,
            name="batch",
            capabilities=[
                BatchModelRequests(
                    poll_interval=fast, max_poll_interval=fast, max_wait=fast
                ),
                DaprWorkflowDurability(),
            ],
        )

    first = InMemoryWorkflows()
    agent = make_agent()
    first.register(agent)
    first.runtime.register_workflow(agent_workflow(agent, name="batch_workflow"))
    instance_id = first.schedule("batch_workflow")
    first.run_until_idle()
    # Submitting ran as an activity, and the wait before the first check is a durable timer.
    assert len(model.created) == 1
    assert model.status_checks == 0
    assert len(first.timers) == 1

    # The process stops while the batch is processed; a new one continues with the same batch.
    second = first.restart()
    agent = make_agent()
    second.register(agent)
    second.runtime.register_workflow(agent_workflow(agent, name="batch_workflow"))
    waits = 0
    while second.timers:
        waits += 1
        second.fire_timers()
        second.run_until_idle()
    assert second.output(instance_id) == "success (no tool calls)"
    second.close()
    assert len(model.created) == 1
    assert model.status_checks == 3
    assert second.activity_calls == ["batch__model.request"] * 3
    assert waits == 3


def test_secret_tool_arguments_cross_into_the_activity(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("login", {"password": "hunter2"})),
        name="secrets",
        capabilities=[DaprWorkflowDurability()],
    )
    seen: list[str] = []

    @agent.tool_plain
    async def login(password: SecretStr) -> str:
        seen.append(password.get_secret_value())
        return "logged in"

    run_agent(workflows, agent)
    # A JSON dump writes a secret as its mask; the activity has to get its value.
    assert seen == ["hunter2"]


class Credentials(BaseModel):
    user: str
    token: SecretStr


@dataclass
class ApiKey:
    key: SecretStr


def secret_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "got a secret" in record.getMessage()
    ]


def test_tool_that_gets_a_secret_is_warned_about_once(
    workflows: InMemoryWorkflows, caplog: pytest.LogCaptureFixture
) -> None:
    agent = Agent(
        call_tools(
            ("login", {"password": "hunter2"}),
            ("login", {"password": "hunter3"}),
            ("logout", {}),
            ("greet", {"name": "Ada"}),
        ),
        name="warned",
        capabilities=[DaprWorkflowDurability()],
    )
    passwords: list[str] = []

    @agent.tool_plain
    async def login(password: SecretStr) -> str:
        passwords.append(password.get_secret_value())
        return "logged in"

    @agent.tool_plain
    async def logout(token: SecretStr | None = None) -> str:
        return "logged out"

    @agent.tool_plain
    async def greet(name: str) -> str:
        return f"Hello, {name}"

    run_agent(workflows, agent)

    assert passwords == ["hunter2", "hunter3"]
    # Once for `login`, though it ran twice, and not for the tools that got no secret.
    [warning] = secret_warnings(caplog)
    assert "Tool 'login' got a secret in its arguments (password)" in warning
    assert "in plaintext" in warning
    # It names the argument, and leaves the secret's value out of the log.
    assert "hunter" not in caplog.text


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (SecretBytes, "hunter2"),
        (Secret[int], 1234),
        (list[SecretStr], ["hunter2"]),
        (dict[str, SecretStr], {"production": "hunter2"}),
        (Credentials, {"user": "ada", "token": "hunter2"}),
        (ApiKey, {"key": "hunter2"}),
        (list[Credentials], [{"user": "ada", "token": "hunter2"}]),
    ],
)
def test_secret_inside_a_tool_argument_is_warned_about(
    workflows: InMemoryWorkflows,
    caplog: pytest.LogCaptureFixture,
    annotation: Any,
    value: Any,
) -> None:
    agent = Agent(
        call_tools(("connect", {"credentials": value, "region": "eu"})),
        name="nested",
        capabilities=[DaprWorkflowDurability()],
    )
    received: list[object] = []

    async def connect(credentials: Any, region: str) -> str:
        received.append(credentials)
        return "connected"

    connect.__annotations__["credentials"] = annotation
    agent.tool_plain(connect)

    run_agent(workflows, agent)

    assert len(received) == 1
    [warning] = secret_warnings(caplog)
    assert "Tool 'connect' got a secret in its arguments (credentials)" in warning


def test_tool_retry_policy_resolver_sets_a_policy_or_keeps_a_tool_in_the_workflow(
    workflows: InMemoryWorkflows,
) -> None:
    resolved: list[str] = []

    def resolve(operation_id: Any, tool: object | None, tool_name: str) -> Any:
        resolved.append(tool_name)
        if tool_name == "plan":
            return False
        if tool_name == "flaky":
            return RetryPolicy(
                first_retry_interval=timedelta(seconds=1), max_number_of_attempts=2
            )
        return None

    agent = Agent(
        call_tools_in_turn("plan", "flaky"),
        name="resolver",
        capabilities=[DaprWorkflowDurability(resolve_tool_retry_policy=resolve)],
    )
    attempts: list[int] = []

    @agent.tool_plain
    async def plan() -> str:
        return "planned"

    @agent.tool_plain
    async def flaky() -> str:
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("transient failure")
        return "ok"

    run_agent(workflows, agent)
    assert {"plan", "flaky"} <= set(resolved)
    # `plan` ran in the workflow; `flaky` ran in an activity, retried by its own policy.
    assert (
        workflows.activity_calls.count("resolver__function_toolset__<agent>.call_tool")
        == 2
    )
    assert len(attempts) == 2


def test_tool_needing_approval_waits_for_a_dapr_external_event(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("delete_file", {"path": "notes.txt"})),
        name="approvals",
        output_type=[str, DeferredToolRequests],
        capabilities=[DaprWorkflowDurability()],
    )
    deleted: list[str] = []

    @agent.tool_plain(requires_approval=True)
    async def delete_file(path: str) -> str:
        deleted.append(path)
        return f"Deleted {path}."

    def approval_workflow(
        ctx: DaprWorkflowContext, prompt: str
    ) -> Generator[Any, Any, Any]:
        result = yield from run_durable(ctx, lambda: agent.run(prompt))
        requests = result.output
        assert isinstance(requests, DeferredToolRequests)
        # The run ended with the call it needs approval for; the workflow waits for a person.
        decision = yield ctx.wait_for_external_event("approval")
        approvals = {
            call.tool_call_id: decision["approved"] for call in requests.approvals
        }
        resumed = yield from run_durable(
            ctx,
            lambda: agent.run(
                message_history=result.all_messages(),
                deferred_tool_results=DeferredToolResults(approvals=approvals),
            ),
        )
        return resumed.output

    workflows.register(agent)
    workflows.runtime.register_workflow(approval_workflow)
    instance_id = workflows.schedule(approval_workflow, input="Delete notes.txt")
    workflows.run_until_idle()
    assert workflows.instances[instance_id].status == "RUNNING"
    assert deleted == []

    workflows.raise_event(instance_id, "approval", {"approved": True})
    assert workflows.output(instance_id) == "done"
    assert deleted == ["notes.txt"]


def test_deferred_tool_call_ends_the_run_without_failing_its_activity(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("start_job", {})),
        name="deferred",
        output_type=[str, DeferredToolRequests],
        capabilities=[
            DaprWorkflowDurability(
                tool_retry_policy=RetryPolicy(
                    first_retry_interval=timedelta(seconds=1), max_number_of_attempts=3
                )
            )
        ],
    )

    @agent.tool_plain
    async def start_job() -> str:
        raise CallDeferred

    result = run_agent(workflows, agent)
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.calls] == ["start_job"]
    # `CallDeferred` is agent control flow: the activity completes, and isn't retried.
    assert (
        workflows.activity_calls.count("deferred__function_toolset__<agent>.call_tool")
        == 1
    )


def test_tool_raising_approval_required_ends_the_run_with_an_approval_request(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        call_tools(("transfer", {"amount": 500})),
        name="approval_required",
        output_type=[str, DeferredToolRequests],
        capabilities=[DaprWorkflowDurability()],
    )

    @agent.tool
    async def transfer(ctx: RunContext[None], amount: int) -> str:
        if not ctx.tool_call_approved:
            raise ApprovalRequired
        return f"Transferred {amount}."

    result = run_agent(workflows, agent)
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.approvals] == ["transfer"]
    assert (
        workflows.activity_calls.count(
            "approval_required__function_toolset__<agent>.call_tool"
        )
        == 1
    )


def test_model_retry_from_a_tool_is_not_an_activity_failure(
    workflows: InMemoryWorkflows,
) -> None:
    agent = Agent(
        TestModel(custom_output_text="done"),
        name="model_retry",
        capabilities=[
            DaprWorkflowDurability(
                tool_retry_policy=RetryPolicy(
                    first_retry_interval=timedelta(seconds=1), max_number_of_attempts=3
                )
            )
        ],
    )
    attempts: list[str] = []

    @agent.tool_plain
    async def lookup() -> str:
        attempts.append("called")
        if len(attempts) == 1:
            raise ModelRetry("Try again.")
        return "found"

    assert run_agent(workflows, agent).output == "done"
    # The model got the retry and called the tool again; Dapr didn't retry the activity.
    assert attempts == ["called", "called"]
    assert workflows.activity_calls == [
        "model_retry__model.request",
        "model_retry__function_toolset__<agent>.call_tool",
        "model_retry__model.request",
        "model_retry__function_toolset__<agent>.call_tool",
        "model_retry__model.request",
    ]
    assert not workflows.timers
