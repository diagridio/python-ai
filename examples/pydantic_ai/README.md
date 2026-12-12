# Diagrid Pydantic AI Extension Examples

A Pydantic AI agent with a `DaprWorkflowDurability` capability runs its model requests and tool calls as
Dapr Workflow activities when you call it from a workflow with `run_durable`. If the process crashes, the
workflow resumes from its last completed activity.

## Prerequisites

Check the Dapr runtime version (1.17 or later) and activate the repo's virtual environment first. See [Shared prerequisites](../README.md#shared-prerequisites).

1. **Dapr** [running locally](https://docs.dapr.io/getting-started/install-dapr-cli/):
   ```bash
   dapr init
   ```

2. **Install dependencies** (from the repo root):
   ```bash
   uv sync --all-packages --extra pydantic_ai
   ```

## Running the Examples

### Crash Recovery Test

Demonstrates Dapr Workflow fault tolerance by killing the process mid-activity. The agent calls three tools in turn; on the first run, tool 2 kills the process. On the second run, Dapr resumes the workflow: tool 1 completed before the crash, so it doesn't run again, and tool 2, which never reported a result, does.

```bash
# Clean up any previous test state
rm -f /tmp/pydantic_ai_crash_test_state.json

# First run (crashes during tool 2):
cd examples/pydantic_ai
dapr run --app-id pydantic-ai-crash-test --resources-path ./resources -- python3 test_crash_recovery.py

# Second run (Dapr resumes the workflow and completes it):
dapr run --app-id pydantic-ai-crash-test --resources-path ./resources -- python3 test_crash_recovery.py
```

On the second run you should see `TEST PASSED: Crash recovery worked!`.

### Retry Test

Demonstrates retrying an activity with a Dapr retry policy. Tool 2 raises a `ConnectionError` on its first two attempts and succeeds on the third. The agent's `tool_retry_policy` has Dapr retry the activity, without running tool 1 again.

```bash
cd examples/pydantic_ai
dapr run --app-id pydantic-ai-retry-test --resources-path ./resources -- python3 test_retry.py
```

You should see `TEST PASSED: Retry worked!` with tool 1 executed once, tool 2 three times, and tool 3 once.

Both tests drive the agent with a `FunctionModel` that calls the tools in order, so they're deterministic and need no API key. Replace it with any model to try them with an LLM.

### Simple Agent

A research assistant with three tools (`get_weather`, `search_web`, `get_datetime`), running on a real model. Its model is `openai:gpt-6.1-sol` unless you set `PYDANTIC_AI_MODEL`.

Pydantic AI's OpenAI models need the `openai` 3 SDK, which this repo's environment holds back, because `crewai` caps `openai` below 3. So run this example in its own virtual environment, with this repo's `diagrid` and Pydantic AI's OpenAI support:

```bash
cd examples/pydantic_ai
python3 -m venv .venv && source .venv/bin/activate
pip install "../..[pydantic_ai]" "pydantic-ai-slim[openai]"
export OPENAI_API_KEY=sk-...

dapr run --app-id pydantic-ai-agent --resources-path ./resources -- python3 simple_agent.py
```

To use another provider, install its Pydantic AI extra instead, such as `pydantic-ai-slim[anthropic]`, set its API key, and set `PYDANTIC_AI_MODEL`, such as `anthropic:claude-sonnet-5-5`.

## How It Works

```python
from dapr.ext.workflow import DaprWorkflowContext, WorkflowRuntime
from pydantic_ai import Agent
from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

agent = Agent(
    "openai:gpt-6.1-sol",
    name="research_assistant",  # Activity names start with it, so keep it stable.
    capabilities=[DaprWorkflowDurability()],
)


def research_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    return result.output


runtime = WorkflowRuntime()
runtime.register_workflow(research_workflow)
DaprWorkflowDurability.register_agent(agent, runtime)  # Before starting the runtime.
runtime.start()
```

1. The real Pydantic AI agent loop runs inside your workflow: instructions, dependencies, structured output, toolsets and MCP servers all work as they do outside Dapr.
2. Each model request and each tool call runs as its own activity, which Dapr checkpoints.
3. Parallel tool calls run as concurrent activities.
4. If the process crashes, Dapr replays the workflow from its history: completed activities return their recorded results instead of running again, and the activity that was running when the process died runs again.

The agent's own code that runs in the workflow, such as instruction functions, output validators and tools with `durable=False`, is replayed with it, so keep it deterministic and free of I/O. Activities can run more than once, so make tools with side effects idempotent.

## Approvals and Other Human Input

A tool that needs approval (`requires_approval=True`, or one that raises `ApprovalRequired` or `CallDeferred`) ends the run with `DeferredToolRequests` as its output. The workflow can then wait for a person through a Dapr external event, and run the agent again with their decision:

```python
from pydantic_ai import DeferredToolRequests, DeferredToolResults


def approval_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    if not isinstance(result.output, DeferredToolRequests):
        return result.output
    decision = yield ctx.wait_for_external_event("approval")
    approvals = {call.tool_call_id: decision["approved"] for call in result.output.approvals}
    resumed = yield from run_durable(
        ctx,
        lambda: agent.run(
            message_history=result.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals=approvals),
        ),
    )
    return resumed.output
```

Give the agent `output_type=[str, DeferredToolRequests]`, and send the decision with `DaprWorkflowClient().raise_workflow_event(instance_id, "approval", data={"approved": True})`. Pydantic AI's own waits for external events, such as a `HandleDeferredToolCalls` handler that takes a resume token, aren't supported in a Dapr workflow and raise a `UserError`.

## Secrets and Dependencies

Each activity's input holds the run's dependencies and its tool calls' arguments, secrets included, and Dapr stores it in the workflow's history in its state store, in plaintext. Give tools their credentials from the worker's environment or a [Dapr secret store](https://docs.dapr.io/developing-applications/building-blocks/secrets/), not through `deps` or tool arguments.

An argument typed as a Pydantic secret (`SecretStr`, `SecretBytes` or `Secret[T]`) is no exception. Those types mask a value where it's printed or dumped, but a tool's activity needs the value itself, so the value is what its input holds. The worker logs a warning the first time a tool gets a secret in its arguments.

## Running on Diagrid Catalyst

`DaprWorkflowAgentRunner` wraps the same capability with Diagrid's platform features: it registers the agent in the Catalyst agent registry, uses the `agent-memory` state store, serves the agent over HTTP with `serve()` and telemetry, and can be served on Amazon Bedrock AgentCore. It registers a workflow that runs the agent on a task, under the name Catalyst expects (`dapr.pydanticai.<Name>.workflow`):

```python
from diagrid.agent.pydantic_ai import DaprWorkflowAgentRunner

runner = DaprWorkflowAgentRunner(agent)  # The agent needs `DaprWorkflowDurability`.
runner.serve(port=8001)
```

The runner also needs the `agent-core` extra. Install it with your model provider's Pydantic AI extra:

```bash
pip install "diagrid[pydantic_ai,agent-core]" "pydantic-ai-slim[openai]"
```

## Upgrading from 0.5.5 or Earlier

Up to 0.5.5, `DaprWorkflowAgentRunner` ran an agent loop of its own. It now runs Pydantic AI's loop through `DaprWorkflowDurability`, on Pydantic AI 2.79 or later. The earlier API was removed without a deprecation period.

### Finish or Terminate Running Workflows First

The runner's workflow keeps its name, `dapr.pydanticai.<Name>.workflow`, but it takes a different input and schedules different activities: ones named after the agent, such as `weather-agent__model.request`, where it scheduled `call_llm_activity` and `execute_tool_activity`. So this version can't replay a workflow that the earlier one started. The workflow fails with a `NonDeterminismError` the next time Dapr runs it.

Before you deploy the upgrade, let the agent's running workflows complete, or terminate them:

```python
from dapr.ext.workflow import DaprWorkflowClient

DaprWorkflowClient().terminate_workflow(instance_id)
```

The workflows the runner started have instance IDs that start with `pydantic-ai-`, unless you passed it a `workflow_id`.

### What Changed in the Python API

- **Installation.** The `pydantic_ai` extra no longer installs `agent-core` or Pydantic AI's OpenAI support. The runner needs `diagrid[pydantic_ai,agent-core]` and your model provider's Pydantic AI extra, as in [Running on Diagrid Catalyst](#running-on-diagrid-catalyst).
- **`DaprWorkflowAgentRunner`.** The agent needs a `DaprWorkflowDurability` capability. `name` is now optional and defaults to the agent's name. `max_iterations` is gone, and Pydantic AI's own limit applies: 50 model requests a run. To set another limit, call the agent from a workflow of your own, with `agent.run(prompt, usage_limits=UsageLimits(request_limit=...))` in `run_durable`.
- **Failed runs.** A run that fails, or that reaches the request limit, now fails its workflow. Before, the workflow completed with the status `error` or `max_iterations_reached`.
- **`run_sync`.** It returns the agent's output as JSON, such as a string, or a dict for structured output. Before, it returned an `AgentWorkflowOutput`. It raises a `RuntimeError` when the workflow fails or is terminated.
- **`run_async`.** Its `workflow_completed` event no longer has `iterations`.
- **The workflow's output.** It's `{"final_response": ..., "status": "completed"}`, without `messages`, `iterations` and `error`.
- **Removed from `diagrid.agent.pydantic_ai`:**
  - `DaprMemoryStore`
  - the models `AgentConfig`, `AgentWorkflowInput`, `AgentWorkflowOutput`, `CallLlmInput`, `CallLlmOutput`, `ExecuteToolInput`, `ExecuteToolOutput`, `Message`, `MessageRole`, `ToolCall`, `ToolDefinition` and `ToolResult`
  - the workflow and its activities: `agent_workflow`, `call_llm_activity` and `execute_tool_activity`
  - the tool registry: `register_tool`, `get_registered_tool` and `clear_tool_registry`
  - the `models`, `state` and `workflow` modules that held them

```python
# Before
agent = Agent("openai:gpt-4o-mini", tools=[get_weather])
runner = DaprWorkflowAgentRunner(agent=agent, name="weather-agent", max_iterations=10)
answer = runner.run_sync("Weather in Tokyo?", session_id="s1").final_response

# After
agent = Agent(
    "openai:gpt-6.1-sol",
    name="weather-agent",
    tools=[get_weather],
    capabilities=[DaprWorkflowDurability()],
)
runner = DaprWorkflowAgentRunner(agent)
answer = runner.run_sync("Weather in Tokyo?", session_id="s1")
```
