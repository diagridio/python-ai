# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Crash recovery for a durable Pydantic AI agent on Dapr Workflows.

This script:
1. Runs an agent whose model calls three tools in turn
2. Kills the process (os._exit) inside tool 2 on the first run, after tool 1's
   activity has completed
3. On the second run, Dapr resumes the workflow: tool 1 doesn't run again, and
   tool 2, which never reported a result, runs again

The model is a `FunctionModel` that calls the tools in order, so the demo is
deterministic and needs no API key. Swap in any model to try it with an LLM.

Usage:
    # Clean up any previous test state first:
    rm -f /tmp/pydantic_ai_crash_test_state.json

    # First run (crashes during tool 2):
    dapr run --app-id pydantic-ai-crash-test --resources-path ./resources -- python3 test_crash_recovery.py

    # Second run (Dapr resumes the workflow and completes it):
    dapr run --app-id pydantic-ai-crash-test --resources-path ./resources -- python3 test_crash_recovery.py
"""

import json
import os
import uuid
from pathlib import Path

from dapr.ext.workflow import (
    DaprWorkflowClient,
    DaprWorkflowContext,
    WorkflowRuntime,
    WorkflowStatus,
)
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

STATE_FILE = Path("/tmp/pydantic_ai_crash_test_state.json")
STEPS = ("step_one", "step_two", "step_three")


def log(msg: str) -> None:
    print(msg, flush=True)


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"run_count": 0, "workflow_id": None, "executed": []}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2))


state = load_state()
state["run_count"] += 1
save_state(state)


def call_steps_in_order(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call each tool in its own response, one after the other, then answer."""
    turn = (len(messages) - 1) // 2
    if turn < len(STEPS):
        return ModelResponse(parts=[ToolCallPart(STEPS[turn], {})])
    return ModelResponse(parts=[TextPart("All three steps completed.")])


agent = Agent(
    FunctionModel(call_steps_in_order),
    name="crash_recovery_agent",
    capabilities=[DaprWorkflowDurability()],
)


def record(step: str) -> None:
    state["executed"].append(step)
    save_state(state)
    log(f"\n>>> {step.upper()} EXECUTED (run #{state['run_count']})")


@agent.tool_plain
async def step_one() -> str:
    """The first step."""
    record("step_one")
    return "Step 1 done."


@agent.tool_plain
async def step_two() -> str:
    """The second step, which kills the process on the first run."""
    record("step_two")
    if state["run_count"] == 1:
        log(">>> CRASHING the process in step two (os._exit)")
        os._exit(1)
    return "Step 2 done."


@agent.tool_plain
async def step_three() -> str:
    """The third step."""
    record("step_three")
    return "Step 3 done."


def crash_recovery_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    return result.output


def main() -> None:
    log(
        f"\n{'=' * 60}\nCRASH RECOVERY TEST - Pydantic AI (run #{state['run_count']})\n{'=' * 60}"
    )

    runtime = WorkflowRuntime()
    runtime.register_workflow(crash_recovery_workflow)
    DaprWorkflowDurability.from_agent(agent).register(runtime)
    # Starting the runtime also picks up any workflow this app had in flight.
    runtime.start()
    try:
        client = DaprWorkflowClient()
        if state["workflow_id"] is None:
            state["workflow_id"] = f"pydantic-ai-crash-{uuid.uuid4().hex[:8]}"
            save_state(state)
            client.schedule_new_workflow(
                crash_recovery_workflow,
                input="Run all three steps.",
                instance_id=state["workflow_id"],
            )
            log(f"Workflow started: {state['workflow_id']}")
        else:
            log(f"Resuming workflow: {state['workflow_id']}")

        final = client.wait_for_workflow_completion(
            state["workflow_id"], timeout_in_seconds=120
        )
        print_verification(final)
    finally:
        runtime.shutdown()


def print_verification(final) -> None:
    executed = load_state()["executed"]
    log(f"\n{'=' * 60}\nVERIFICATION\n{'=' * 60}")
    log(f"Workflow status: {final.runtime_status.name if final else 'not found'}")
    log(f"Tool executions: {executed}")
    log("Expected:        ['step_one', 'step_two', 'step_two', 'step_three']")
    if (
        final is not None
        and final.runtime_status == WorkflowStatus.COMPLETED
        and executed == ["step_one", "step_two", "step_two", "step_three"]
    ):
        log("\n>>> TEST PASSED: Crash recovery worked!")
        log(">>> Step one completed before the crash, so it did not run again.")
        log(">>> Step two never reported a result, so Dapr ran it again.")
    else:
        log("\n>>> TEST FAILED: check the executions above.")


if __name__ == "__main__":
    main()
