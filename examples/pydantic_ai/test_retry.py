# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Activity retries for a durable Pydantic AI agent on Dapr Workflows.

This script:
1. Runs an agent whose model calls three tools in turn
2. Tool 2 raises a ConnectionError on its first two attempts, then succeeds
3. The agent's tool retry policy (3 attempts) has Dapr retry the activity
4. The workflow completes, and tool 1 is not run again

The model is a `FunctionModel` that calls the tools in order, so the demo is
deterministic and needs no API key. Swap in any model to try it with an LLM.

Usage:
    dapr run --app-id pydantic-ai-retry-test --resources-path ./resources -- python3 test_retry.py
"""

import threading
import uuid
from datetime import timedelta

from dapr.ext.workflow import (
    DaprWorkflowClient,
    DaprWorkflowContext,
    RetryPolicy,
    WorkflowRuntime,
    WorkflowStatus,
)
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

STEPS = ("step_one", "step_two", "step_three")
_lock = threading.Lock()
counts = {step: 0 for step in STEPS}


def log(msg: str) -> None:
    print(msg, flush=True)


def call_steps_in_order(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    """Call each tool in its own response, one after the other, then answer."""
    turn = (len(messages) - 1) // 2
    if turn < len(STEPS):
        return ModelResponse(parts=[ToolCallPart(STEPS[turn], {})])
    return ModelResponse(parts=[TextPart("All three steps completed.")])


agent = Agent(
    FunctionModel(call_steps_in_order),
    name="retry_agent",
    capabilities=[
        DaprWorkflowDurability(
            # Retry a failed tool activity up to 3 attempts, 1s apart, then 2s.
            tool_retry_policy=RetryPolicy(
                first_retry_interval=timedelta(seconds=1),
                max_number_of_attempts=3,
                backoff_coefficient=2.0,
            )
        )
    ],
)


def record(step: str) -> int:
    with _lock:
        counts[step] += 1
        log(f"\n>>> {step.upper()} EXECUTING (attempt #{counts[step]})")
        return counts[step]


@agent.tool_plain
async def step_one() -> str:
    """The first step."""
    record("step_one")
    return "Step 1 done."


@agent.tool_plain
async def step_two() -> str:
    """The second step, which fails on its first two attempts."""
    attempt = record("step_two")
    if attempt <= 2:
        log(f">>> STEP_TWO: raising ConnectionError (attempt {attempt}/3)")
        raise ConnectionError(f"Simulated transient failure (attempt {attempt})")
    return "Step 2 done."


@agent.tool_plain
async def step_three() -> str:
    """The third step."""
    record("step_three")
    return "Step 3 done."


def retry_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    return result.output


def main() -> None:
    log(f"\n{'=' * 60}\nRETRY TEST - Pydantic AI\n{'=' * 60}")
    log("Step two fails on attempts 1 and 2, and succeeds on attempt 3")

    runtime = WorkflowRuntime()
    runtime.register_workflow(retry_workflow)
    DaprWorkflowDurability.from_agent(agent).register(runtime)
    runtime.start()
    try:
        client = DaprWorkflowClient()
        instance_id = client.schedule_new_workflow(
            retry_workflow,
            input="Run all three steps.",
            instance_id=f"pydantic-ai-retry-{uuid.uuid4().hex[:8]}",
        )
        final = client.wait_for_workflow_completion(instance_id, timeout_in_seconds=120)
    finally:
        runtime.shutdown()

    log(f"\n{'=' * 60}\nVERIFICATION\n{'=' * 60}")
    log(f"Workflow status: {final.runtime_status.name if final else 'not found'}")
    log(f"Step one executions:   {counts['step_one']} (expected: 1)")
    log(
        f"Step two executions:   {counts['step_two']} (expected: 3 = 2 failures + 1 success)"
    )
    log(f"Step three executions: {counts['step_three']} (expected: 1)")
    if (
        final is not None
        and final.runtime_status == WorkflowStatus.COMPLETED
        and counts == {"step_one": 1, "step_two": 3, "step_three": 1}
    ):
        log("\n>>> TEST PASSED: Retry worked!")
        log(">>> Dapr retried step two's activity, and step one did not run again.")
    else:
        log("\n>>> TEST FAILED: check the execution counts above.")


if __name__ == "__main__":
    main()
