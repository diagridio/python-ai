#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: A durable Pydantic AI agent on Dapr Workflows

The agent's model requests and tool calls run as Dapr Workflow activities, so
if the process crashes, the workflow resumes from its last completed activity.

Prerequisites:
    1. Dapr installed and initialized: dapr init
    2. Required packages: pip install "diagrid[pydantic_ai]" "pydantic-ai-slim[openai]"
    3. OPENAI_API_KEY environment variable set (or PYDANTIC_AI_MODEL set to
       another provider's model, with that provider's package and key)

Run with Dapr:
    dapr run --app-id pydantic-ai-agent --resources-path ./resources -- python3 simple_agent.py
"""

import os
import uuid
from datetime import datetime, timezone

from dapr.ext.workflow import (
    DaprWorkflowClient,
    DaprWorkflowContext,
    WorkflowRuntime,
    WorkflowStatus,
)
from pydantic_ai import Agent

from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

agent = Agent(
    os.environ.get("PYDANTIC_AI_MODEL", "openai:gpt-6.1-sol"),
    name="research_assistant",
    instructions=(
        "You are an expert research assistant with access to various information "
        "sources. You find and synthesize information to answer the user's question."
    ),
    capabilities=[DaprWorkflowDurability()],
)


@agent.tool_plain
def get_weather(city: str) -> str:
    """Get the current weather for a specified city."""
    weather_data = {
        "Tokyo": "Sunny, 22°C",
        "London": "Cloudy, 15°C",
        "New York": "Partly cloudy, 18°C",
        "Paris": "Rainy, 12°C",
    }
    return weather_data.get(city, f"Weather data not available for {city}")


@agent.tool_plain
def search_web(query: str) -> str:
    """Search the web for information on a given topic."""
    return f"Search results for '{query}': Found 10 relevant articles about {query}."


@agent.tool_plain
def get_datetime() -> str:
    """Get the current date and time in UTC."""
    # Tools run as activities, so they can read the clock: a replay reuses the recorded result.
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def research_workflow(ctx: DaprWorkflowContext, prompt: str):
    """The workflow: run the agent on the prompt and return its answer."""
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    return result.output


def main() -> None:
    runtime = WorkflowRuntime()
    runtime.register_workflow(research_workflow)
    # Register the agent's activities before starting the runtime.
    DaprWorkflowDurability.from_agent(agent).register(runtime)

    print("Starting Dapr Workflow runtime...")
    runtime.start()
    try:
        client = DaprWorkflowClient()
        instance_id = client.schedule_new_workflow(
            research_workflow,
            input=(
                "Find out the current weather in Tokyo and search for recent news "
                "about AI developments. Provide a brief summary."
            ),
            instance_id=f"research-{uuid.uuid4().hex[:8]}",
        )
        print(f"Workflow started: {instance_id}")

        state = client.wait_for_workflow_completion(instance_id, timeout_in_seconds=300)
        if state is None:
            print("Workflow not found")
        elif state.runtime_status == WorkflowStatus.COMPLETED:
            print("\nFinal response:")
            print("-" * 40)
            print(state.serialized_output)
        else:
            print(
                f"Workflow ended as {state.runtime_status.name}: {state.failure_details}"
            )
    finally:
        print("\nShutting down Dapr Workflow runtime...")
        runtime.shutdown()


if __name__ == "__main__":
    main()
