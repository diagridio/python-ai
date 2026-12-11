# Diagrid Agent LangGraph

Durable execution of LangGraph graphs using Dapr Workflows.

This package enables durable execution of LangGraph graphs using Dapr Workflows.
Each node execution in a graph runs as a separate Dapr Workflow activity, providing:

- **Fault tolerance**: Graphs automatically resume from the last successful node on failure
- **Durability**: Graph state is persisted and can survive process restarts
- **Observability**: Full visibility into graph execution through Dapr's workflow APIs

## Community

Have questions, hit a bug, or want to share what you're building? Join the [Diagrid Community Discord](https://diagrid.ws/diagrid-community) to connect with the team and other users.

## Installation

```bash
pip install "diagrid[langgraph]"
```

## Quick Start

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from diagrid.agent.langgraph import DaprWorkflowGraphRunner

# Define your state
class State(TypedDict):
    messages: list[str]
    count: int

# Define node functions
def process_node(state: State) -> dict:
    return {
        "messages": state["messages"] + ["processed"],
        "count": state["count"] + 1
    }

def validate_node(state: State) -> dict:
    return {"messages": state["messages"] + ["validated"]}

# Build the graph
graph = StateGraph(State)
graph.add_node("process", process_node)
graph.add_node("validate", validate_node)
graph.add_edge(START, "process")
graph.add_edge("process", "validate")
graph.add_edge("validate", END)
compiled = graph.compile()

# Run with Dapr Workflows
runner = DaprWorkflowGraphRunner(graph=compiled, name="my-graph")
runner.start()

try:
    result = runner.invoke(
        input={"messages": ["start"], "count": 0},
        thread_id="my-thread-123",
    )
    print(result)
    # Output: {"messages": ["start", "processed", "validated"], "count": 1}
finally:
    runner.shutdown()
```

## Async Usage

```python
import asyncio

async def main():
    runner = DaprWorkflowGraphRunner(graph=compiled, name="my-graph")
    runner.start()

    try:
        async for event in runner.run_async(
            input={"messages": ["start"], "count": 0},
            thread_id="my-thread-123",
        ):
            print(f"Event: {event['type']}")
            if event["type"] == "workflow_completed":
                print(f"Output: {event['output']}")
    finally:
        runner.shutdown()

asyncio.run(main())
```

## Serving over HTTP

`runner.serve(port=5001)` starts the workflow runtime and a FastAPI app with
these routes:

| Route | Purpose |
|---|---|
| `POST /agent/run` | Run the graph and return its result |
| `GET /agent/run/{workflow_id}` | Status of a run |
| `GET /`, `GET /healthz` | Health checks: return `200 {"status": "ok"}` once startup has finished, and `503` after the runner shuts down |

Point your platform's health probe at `GET /` or `GET /healthz`.

## Architecture

```text
User's LangGraph
      |
      v
DaprWorkflowGraphRunner
      |
      v
START WORKFLOW: dapr.langgraph.<name>.workflow
      |
      +--> Activity: execute_node_activity (node_a)
      |         |
      |         v
      +--> Activity: execute_node_activity (node_b)
      |         |
      |         v
      +--> ... (continues until END)
      |
      v
Return final state
```

Each node execution is a durable Dapr Workflow activity with:
- Automatic retries on failure
- State persistence between activities
- Full observability through Dapr APIs

## Requirements

- Python >= 3.11
- Dapr >= 1.17.3
- LangGraph >= 1.1.10
- Running Dapr sidecar

## Links

- [LangGraph](https://langchain-ai.github.io/langgraph/)
- [Dapr](https://dapr.io/)
