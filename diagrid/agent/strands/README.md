# Diagrid Agent Strands Extension

This is the Diagrid Agent extension for Strands agents using Dapr Workflows.

This extension enables durable execution of Strands agents using Dapr Workflows.
Each tool execution in an agent runs as a separate Dapr Workflow activity, providing:

- **Fault tolerance**: Agents automatically resume from the last successful activity on failure
- **Durability**: Agent state is persisted and can survive process restarts
- **Observability**: Full visibility into agent execution through Dapr's workflow APIs

## Community

Have questions, hit a bug, or want to share what you're building? Join the [Diagrid Community Discord](https://diagrid.ws/diagrid-community) to connect with the team and other users.

## Installation

```bash
pip install "diagrid[strands]"
```

## Prerequisites

1. Dapr installed and initialized (`dapr init`)
2. A running Dapr sidecar (`dapr run` or Kubernetes)

## Quick Start

```python
from strands import Agent, tool
from diagrid.agent.strands import DurableAgent


@tool
def search(query: str) -> str:
    """Search the web."""
    return f"Results for {query}"


agent = Agent(
    model="us.amazon.nova-pro-v1:0",
    tools=[search],
)

durable = DurableAgent(agent, name="paper-searcher")
result = durable("Search for AI papers")
```

## Running with Dapr

```bash
dapr run --app-id strands-agent --dapr-grpc-port 50001 -- python3 your_script.py
```

## How It Works

The extension wraps Strands agent execution in a Dapr Workflow:

1. **DurableAgent**: Each tool call becomes a separate Dapr activity
2. **DaprAgentWorkflow**: Wraps an agent for workflow-based execution
3. **DaprWorkflowToolExecutor**: Custom executor that dispatches tools as activities
4. **DaprStateSessionManager**: Persists agent state to Dapr state stores

Each iteration of the agent loop is checkpointed, so if the process fails,
the workflow resumes from the last successful activity.

## MCP Servers

`mcp_client(name)` connects to an MCP server registered with Diagrid, through
the app's own sidecar. Give the agent one per server:

```python
from diagrid.agent.strands import DurableAgent, mcp_client

agent = Agent(
    model="us.amazon.nova-pro-v1:0",
    tools=[mcp_client("github"), mcp_client("jira")],
)
durable = DurableAgent(agent, name="triage")
```

Each MCP tool call then runs on a fresh client to that tool's own server and
acts as the run's user. Listing the tools happens when the agent is built, so
it carries no run's user. Needs `pip install "diagrid[strands,identity]"`.

This applies only when the agent runs through `DurableAgent`. Under the
whole-agent workflow (`DaprAgentWorkflow`), `mcp_client` tools run on their
shared client and do not act as the run's user.

For a server that is not behind the sidecar, pass
`mcp_client_factory=(DiagridIdentityAuth) -> MCPClient` instead. It builds the
client for every MCP tool not listed by `mcp_client`.

## Advanced Usage

Using the decorator pattern:

```python
from diagrid.agent.strands import dapr_agent_workflow


@dapr_agent_workflow(name="my_agent")
def create_agent() -> Agent:
    return Agent(model="us.amazon.nova-pro-v1:0", tools=[my_tool])


workflow = create_agent()
workflow.register(workflow_runtime)
```

State persistence:

```python
from diagrid.agent.strands import DaprStateSessionManager

session_manager = DaprStateSessionManager(
    store_name="agent-workflow",
    session_id="user-123",
)

agent = Agent(
    model="us.amazon.nova-pro-v1:0",
    hooks=[session_manager],
)
```

Running as the user:

```python
from diagrid.identity import acting_as

durable = DurableAgent(agent, name="paper-searcher", mcp_client_factory=factory)
durable.start()  # start the workflow worker now, before the first task

with acting_as(user_token):
    result = durable("Search for AI papers")
```

Inside `acting_as`, the run starts as that user and its MCP tool calls act as
them. Outside it, the run has no user. See
[`examples/strands/mcp_as_user.py`](https://github.com/diagridio/python-ai/blob/main/examples/strands/mcp_as_user.py).
