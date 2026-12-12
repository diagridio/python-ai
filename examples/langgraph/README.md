# Diagrid Agent LangGraph Examples

## Prerequisites

Check the Dapr runtime version (1.17 or later) and activate the repo's virtual environment first. See [Shared prerequisites](../README.md#shared-prerequisites).

1. **Dapr** [running locally](https://docs.dapr.io/getting-started/install-dapr-cli/):
   ```bash
   dapr init
   ```

2. **Install dependencies** (from the repo root):
   ```bash
   uv sync --all-packages --extra langgraph
   ```

## Running the Examples

### Simple Graph Example

A basic example demonstrating a linear graph with two nodes:

```bash
cd examples/langgraph
dapr run --app-id langgraph-simple --resources-path ./resources -- python3 simple_graph.py
```

### Conditional Routing Example

Demonstrates conditional edges based on state:

```bash
cd examples/langgraph
dapr run --app-id langgraph-conditional --resources-path ./resources -- python3 conditional_graph.py
```

### ReAct Agent Example

A more complex example showing a ReAct-style agent with tool execution:

```bash
cd examples/langgraph
dapr run --app-id langgraph-react --resources-path ./resources -- python3 react_agent.py
```

### MCP Tools Example

A two-node graph that lists an MCP server's tools and calls one, as the user who started the run. It needs the `identity` extra as well:

```bash
uv sync --all-packages --extra langgraph --extra identity
```

Start the MCP server, then the agent, each with its own sidecar:

```bash
cd examples/langgraph
dapr run --app-id mcp-tools --app-port 8000 -- python3 mcp_server.py

# in a second terminal
dapr run --app-id langgraph-mcp --resources-path ./resources -- python3 mcp_agent.py
```

The agent reaches the server through its own sidecar, at `<sidecar>/v1.0/invoke/mcp-tools/method/mcp`. Set `MCP_APP_ID` if the server has another app ID, or `MCP_URL` to give the whole endpoint, which must still be on this app's sidecar: the session and `dapr-api-token` go nowhere else. `DAPR_API_TOKEN`, when set, is sent as `dapr-api-token`, which a hosted sidecar requires.

How it works:

- `sidecar_connection(url)` from `diagrid.agent.langgraph.mcp` is a streamable-HTTP connection whose `httpx_client_factory` builds the identity client from `diagrid.identity.http`. Each node activity runs under the run's workflow session, and that client sends the session to the sidecar's origin only. A redirect to any other origin goes without it.
- Each node calls `load_run_tools(connection)` itself, on every run. The tool list is fetched under the run's session, so it is that user's list. Never cache it at module level or share it between runs.
- If the sidecar refuses the session (expired, or no session for the run), the node fails without retries and the run's output carries the error.

A run carries a session only when a Catalyst sidecar started it on a user's behalf. Started as above, on a plain `dapr run` sidecar, it has none, so the example still works but its calls carry no identity.

### Crash Recovery Test

Demonstrates Dapr Workflow fault tolerance by simulating a process crash mid-execution. The test creates a 3-node graph, crashes during node 2 on the first run, and verifies that Dapr automatically resumes and completes the workflow on the second run.

```bash
# Clean up any previous test state
rm -f /tmp/langgraph_crash_test_state.json

# First run (will crash during node 2):
cd examples/langgraph
dapr run --app-id langgraph-crash-test --resources-path ./resources -- python3 test_crash_recovery.py

# Second run (Dapr auto-resumes and completes):
dapr run --app-id langgraph-crash-test --resources-path ./resources -- python3 test_crash_recovery.py
```

On the second run you should see `TEST PASSED: Crash recovery worked!` confirming that the workflow resumed from where it left off.

## What It Does

The examples demonstrate how LangGraph nodes are executed as durable Dapr Workflow activities:

1. Each node function becomes a separate Dapr activity
2. State (channel values) is serialized and passed between activities
3. The workflow orchestrates the Pregel execution loop
4. If the process crashes, execution resumes from the last completed node

## Architecture

```
User Input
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

Each activity is checkpointed by Dapr, providing durability guarantees.
