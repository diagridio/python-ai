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

A two-node graph that lists an MCP server's tools and calls `whoami`, as the user who started the run. Run it with `diagrid dev run` against a Catalyst project: a plain `dapr run` sidecar neither verifies users nor grants workflow sessions. It needs the `identity` extra as well:

```bash
uv sync --all-packages --extra langgraph --extra identity
```

1. Serve `mcp_server.py` (`python3 mcp_server.py`, on `$APP_PORT`, default 8000) and make it reachable from Catalyst: it listens on loopback only, so put a tunnel or a TLS proxy in front of it. Then register it, let the agent call its tools, and require a user on every call, so the sidecar refuses a call that carries none:

   ```bash
   diagrid mcpserver create langgraph-tools --project <project> --url <server URL>
   diagrid mcpserver access grant langgraph-tools --project <project> --caller langgraph-mcp --allow-tools add,shout,whoami
   diagrid mcpserver access user-identity require langgraph-tools --project <project>
   ```

   `<server URL>` is the server's base URL: the agent calls `<sidecar>/v1.0/diagrid/mcp/langgraph-tools/mcp`, and the sidecar forwards the `/mcp` path to it. The server answers MCP at `/` as well, because Catalyst checks its readiness by posting to the base URL itself. Set `MCP_SERVER_NAME` if you register it under another name, or `MCP_URL` to give the whole endpoint, which must still be on this app's sidecar: the session and `dapr-api-token` go nowhere else. `DAPR_API_TOKEN`, when set, is sent as `dapr-api-token`, which a hosted sidecar requires.

   The tunnel URL itself is unauthenticated: anyone who has it can call `mcp_server.py` directly and skip the sidecar, so `user-identity require` does not apply to them, and `whoami` reports whatever unsigned token they send. Keep the URL private, limit the tunnel or proxy to Catalyst's traffic where it allows that, and in a real server verify `X-Diagrid-User-Token` with `OAuthMiddleware` from `diagrid.identity.asgi`. The example also turns off the MCP SDK's DNS-rebinding check, because the tunnel delivers calls with its own hostname in `Host`; a real server should keep the check and list that hostname in `TransportSecuritySettings.allowed_hosts`.

2. Get the user's access token (not an ID token) from the identity provider the project federates, for example `diagrid auth print-access-token` when it federates the Diagrid sign-in. It must not be a Microsoft Graph token, and it must be under two hours old when the run starts.

3. Start the agent with that token in `USER_TOKEN`. It exits with an error if `USER_TOKEN` is unset.

   ```bash
   cd examples/langgraph
   USER_TOKEN=$(diagrid auth print-access-token) diagrid dev run --id langgraph-mcp -- python3 mcp_agent.py
   ```

It worked when the `whoami` call reports the token's user, for example `[call_tool] whoami -> unverified sub=<your user> iss=<issuer>`, where `iss` is whoever minted the token the sidecar forwarded. A call that reached the server with no user reports `no user: the call carried no user token`; with `user-identity require` set, the sidecar refuses it before then, and the run's output carries the error.

How it works:

- `main()` runs the graph inside `acting_as(token)` from `diagrid.identity`. The runner's workflow client carries the start interceptor from `diagrid.identity.start`, so the run's start sends the token to the sidecar as `StartInstance` metadata, never in the workflow input, and the sidecar grants the run that user's session.
- `sidecar_connection(url)` from `diagrid.agent.langgraph.mcp` is a streamable-HTTP connection whose `httpx_client_factory` builds the identity client from `diagrid.identity.http`. Each node activity runs under the run's workflow session, and that client sends the session to the sidecar's origin only. A redirect to any other origin goes without it.
- Each node calls `load_run_tools(connection)` itself, on every run. The tool list is fetched under the run's session, so it is that user's list. Never cache it at module level or share it between runs.
- The sidecar forwards the user to the MCP server in `X-Diagrid-User-Token`. `whoami` decodes that token's claims without checking its signature, to show who arrived; that is for the demo only, and a real server verifies the token first, for example with `OAuthMiddleware` from `diagrid.identity.asgi`.
- If the sidecar refuses the session (expired, or no session for the run), the node fails without retries and the run's output carries the error.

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
