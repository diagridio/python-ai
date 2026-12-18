# Diagrid Agent Strands Extension Examples

## Prerequisites

Check the Dapr runtime version (1.17 or later) and activate the repo's virtual environment first. See [Shared prerequisites](../README.md#shared-prerequisites).

1. **Dapr** installed and initialized:
   ```bash
   dapr init
   ```

2. **Redis** running on localhost:6379:
   ```bash
   docker run -d --name redis -p 6379:6379 redis:latest
   ```

3. **Install dependencies** (from the repo root):
   ```bash
   uv sync --all-packages --extra strands
   ```

4. **OPENAI_API_KEY** environment variable set:
   ```bash
   export OPENAI_API_KEY=sk-...
   ```

## Running the Examples

### Simple Agent

A simple example demonstrating a Strands agent with tools running as a durable Dapr Workflow:

```bash
cd examples/strands
dapr run --app-id strands-agent --resources-path ./resources -- python3 simple_agent.py
```

The agent has three tools (`search_web`, `calculate`, `get_weather`) and responds to a weather/calculation query. Each LLM call and each tool call becomes a separate durable workflow activity.

### MCP Tool as the User

MCP tool calls that act as the caller of `GET /ask`. Run it against OneBox with
`diagrid dev run`: `dapr run` neither verifies users nor grants workflow sessions.

1. Register the MCP server with the project, then require a user on every tool
   call to it, so the sidecar refuses a tool call that carries none:

   ```bash
   diagrid mcpserver create identity-tools --project <project> --url <server URL>
   diagrid mcpserver access user-identity require identity-tools --project <project>
   ```

   Set `MCP_SERVER` if you name it something else, and `MCP_PATH` (default
   `/mcp`) if the server serves MCP on another path. The app reaches it through
   the sidecar at `<sidecar>/v1.0/diagrid/mcp/$MCP_SERVER$MCP_PATH`.
2. Set `OAUTH_ISSUER`, and `OAUTH_JWKS_URI` when the keys are not at
   `$OAUTH_ISSUER/jwks.json`, to the identity provider the project federates,
   and `OAUTH_AUDIENCE` to the `aud` claim it issues for this app. The app
   refuses to start with the issuer but no audience, which would accept a token
   the provider issued for any other app. A run starts as its caller only when
   that issuer is pinned; otherwise it starts with no user.
3. After `uv sync --all-packages --extra strands --extra identity`, start the app:

   ```bash
   diagrid dev run --id strands-mcp-user --app-port 8080 -- python3 mcp_as_user.py
   ```

4. Call the app directly, not through the sidecar, with the user's identity
   provider access token (not an ID token). The sidecar's inbound token exchange
   would replace it with a dataplane token, which the pinned issuer rejects. A
   call to `/ask` with no user gets 401. Only `/ask` needs a user: the
   middleware's `protected_paths` leaves the sidecar's own calls to the app,
   such as `/dapr/config` and health checks, unverified. The app listens on
   loopback only, so the token never leaves the machine over plain http; put
   TLS in front of it before exposing it anywhere else.

   ```bash
   curl -H "X-Diagrid-User-Token: <access token>" "http://127.0.0.1:8080/ask?task=Who+am+I"
   ```

The app runs each request with `durable(task)` inside
`acting_as_verified_caller(...)`. The run's start carries the caller's token to
the sidecar, which grants the run the caller's session, and each tool activity
calls `mcp_client_factory` with an auth bound to it. A `DurableAgent` called
outside `acting_as` starts its run with no user. When the sidecar refuses the
run's session, the tool call fails without retries and the model sees why as the
tool's error.

The first request lists the tools as its caller, because older sidecars refuse
a listing with no user. Newer sidecars allow listing tools with no user, but a
tool call always needs one. Once the tools are listed, it starts the agent's
workflow worker with `durable.start()`, so a run the worker resumes after a
restart finds the tools.
Until that first request, a restarted app resumes no runs.
Later callers reuse that list, and each of their tool calls is still authorized
as their own run's user. A `DurableAgent` is a single conversation, so the
example runs one request at a time and clears `agent.messages` before each run,
so one caller never sees another's turns.

### Crash Recovery Test

Demonstrates Dapr workflow durability by crashing the process mid-execution and resuming on restart:

```bash
# Clean up any previous test state first:
rm -f /tmp/strands_crash_test_state.json

# First run (will crash during tool 2):
dapr run --app-id strands-crash-test --resources-path ./resources -- python3 test_crash_recovery.py

# Second run (Dapr auto-resumes and completes):
dapr run --app-id strands-crash-test --resources-path ./resources -- python3 test_crash_recovery.py
```

The test creates an agent with 3 sequential tools. On the first run, it crashes during tool 2. On the second run, Dapr automatically resumes the workflow from where it left off and completes all 3 tools.

## Architecture

```
User Prompt
    |
    v
DaprWorkflowAgentRunner
    |
    v
START WORKFLOW: dapr.strands.<name>.workflow
    |
    +--> Activity: strands_call_model (get next action from the LLM)
    |         |
    |         v
    +--> Activity: strands_execute_tool (one per requested tool)
    |         |
    |         v
    +--> ... (loops until the model returns a final response)
    |
    v
Yield workflow events to caller
```

Each workflow activity is checkpointed by Dapr, providing durability guarantees.

## Conversation history

`DaprWorkflowAgentRunner` treats `session_id` as one conversation. A second
call with the same `session_id` sees the earlier turns, like repeated calls on
one plain Strands `Agent`. Use a new `session_id` to start fresh.

```python
runner.run_sync(task="My name is Ada.", session_id="chat-1")
runner.run_sync(task="What is my name?", session_id="chat-1")  # sees the first turn
```

- History is stored under `strands-<runner name>-<session_id>-messages`, so two
  runners with different names never share it.
- It is saved after each successful run and trimmed to the agent's
  `SlidingWindowConversationManager.window_size` (default 40).
- For durable memory, add a Dapr state store component named `agent-memory`
  (or pass `state_store=` to the runner). History then survives restarts and is
  shared between replicas:

  ```yaml
  apiVersion: dapr.io/v1alpha1
  kind: Component
  metadata:
    name: agent-memory
  spec:
    type: state.redis
    version: v1
    metadata:
      - name: redisHost
        value: "localhost:6379"
      - name: redisPassword
        value: ""
  ```

- Without a state store, history stays in the runner process and a warning is
  logged: it does not survive a restart and is not shared between replicas.
- The agent's own `messages` and any Strands session manager are not used by
  the runner.
- Callers that reuse one fixed `session_id` for unrelated tasks now carry
  history between those tasks.

`DurableAgent` is a single conversation, like `Agent`: each call starts from
`agent.messages` and writes the result back to it.
