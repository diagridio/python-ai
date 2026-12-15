# Diagrid CrewAI Extension Examples

## Prerequisites

Check the Dapr runtime version (1.17 or later) and activate the repo's virtual environment first. See [Shared prerequisites](../README.md#shared-prerequisites).

1. **Dapr** [running locally](https://docs.dapr.io/getting-started/install-dapr-cli/):
   ```bash
   dapr init
   ```

2. **OpenAI API Key** set in environment:
   ```bash
   export OPENAI_API_KEY=your-api-key
   ```

3. **Install dependencies** (from the repo root):
   ```bash
   uv sync --all-packages --extra crewai
   ```

## Running the Examples

### Simple Agent Example

A basic example demonstrating a CrewAI agent with tools running as durable Dapr Workflow activities:

```bash
cd examples/crewai
dapr run --app-id crewai-agent --resources-path ./resources -- python3 simple_agent.py
```

The agent has three tools (`get_weather`, `search_web`, `get_datetime`) and responds to a weather/news query. Each tool call becomes a separate durable activity.

### Crash Recovery Test

Demonstrates Dapr Workflow fault tolerance by simulating a process crash mid-execution. The test creates an agent with three sequential tools, crashes the process during tool 2 on the first run, and verifies that Dapr automatically resumes and completes the workflow on the second run.

```bash
# Clean up any previous test state
rm -f /tmp/crewai_crash_test_state.json

# First run (will crash during tool 2):
cd examples/crewai
dapr run --app-id crewai-crash-test --resources-path ./resources -- python3 test_crash_recovery.py

# Second run (Dapr auto-resumes and completes):
dapr run --app-id crewai-crash-test --resources-path ./resources -- python3 test_crash_recovery.py
```

On the second run you should see `TEST PASSED: Crash recovery worked!` confirming that the workflow resumed from where it left off.

### MCP Tool as the User

`mcp_user_agent.py` runs an agent whose `mcps` list holds an `MCPServerHTTP` for the MCP server from the LangGraph example, `../langgraph/mcp_server.py`, and asks it to call `whoami` as the user who started the run. Run it with `diagrid dev run` against a Catalyst project: a plain `dapr run` sidecar neither verifies users nor grants workflow sessions. The `crewai` extra includes the `identity` extra it needs:

```bash
uv sync --all-packages --extra crewai
```

1. Serve, register and require a user on the server as in step 1 of the LangGraph example's [MCP Tools Example](../langgraph/README.md#mcp-tools-example), then let this agent call its tools too:

   ```bash
   diagrid mcpserver access grant langgraph-tools --project <project> --caller crewai-mcp-agent --allow-tools add,shout,whoami
   ```

   The agent calls `<sidecar>/v1.0/diagrid/mcp/langgraph-tools/mcp`. Set `MCP_SERVER_NAME` if you registered the server under another name, or `MCP_URL` to give the whole endpoint, which must still be on this app's sidecar: session headers go nowhere else.

2. Get the user's access token (not an ID token) from the identity provider the project federates, for example `diagrid auth print-access-token` when it federates the Diagrid sign-in. It must not be a Microsoft Graph token, and it must be under two hours old when the run starts.

3. Start the agent with that token in `USER_TOKEN`. It exits with an error if `USER_TOKEN` is unset.

   ```bash
   cd examples/crewai
   USER_TOKEN=$(diagrid auth print-access-token) diagrid dev run --id crewai-mcp-agent -- python3 mcp_user_agent.py
   ```

It worked when the final response reports the token's user, for example `unverified sub=<your user> iss=<issuer>`. With `user-identity require` set, a run with no user gets no tools from the server, and a tool call the sidecar refuses reaches the model as the tool's error.

How it works:

- `main()` runs the agent inside `acting_as(token)` from `diagrid.identity`. The runner's workflow client sends the token to the sidecar with the run's start, never in the workflow input, and the sidecar grants the run that user's session.
- Each MCP tool call runs in `execute_tool_activity`, scheduled with `SESSION_PROPAGATION`. Every call opens its own MCP client on the identity HTTP client, which adds the run's `x-diagrid-workflow-session` and `x-diagrid-workflow-execution` headers, and the sidecar forwards the user to the server in `X-Diagrid-User-Token`. The config you pass is never changed, credential headers set on it are dropped, and concurrent runs never share a client. `DAPR_API_TOKEN`, when set, is sent as `dapr-api-token`, which a hosted sidecar requires, and only when the MCP URL is on the sidecar. Unlike the session headers, the integration does not strip it from requests to other hosts, and it follows a redirect the sidecar's response gives to another host.
- A run with no user sends neither header.
- When the sidecar refuses the run's session, the activity fails without a retry and the model sees why as the tool's error. Any other 401 or 403 is an ordinary tool failure.
- An `MCPServerSSE` call opens its event stream first and then posts each message to the endpoint the server names on that stream, on the sidecar's origin. A stock SSE server names that endpoint on its own root (`/messages/?session_id=…`), so behind service invocation (`/v1.0/invoke/<app-id>/method/sse`) the endpoint is moved under the same route before any message is posted. The sidecar's MCP route cannot reach such an endpoint, so an SSE server reached through it fails at connect with an error that says so, unless the server already names its endpoint under that route; reach SSE servers with service invocation. A connect also fails when the endpoint is on another origin, or when a server behind either route sends its stream compressed or names no endpoint in the stream's first 64 KiB. mcp's SSE client logs and drops an error on a message post, so a session refused there shows up as an ordinary tool failure after the 30-second MCP timeout.
- Session headers go only to the sidecar: an `MCPServerHTTP` or `MCPServerSSE` URL on another host gets none, and neither does a redirect off the sidecar. This covers only the session headers, not `dapr-api-token`.
- Only `MCPServerHTTP` and `MCPServerSSE` entries in `mcps` are used. Stdio servers and string references are skipped with a warning, since they cannot carry the run's session. The tools of the HTTP and SSE servers are listed in `call_llm_activity`, also under the run's session, never at startup, so the model sees the tools the server shows that user, and a server that requires a user needs no user-less listing. A server that refuses the listing, as one that requires a user does for a run without one, adds no tools to that run.
- A run lists once per replica, on its first LLM call, and reuses that listing for later turns; a tool call is listed again only when it names a tool the stored listing lacks. `cache_tools_list` is ignored, because CrewAI's cache is keyed by URL alone and would show one user's tools to another.
- A run can call only tools its own listing showed, never one another run's listing registered on the same replica. The listing is not an access check, though: the MCP server must still authorize every tool call itself, and `whoami` decodes the forwarded token without checking its signature, for the demo only.

## What It Does

The examples demonstrate how CrewAI tool executions are run as durable Dapr Workflow activities:

1. Each tool call becomes a separate Dapr activity
2. The LLM call itself is also a durable activity
3. Conversation state (messages) is serialized and passed between activities
4. The workflow orchestrates the agent loop (call LLM -> execute tools -> repeat)
5. If the process crashes, execution resumes from the last completed activity

## Architecture

```
User Input (Task)
    |
    v
DaprWorkflowAgentRunner
    |
    v
START WORKFLOW: dapr.crewai.<name>.workflow
    |
    +--> Activity: call_llm_activity (get next action from LLM)
    |         |
    |         v
    +--> Activity: execute_tool_activity (tool call 1)
    +--> Activity: execute_tool_activity (tool call 2)
    |         |
    |         v
    +--> Activity: call_llm_activity (get next action)
    |         |
    |         v
    +--> ... (continues until final response)
    |
    v
Return final response
```

Each activity is checkpointed by Dapr, providing durability guarantees.
