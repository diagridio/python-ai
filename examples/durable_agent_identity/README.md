# DurableAgent Tool Calls as the User

A dapr-agents `DurableAgent` that starts its run on a user's behalf and calls an MCP
server as that user. It needs dapr-agents 1.2.0 or later, for `tool_call_headers`.

## How it works

Two public arguments do the wiring:

```python
mcp = MCPClient(persistent_connections=False)
await mcp.connect_streamable_http("tools", mcp_url())

agent = DurableAgent(
    ...,
    tools=mcp.get_all_tools(),
    tool_call_headers=session_tool_call_headers(mcp),
)

runner = AgentRunner(wf_client=workflow_client())
with acting_as(user_token):
    await runner.run(agent, {"task": "..."})
```

1. **Start the run as the user.** `workflow_client()` from `diagrid.identity.start`
   builds a `DaprWorkflowClient` with the start interceptor, and the runner starts
   the run on it inside `acting_as(token)`. The token goes to the sidecar as
   `StartInstance` metadata only: not in the workflow input, and not on the runner's
   later calls that wait on the run. The sidecar attaches a session grant to the run.
2. **Send the session on tool calls.** `session_tool_call_headers(mcp)` gives each
   `run_tool` activity the run's `x-diagrid-workflow-session` and
   `x-diagrid-workflow-execution` headers, which the MCP client sends to the sidecar.
   The sidecar exchanges them for a token minted for the MCP server, which never
   sees the user's token. It refuses an `MCPClient` with
   `persistent_connections=True`, so runs never share an MCP session.

A run started without a user has no session, so its tool calls carry no user
credential. MCP auto-discovery is off (`AgentMCPConfig(enabled=False)`), so every
tool comes from the `MCPClient` and goes out with the session.

The MCP server is reached through the sidecar's MCP route,
`<sidecar>/v1.0/diagrid/mcp/$MCP_SERVER$MCP_PATH` (`identity-tools` and `/mcp` by
default). `DAPR_API_TOKEN`, when set, is sent as `dapr-api-token`, which a
Catalyst-hosted sidecar requires. The LLM is dapr-agents' default, the sidecar's
conversation component. The task asks the agent to call a `whoami` tool, so the
server should offer one.

## Run it

```bash
uv sync --all-packages --extra agent-core --extra identity

cd examples/durable_agent_identity
USER_TOKEN=<the user's access token> diagrid dev run --id durable-agent-identity \
  -- python3 durable_agent.py
```

The token must come from the identity provider the project federates. Leave
`USER_TOKEN` unset to start the run with no user. Against an MCP server that
requires a user, the agent still starts and lists its tools, and only its tool
call is refused, with a 401 (see the note at the end).

### Against OneBox

To check the full path against a local control plane, give the project an MCP
server with `requireUser: true` in its identity block, named `identity-tools` or
named by `MCP_SERVER`, then:

```bash
onebox dev login
cd examples/durable_agent_identity
USER_TOKEN=<the user's access token> diagrid dev run --id durable-agent-identity \
  -- python3 durable_agent.py
```

Once the run starts, it should print the tool's answer for that user. Without
`USER_TOKEN`, the run starts too, and its answer reports the refused tool call, as
the note below explains.

The agent lists its tools once, at startup, before any run and with no user. The
sidecar lets that listing through without a user, even to a server with
`requireUser: true`, so the agent starts either way. What it refuses without a
user is the tool call: a run started with no user gets a 401 when it calls
`whoami`, and the agent's answer reports the error.
