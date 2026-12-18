# diagrid: durable execution for Python AI agents

Durable execution for Python AI agents on [Dapr Workflows](https://docs.dapr.io/developing-applications/building-blocks/workflow/), with [Diagrid](https://www.diagrid.io/catalyst).

[![PyPI version](https://img.shields.io/pypi/v/diagrid)](https://pypi.org/project/diagrid/)
[![Python versions](https://img.shields.io/pypi/pyversions/diagrid)](https://pypi.org/project/diagrid/)
[![License](https://img.shields.io/badge/license-BSL--1.1-blue)](https://github.com/diagridio/python-ai/blob/main/LICENSE.md)
[![Build](https://github.com/diagridio/python-ai/actions/workflows/build.yaml/badge.svg?branch=main)](https://github.com/diagridio/python-ai/actions/workflows/build.yaml)

**Make your AI agents resilient to failure and outages.** The `diagrid` package is an extension SDK for the open-source [Dapr](https://github.com/dapr/dapr) project for building durable, fault-tolerant AI agents. It wraps popular agent frameworks in Dapr Workflows, so agents recover from failures, persist state across restarts, and scale out.

Get started with [Diagrid for free](https://diagrid.ws/get-catalyst). Diagrid has a permanent free tier.

Related SDKs: [TypeScript](https://github.com/diagridio/typescript-ai) · [.NET](https://github.com/diagridio/dotnet-ai) · [Go](https://github.com/diagridio/go-ai) · [Java](https://github.com/diagridio/java-ai) · [Rust](https://github.com/diagridio/rust-ai)

## Features

- **Multi-Framework Support:** Native integrations for LangGraph, CrewAI, Google ADK, Strands, PydanticAI, OpenAI Agents, Claude Agent SDK, LangChain, Smolagents, LangChain Deep Agents, and HolmesGPT.
- **Durability:** Agent state is automatically persisted in the database of your choice. If your process crashes, the agent resumes from the last successful step.
- **Fault Tolerance:** Built-in retries and error handling powered by Dapr.
- **Observability:** Deep insights into agent execution, tool calls, and state transitions.

## Installation

Requires Python 3.11, 3.12 or 3.13.

Install the base package along with the extension for your chosen framework:

```bash
# For LangGraph
pip install "diagrid[langgraph]"

# For CrewAI
pip install "diagrid[crewai]"

# For Google ADK
pip install "diagrid[adk]"

# For Strands
pip install "diagrid[strands]"

# For Pydantic AI, plus the Pydantic AI extra of your model provider, such as
# [openai], [anthropic] or [google] (or the full `pydantic-ai`, which has them all)
pip install "diagrid[pydantic_ai]" "pydantic-ai-slim[openai]"

# For Pydantic AI with DaprWorkflowAgentRunner, which also needs agent-core
pip install "diagrid[pydantic_ai,agent-core]" "pydantic-ai-slim[openai]"

# For OpenAI Agents
pip install "diagrid[openai_agents]"

# For LangChain Deep Agents
pip install "diagrid[deepagents]"

# For Claude Agent SDK
pip install "diagrid[claude_agents]"

# For LangChain
pip install "diagrid[langchain]"

# For Smolagents
pip install "diagrid[smolagents]"

# To serve any of the above on Amazon Bedrock AgentCore Runtime
pip install "diagrid[awsbedrock,strands]"

# For HolmesGPT (install in a dedicated environment — see note below)
pip install "diagrid[holmesgpt]"
```

> **Note:** `diagrid[holmesgpt]` is intentionally not part of `diagrid[all]`. HolmesGPT ships strict pins on `fastapi`, `uvicorn`, `cachetools`, `mcp`, and `httpx[socks]` that conflict with the looser constraints used by the other agent extras. Install it in its own environment.

> **Note:** Pydantic AI's OpenAI models need the `openai` 3 SDK, but CrewAI needs `openai` below 3, so `pydantic-ai-slim[openai]` can't be installed next to `diagrid[crewai]` or `diagrid[all]`, which includes it. Give a Pydantic AI agent on OpenAI models an environment of its own, or use another model provider, such as Anthropic or Google.

> **Upgrading a Pydantic AI agent from 0.6.0 or earlier:** let its running workflows complete, or terminate them, before you deploy the upgrade. The integration now runs on Pydantic AI's durable execution API. Its workflow keeps its name but schedules different activities, so a workflow that the earlier version started fails when it's replayed. The earlier Python API was removed too. See [Upgrading from 0.6.0 or Earlier](https://github.com/diagridio/python-ai/blob/main/examples/pydantic_ai/README.md#upgrading-from-060-or-earlier).

## Quickstart

A LangGraph graph whose nodes each run as a durable Dapr Workflow activity, trimmed from [`examples/langgraph/simple_graph.py`](https://github.com/diagridio/python-ai/blob/main/examples/langgraph/simple_graph.py):

```python
from typing import List, TypedDict
from langgraph.graph import StateGraph, START, END
from diagrid.agent.langgraph import DaprWorkflowGraphRunner
class State(TypedDict):
    messages: List[str]
def process_node(state: State) -> dict:
    return {"messages": state["messages"] + ["processed by node A"]}
graph = StateGraph(State)
graph.add_node("process", process_node)
graph.add_edge(START, "process")
graph.add_edge("process", END)
runner = DaprWorkflowGraphRunner(graph=graph.compile(), name="simple_graph")
runner.start()
print(runner.invoke(input={"messages": ["initial message"]}, thread_id="simple-example-001"))
runner.shutdown()
```

Save it as `simple_graph.py` and run it next to a Dapr sidecar with a state store, as the [LangGraph examples](https://github.com/diagridio/python-ai/tree/main/examples/langgraph) do. Copy [`examples/langgraph/resources/`](https://github.com/diagridio/python-ai/tree/main/examples/langgraph/resources) next to it, make sure Redis is running on `localhost:6379` (the `dapr init` default), then run:

```bash
dapr run --app-id langgraph-simple --resources-path ./resources -- python3 simple_graph.py
```

## How It Works

This SDK leverages [Dapr Workflows](https://docs.dapr.io/developing-applications/building-blocks/workflow/) to orchestrate agent execution.
1.  **Orchestration:** The agent's control loop is modeled as a workflow.
2.  **Activities:** Each tool execution or LLM call is modeled as a durable activity.
3.  **State Store:** Dapr saves the workflow state to a configured state store (e.g., Redis, CosmosDB) after every step.

Your code can run anywhere (local machine, Kubernetes, EC2, etc.) while the fully managed workflow engine takes care of the agent's execution state, making it crash-proof and resilient to any outage or failure.

## Examples & Quickstarts

Two paths to your first running agent:

- **Managed quickstart templates** — `diagridpy init my-project --framework langgraph` bootstraps a Diagrid project, local kind cluster, Helm chart, and framework template in one command. Templates are cloned from [`diagrid-labs/diagrid-quickstarts`](https://github.com/diagrid-labs/diagrid-quickstarts).
- **In-repo code samples** — clone this repo and run any framework's example directly. See [`examples/`](https://github.com/diagridio/python-ai/tree/main/examples) for the index, or jump straight to a framework: [`langgraph`](https://github.com/diagridio/python-ai/tree/main/examples/langgraph), [`crewai`](https://github.com/diagridio/python-ai/tree/main/examples/crewai), [`adk`](https://github.com/diagridio/python-ai/tree/main/examples/adk), [`strands`](https://github.com/diagridio/python-ai/tree/main/examples/strands), [`openai_agents`](https://github.com/diagridio/python-ai/tree/main/examples/openai_agents), [`claude_agents`](https://github.com/diagridio/python-ai/tree/main/examples/claude_agents), [`pydantic_ai`](https://github.com/diagridio/python-ai/tree/main/examples/pydantic_ai), [`deepagents`](https://github.com/diagridio/python-ai/tree/main/examples/deepagents), [`langchain`](https://github.com/diagridio/python-ai/tree/main/examples/langchain), [`smolagents`](https://github.com/diagridio/python-ai/tree/main/examples/smolagents), [`holmesgpt`](https://github.com/diagridio/python-ai/tree/main/examples/holmesgpt).

## Getting Started with Diagrid

Diagrid is a fully managed workflow engine for AI agents, built on the open-source CNCF Dapr Workflow project. It's the easiest way to test the different agentic integrations for free.

See [quickstarts](https://docs.diagrid.io/getting-started/quickstarts/ai-agents/) to get started in less than 5 minutes.

## Verified identity

Diagrid signs the calling user's identity into an `X-Diagrid-User-Token` header on
every inbound request. `diagrid.identity` verifies it before your handler runs, and
puts it back on the calls your agent makes on the caller's behalf.

```bash
pip install "diagrid[identity]"
```

A few lines wire it up:

```python
from diagrid.identity import OAuthConfig
from diagrid.identity.asgi import OAuthMiddleware

app.add_middleware(
    OAuthMiddleware,
    config=OAuthConfig(scopes={"agent.invoke"}),
    protected_paths={"/invoke"},
)
```

`protected_paths` lists the routes that need a user. The Dapr sidecar calls the app itself, at `/dapr/config`, health checks and actor routes, with no user token, so every other path passes through unverified. Leave it out and every request is verified, which refuses the sidecar's own calls. Paths are literal, not route templates or wildcards.

An app with route templates such as `/users/{user_id}` passes `exempt_paths` instead: every request is verified except those under one of its entries, each matching that path and every path below it, so `exempt_paths={"/dapr", "/actors", "/healthz"}` lets the sidecar through and a route added later is verified. These entries are literal too, with no wildcards. Pass one of the two, not both.

Both lists hold full paths as this app sees them. A parent app's mount or `root_path` is not part of them, but the prefix of a `Mount` inside this app is: a `Route("/ask")` under the app's own `Mount("/api")` is listed as `/api/ask`.

### Reading the verified caller

```python
from fastapi import Request

from diagrid.identity.asgi import verified_user


@app.post("/invoke")
async def invoke(request: Request):
    user = verified_user(request)  # VerifiedUser | None
    return {
        "subject": user.subject,
        "tenant": user.tenant,
        "scopes": list(user.scopes),
        "admin": user.has_scope("admin.write"),
    }
```

`VerifiedUser` carries `subject`, `tenant`, `scopes`, `claims` and `issuer_id`, plus
`has_scope(scope)`. `scopes` keeps set semantics but iterates in sorted order, so a
response that echoes it is stable across requests and across SDKs.

`verified_user()` returns `None` only when the request carried no token and
`require_auth=False` allowed it through. A token that *is* present is always
verified, and an invalid one never reaches the handler.

### Outbound calls on behalf of the caller

The sidecar mints the token for the *inbound* request, so an outbound call has to
carry it explicitly. Use the identity-aware client and it rides along:

```python
from diagrid.identity.http import AsyncClient

client = AsyncClient()  # an httpx2.AsyncClient that sends the caller's token
```

The token is read from the inbound request context at *send* time, not baked in at
construction, so one long-lived client is safe to share: concurrent requests each
carry their own caller's token. The header is cleared before it is set, and it only
goes to the app's own sidecar — a redirect away from that origin drops it. The
first credential withheld logs a warning, and every one logs at DEBUG. The
sidecar is `DAPR_HTTP_ENDPOINT` when set, otherwise
`http://$DAPR_RUNTIME_HOST:$DAPR_HTTP_PORT` (`127.0.0.1:3500` by default); pass
`auth=DiagridIdentityAuth(sidecar_url=...)` to the client to name it yourself.

> **Breaking change:** earlier releases of `Client()`, `AsyncClient()` and the
> `attach_identity_headers` hooks sent the user token, and the workflow session grant,
> to every URL the client called. They now send them only to the app's own sidecar, so
> a call made straight to another host goes out without them. Route a call to another
> service through the sidecar with service invocation
> (`<sidecar>/v1.0/invoke/<app-id>/method/<method>`): the sidecar exchanges the
> caller's token for one minted for that service, which never sees the raw user token.
> Do not point `sidecar_url` at the other service to get around this.
> `DAPR_HTTP_ENDPOINT`, `DiagridIdentityAuth(sidecar_url=...)` and
> `identity_hook(sidecar_url)` are only for naming a sidecar that is not at the Dapr
> default. [`examples/identity`](https://github.com/diagridio/python-ai/tree/main/examples/identity) shows the pattern.

For a client you cannot replace, install the same behaviour as a request hook:

```python
import httpx2

from diagrid.identity.http import attach_identity_headers_async

client = httpx2.AsyncClient(event_hooks={"request": [attach_identity_headers_async]})
```

`attach_identity_headers` is the synchronous counterpart, and
`identity_hook(sidecar_url, asynchronous=...)` builds either one for a sidecar you
name yourself. Make it the last request hook: a hook that runs after it can still send
the request, credentials included, somewhere else. The `Client` and `AsyncClient`
factories have no such gap, because they choose the credentials in the transport, after
every hook. A call made with no inbound
user context — a cron, pub/sub or scheduled trigger — proceeds unauthenticated with
the header omitted rather than raising.

### Workflow sessions in activities

A workflow run started on a user's behalf carries a session grant on its start
event. Schedule the activity with `SESSION_PROPAGATION` and decorate it (sync or
async), and its calls through the clients above carry the session instead of a user token:

```python
from diagrid.identity.workflow import SESSION_PROPAGATION, with_workflow_session


@with_workflow_session
def call_tool(ctx, payload):
    return client.post(TOOL_URL, json=payload).json()


# in the workflow:
result = yield ctx.call_activity(call_tool, input=payload, propagation=SESSION_PROPAGATION)
```

- `SESSION_PROPAGATION` is `PropagationScope.START_EVENT_ONLY` when the installed
  Dapr SDK has it, otherwise `OWN_HISTORY`. Set `DIAGRID_SESSION_PROPAGATION=own_history`
  to force `OWN_HISTORY` on a runtime where the narrower scope misbehaves. The
  setting is read once, when `diagrid.identity.workflow` is imported, so set it
  before that import; changing it later has no effect.
- `session_from_activity(ctx)` returns the run's `WorkflowSession(grant,
  execution_id)` (its `repr` hides the grant), or `None` when nothing was
  propagated or the run has no grant. A history without the run's own start event
  or its execution ID also gives `None`, after one warning per process naming the setting.
- `workflow_session(ctx)`, the context manager behind the decorator, resets the
  session when the activity ends, even when it raises. Child runs get no grant.

Each request carries one credential: `x-diagrid-workflow-session` and
`x-diagrid-workflow-execution` when there is a session, otherwise
`X-Diagrid-User-Token`, otherwise nothing. `diagrid.identity.auth.DiagridIdentityAuth`
makes that choice; pass it as `auth=` to the `Client` or `AsyncClient` above, which
make it again on every redirect hop. httpx2 runs an auth once and copies its headers
onto each hop, so on a plain `httpx2` client it sends nothing and logs a warning.
Unbound, it reads the context per request and is safe to share;
`DiagridIdentityAuth(session)` binds one session, for a client whose requests go out
on another thread.
`workflow_session_headers(url, sidecar_url=None)` returns the same headers as a dict
for the URL you will send them to; it is empty when `url` is not the sidecar.

#### Session errors

When the sidecar refuses a request that carried the workflow session, the `Client`
and `AsyncClient` above raise a `WorkflowSessionError` (from `diagrid.identity`)
instead of returning the response:

| Error | Status | When |
| --- | --- | --- |
| `SessionExpiredError` | 401 | The run's session has expired. |
| `SessionInvalidError` | 403 `workflow.no_session` | The sidecar holds no session for the grant. |
| `SessionForwardUnsupportedError` | 403 `workflow.forward_unsupported` | The target does not accept a forwarded session. |
| `SessionInsufficientScopeError` | 403, `WWW-Authenticate: ... error="insufficient_scope"` | The session lacks the scope the call needs. |

Every other response, and any response to a request without a session, comes back
as before. Each error carries `status` and `code`, and neither its message nor its
`repr` holds the grant. For a plain-header client, `session_error_from_response(response)`
in `diagrid.identity.auth` returns the same error for a read response, or `None`.

Retrying cannot fix a refused session, so `map_session_error` turns the error into
a tool error for the model and a failure that skips the activity's retry policy:

```python
from diagrid.identity import WorkflowSessionError
from diagrid.identity.workflow import map_session_error


@with_workflow_session
def call_tool(ctx, payload):
    try:
        return client.post(TOOL_URL, json=payload).json()
    except WorkflowSessionError as exc:
        mapped = map_session_error(exc)
        # return {"error": mapped.tool_error} to let the model see it instead
        raise mapped.activity_failure from None
```

### Custom agent frameworks

The `diagrid.agent` runners wire all of this up themselves. A framework that runs
its own Dapr workflow does it itself, in three places:

```python
from dapr.ext.workflow import DaprWorkflowClient

from diagrid.identity import acting_as
from diagrid.identity.http import AsyncClient
from diagrid.identity.start import start_interceptors
from diagrid.identity.workflow import SESSION_PROPAGATION, with_workflow_session

TOOL_URL = "http://127.0.0.1:3500/v1.0/invoke/tools/method/run"  # through the sidecar


def get_token() -> str:
    """The user's access token, called before each start."""
    ...


# A tool activity: decorated, and making its calls on an identity client.
@with_workflow_session
async def call_tool(ctx, task):
    async with AsyncClient() as http_client:
        response = await http_client.post(TOOL_URL, json=task)
        return response.json()


# The workflow: every tool activity scheduled with the session propagation scope.
def agent_run(ctx, task):
    result = yield ctx.call_activity(call_tool, input=task, propagation=SESSION_PROPAGATION)
    return result


# The start: a client with the start interceptor, inside acting_as.
client = DaprWorkflowClient(interceptors=start_interceptors())
with acting_as(get_token):
    instance_id = client.schedule_new_workflow(agent_run, input={"query": "..."})
```

- `start_interceptors()` gives `DaprWorkflowClient(interceptors=...)` an interceptor
  that sends the open `acting_as` block's token as `StartInstance` metadata and
  adds nothing to any other call. The token never goes in the workflow input. A
  start outside the block starts a run with no user;
  `start_interceptors(require_user=True)` refuses such a start instead, with a
  `UserTokenRejectedError`.
- `acting_as` takes the token or a synchronous provider, called before each start.
  In an ASGI app behind `OAuthMiddleware`, `acting_as_verified_caller(request, config)`
  from `diagrid.identity.asgi` opens the block for the verified caller. It does so
  only when `config` pins the identity provider's `issuer`, and then callers must
  reach the app directly with that provider's token: the sidecar's inbound token
  exchange would replace it with a dataplane token.
- For an MCP client, hand it the identity client, for example
  `async with AsyncClient() as c: streamable_http_client(url, http_client=c)`, and
  address the server through the sidecar at
  `<sidecar>/v1.0/diagrid/mcp/<server>/<path>`. On mcp 1.x a type checker rejects
  that argument, which is annotated `httpx.AsyncClient`; it works at runtime.

A tool call in a run started as the user carries the session and execution headers
and no user token. A tool call in a run with no user carries no credential at all.
[`examples/identity/custom_framework.py`](https://github.com/diagridio/python-ai/blob/main/examples/identity/custom_framework.py)
is a complete hand-written workflow doing all three, including the
[session error](#session-errors) mapping a tool activity needs.

#### dapr-agents `DurableAgent`

A `DurableAgent` (dapr-agents 1.2.0 or later) runs its own tool activities, so
hand it the session headers through its `tool_call_headers` argument:

```python
from dapr_agents import DurableAgent
from dapr_agents.tool.mcp import MCPClient

from diagrid.identity.durable_agent import session_tool_call_headers

mcp = MCPClient(persistent_connections=False)
await mcp.connect_streamable_http("tools", SIDECAR_MCP_URL)

agent = DurableAgent(
    ...,
    tools=mcp.get_all_tools(),
    tool_call_headers=session_tool_call_headers(mcp),
)
```

Each tool call of a run started on a user's behalf then sends
`x-diagrid-workflow-session` and `x-diagrid-workflow-execution`, and a run without
a user sends neither. No tool call sends the user's token. `session_tool_call_headers`
raises `SessionConfigurationError` for an `MCPClient` with
`persistent_connections=True`, so runs never share an MCP session. The headers go
on every HTTP request a tool call makes (MCP servers over HTTP, `DaprHTTPClient`, and
any tool that reads `get_tool_call_headers()`), so reach each one through the sidecar.

Start the run on the user's behalf through an `AgentRunner` whose workflow client
carries the start interceptor, inside `acting_as`:

```python
from dapr_agents import AgentRunner

from diagrid.identity import acting_as
from diagrid.identity.start import workflow_client

runner = AgentRunner(wf_client=workflow_client())
with acting_as(user_token):
    await runner.run(agent, {"task": "..."})
```

The runner's client makes the start, so `StartInstance` carries the user's token and
none of the runner's other calls do. The agent's own workflow client, which schedules
workflow-backed tool runs and answers approvals, needs no interceptor: it never
starts the user's run. Open the block around the run only: a `subscribe()` or
`serve()` called inside it could start later runs as that user.
[`examples/durable_agent_identity`](https://github.com/diagridio/python-ai/tree/main/examples/durable_agent_identity)
wires the whole thing.

A refused session is not mapped to a non-retryable failure here: `DurableAgent`
runs the tool call itself, and dapr-agents 1.2.0 offers no hook to map its errors.
Over streamable HTTP, a refusal surfaces from `run_tool` as an `asyncio.CancelledError`
rather than as a tool error for the model.

### `OAuthConfig`

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `scopes` | `FrozenSet[str]` | `frozenset()` | Scopes every caller must carry; a token short of one gets 403. |
| `issuer` | `Optional[str]` | `None` | Expected `iss`. Discovered when unset. |
| `audience` | `Optional[str]` | `None` | Expected `aud`. Discovered when unset. |
| `jwks_uri` | `Optional[str]` | `None` | JWKS endpoint. Discovered when unset. |
| `require_auth` | `bool` | `True` | Reject a request that carries no token. The default is fail-closed, and so is `OAuthConfig()`. |
| `allow_insecure_jwks` | `bool` | `False` | Opt in to a plaintext JWKS URI on a non-loopback host. The key set is the root of trust, so https is otherwise required; loopback is exempt because that is where the local sidecar serves. It relaxes the rule to plain **http only** — a `file://` JWKS URI, or any other scheme, stays refused. |

#### Discovery precedence

Coordinates come from four sources, in this order:

1. **Explicit config** — whatever of `issuer`, `audience` and `jwks_uri` you set on
   `OAuthConfig`.
2. **The local sidecar** — `GET http://127.0.0.1:$DAPR_HTTP_PORT/v1.0/metadata`
   (`CATALYST_DAPR_HTTP_PORT` wins if both are set). Local is tried before remote so a
   deployed in-cluster app keeps using the loopback call rather than a network round
   trip.
3. **The remote sidecar** — `GET $DAPR_HTTP_ENDPOINT/v1.0/metadata`, which is the
   `diagrid dev run` shape: the app runs on your machine against a Diagrid-hosted
   sidecar, so nothing is listening on 127.0.0.1. `DAPR_API_TOKEN` is sent as the
   `dapr-api-token` header when it is set.
4. **Environment variables** — `DIAGRID_DP_SENTRY_ISSUER` and
   `DIAGRID_DP_SENTRY_AUDIENCE`.

`jwks_uri` resolves explicit first, then the value the sidecar advertises — adopted
only when the discovered issuer *is* the issuer being verified, so a pinned issuer is
never checked against a foreign issuer's keys — and otherwise `issuer` + `/jwks.json`.
If nothing resolves, a token-carrying request is answered 503
`oauth.not_configured` rather than let through.

A token's `alg` must fit the key its `kid` names: RS256/384/512 or PS256/384/512 for an
RSA key, ES256, ES384 or ES512 for an EC key on P-256, P-384 or P-521, and exactly the
key's own `alg` when its JWK publishes one. Anything else, `none` and HS* included, is
refused. Tokens must carry `exp`, `iss` and `sub`, are allowed 120s of clock skew, and
the key set is cached for 300s.

### Supplying the verifier yourself

`OAuthMiddleware` builds its own verifier from the coordinates above. Pass one
instead — a pre-built `JWKSVerifier`, or any object satisfying the `TokenVerifier`
protocol — when the app resolves coordinates its own way, or to stand a double in
during a test:

```python
app.add_middleware(OAuthMiddleware, config=OAuthConfig(), verifier=my_verifier)
```

The seam is on the middleware, not on `OAuthConfig`, which stays pure policy.

### Rejections

Every rejection is `{"error": "<code>"}` with `Cache-Control: no-store`. The codes
are constants on `OAuthErrorCodes`.

| Status | Code | When |
| --- | --- | --- |
| 401 | `oauth.missing_token` | No `X-Diagrid-User-Token`, and `require_auth=True`. |
| 401 | `oauth.expired` | `exp` is in the past, beyond the skew allowance. |
| 401 | `oauth.invalid_issuer` | `iss` is not the expected issuer. |
| 401 | `oauth.invalid_audience` | `aud` is not the expected audience. |
| 401 | `oauth.invalid_signature` | Signature does not verify against the key set. |
| 401 | `oauth.decode_error` | The token is malformed. |
| 401 | `oauth.invalid_token` | Any other claim validation failure. |
| 403 | `oauth.missing_scope` | Verified, but short of `OAuthConfig.scopes`. |
| 503 | `oauth.not_configured` | No identity coordinates could be resolved. |
| 503 | `oauth.verifier_unavailable` | Key material has not loaded yet. |

## Usage analytics

Diagrid reports anonymous usage events to two services, [Scarf](https://scarf.sh) and [Reo](https://www.reo.dev). PyPI publishes aggregate download counts only, so these events show which package versions run on which platforms. Both services derive coarse company and location information from the request IP. How they handle that data is described in [Scarf's privacy policy](https://about.scarf.sh/privacy-policy) and [Reo's privacy policy](https://www.reo.dev/privacy-policy).

Every agent runner reports one event when it is constructed, once per package per process. It goes to Scarf and Reo. Because it is one event per process, a Kubernetes deployment produces one event per replica per restart: the numbers count process starts, not deployments or users.

`diagridpy`, the console script for `diagrid-cli`, reports to Reo only. It sends one event per invocation, including `--help` and `--version`. The send blocks the command for at most about one second in total, a hard cap that includes DNS resolution. A send still running at the cap is abandoned. Shell completion requests are not reported.

The first time `diagridpy` is about to report, it prints a short notice to stderr that names the opt-out variables, and records that it did in `~/.diagrid/telemetry-notice-shown` (or under `$DIAGRID_HOME` when set). Delete that file to see the notice again. Nothing is printed when reporting is skipped.

**What is sent:** the package name and version, the `diagrid-core` version, operating system, architecture, Python version, and, for agent runners, the agent framework and the installed version of its library. Nothing else: no prompts, application data, configuration, app IDs, hostnames, or file paths.

| | Scarf | Reo |
|---|---|---|
| Sent by | agent runners | agent runners and `diagridpy` |
| Fields | `package`, `version`, `core_version`, `os`, `arch`, `python_version`, `target`, `ci`, plus `kind` (`agent`), `framework` and `framework_version` from agent runners only | `activity_type=pypi_download`, `product`, `version`, `python`, `platform`, `arch`, `core_version`, plus `kind` (`agent`), `framework` and `framework_version` from agent runners only |
| `target` and `ci` | sent | not sent |

`target` says whether the process points at Diagrid or at a plain Dapr sidecar. `ci` says whether a CI variable is set.

**When Reo is skipped:** Reo is not contacted from Kubernetes, from CI, or when the process points at Diagrid. Scarf is still contacted in those cases, so the two services report different totals. Reo is skipped when any of these is true:

- you set an opt-out variable (see below)
- `KUBERNETES_SERVICE_HOST` is set
- `DAPR_GRPC_ENDPOINT` or `DAPR_HTTP_ENDPOINT` points at a host under `diagrid.io`, or `DAPR_API_TOKEN` is set
- a CI variable is set, such as `CI`, `GITHUB_ACTIONS` or `GITLAB_CI`

**It never gets in the way:** agent runners send on a background daemon thread with a one second socket timeout, every failure is swallowed, and the calling thread never waits. Blocked egress and air-gapped clusters behave normally. Nothing is written to your application's output. A `DEBUG` line on the `diagrid.core.analytics` logger records whether each event was sent or skipped, for operators who want to confirm an opt-out.

To opt out of both services, set any of these environment variables before starting your application or running `diagridpy`:

```bash
export DO_NOT_TRACK=1
# or
export SCARF_NO_ANALYTICS=1
# or
export DIAGRID_NO_ANALYTICS=1
```

## Community

Have questions, hit a bug, or want to share what you're building? Join the [Diagrid Community Discord](https://diagrid.ws/diagrid-community) to connect with the team and other users.
