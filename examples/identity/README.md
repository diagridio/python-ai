# Diagrid Verified Identity Example

Two examples of the `diagrid.identity` surface:

- `identity_service.py`, a two-route Starlette service that verifies the calling
  user's Catalyst token and propagates that same caller onto an outbound call.
  Deliberately minimal — no agent, no model, no workflow, no state store.
- `custom_framework.py`, a hand-written Dapr workflow that starts its run as the
  user and makes its MCP and HTTP tool calls as that user. It is the path for an
  agent framework that runs its own workflow; see
  [A custom agent framework](#a-custom-agent-framework).

## How it works

The install is a few lines of app code:

```python
config = OAuthConfig()
app.add_middleware(
    OAuthMiddleware, config=config, protected_paths={"/whoami", "/downstream"}
)
```

`OAuthConfig()` is fail-closed by default: `require_auth=True`, so a request with no
token never reaches a protected handler. `protected_paths` lists the routes that need
a user. The sidecar calls the app itself, at `/dapr/config`, health checks and other
`/dapr/*` and actor routes, with no user token, so every other path passes through
unverified. Leave `protected_paths` out and every path is verified, which refuses the
sidecar's own calls. Issuer, audience and JWKS URI are left unset, so the
sidecar's `/v1.0/metadata` endpoint supplies them. No scopes are required of every
caller — the scope check is demonstrated in the handler instead.

Three things follow from those lines:

- **Inbound verification** — `OAuthMiddleware` verifies `X-Diagrid-User-Token` on
  every request to a protected path and rejects a bad one with
  `{"error": "<code>"}` before any handler runs.
- **Reading the caller** — `GET /whoami` calls `verified_user(request)`, the typed
  accessor, and returns `subject`, `tenant`, `scopes` and `hasRead`
  (`user.has_scope("read")`).
- **Outbound propagation** — `GET /downstream` calls the `whoami` method of the app
  named by `$DOWNSTREAM_APP_ID` (default `identity-downstream`) through the app's own
  sidecar, with Dapr service invocation:
  `<sidecar>/v1.0/invoke/<app-id>/method/whoami`. The sidecar is found the same way
  the SDK finds it, from `DAPR_HTTP_ENDPOINT` or `DAPR_RUNTIME_HOST` and
  `DAPR_HTTP_PORT`. The call goes out on `diagrid.identity.http.AsyncClient`, which
  attaches the caller's identity at send time. It returns
  `{"downstream": "<the raw body>"}`, or 502 `{"error": "downstream_unreachable"}`
  if the sidecar cannot be reached. The client is built **once**, in the app's `lifespan`, and shared
  by every request: the token is read from the request context at send time rather
  than baked in at construction, so concurrent callers each carry their own identity.
  Building one per request would throw away the connection pool for nothing.

### Why the call goes through the sidecar

The identity client only sends the caller's credential to the app's own sidecar. A
call made straight to another host goes out without it, on purpose: a raw user
token handed to an arbitrary host can be replayed anywhere that trusts it. Service
invocation is how the call reaches the other app instead. The sidecar receives the
caller's token, exchanges it on the caller's behalf for a token minted for the
downstream app, and forwards that. The downstream service verifies the same user,
but never sees the token the user presented to this one.

Do not point `DiagridIdentityAuth(sidecar_url=...)` at the downstream service to get
around this — that sends the raw user token straight to it. `sidecar_url` (or
`DAPR_HTTP_ENDPOINT`) is only for naming a sidecar that is not at the Dapr default.

## Run it

Install the SDK from the repo root, then the ASGI server this example runs on.
The `identity` extra ships starlette but no server, and this example is not a uv
workspace member, so its own dependencies are not resolved by the sync.

```bash
uv sync --all-packages --extra identity
uv pip install uvicorn
```

Then run the service:

```bash
cd examples/identity
python3 identity_service.py
```

It listens on `http://127.0.0.1:8080`, or on `$APP_PORT` when set. Run it behind a
Catalyst sidecar so inbound requests carry a real token and the middleware can
discover its coordinates. To see `/downstream` work, run two copies, each with its
own app ID: one as the downstream app the other calls through its sidecar.

```bash
# The downstream app, whose /whoami the caller invokes
APP_PORT=8081 diagrid dev run --id identity-downstream --app-port 8081 \
  -- python3 identity_service.py

# The caller, in a second terminal
diagrid dev run --id identity-caller --app-port 8080 -- python3 identity_service.py
```

Set `DOWNSTREAM_APP_ID` on the caller if the downstream app has another ID. The
example sends `DAPR_API_TOKEN`, when set, as `dapr-api-token`, which a
Catalyst-hosted sidecar requires.

`diagrid dev run` is what supplies the identity coordinates. A plain `dapr run`
sidecar will not do: an OSS Dapr sidecar publishes no `identity` block on
`/v1.0/metadata`, so discovery finds nothing.

Without a sidecar that publishes coordinates, the two failure modes are:

- a request carrying **no** token is 401 `{"error":"oauth.missing_token"}` — the
  token check happens before any discovery, so this works with no sidecar at all;
- a request carrying a token is 503 `{"error":"oauth.not_configured"}`, because
  there is nothing to verify it against.

To run against an issuer you name yourself instead — a local test JWKS server, say —
set the coordinates explicitly: `OAuthConfig(issuer=..., jwks_uri=...)`, adding
`allow_insecure_jwks=True` if that endpoint is plain http on a non-loopback host.

## Try it

With a valid token — this is the header the Catalyst sidecar sets for you:

```bash
curl -s http://127.0.0.1:8080/whoami -H "X-Diagrid-User-Token: Bearer $TOKEN"
{"subject":"alice@example.com","tenant":"acme","scopes":["read","write"],"hasRead":true}

curl -s http://127.0.0.1:8080/downstream -H "X-Diagrid-User-Token: Bearer $TOKEN"
{"downstream":"{\"subject\":\"alice@example.com\",...}"}
```

Every rejection is `{"error": "<code>"}` with `Cache-Control: no-store`:

```bash
# No token at all
curl -s -o /dev/null -w '%{http_code} ' http://127.0.0.1:8080/whoami \
  && curl -s http://127.0.0.1:8080/whoami
401 {"error":"oauth.missing_token"}

# Garbage token
curl -s http://127.0.0.1:8080/whoami -H "X-Diagrid-User-Token: Bearer not-a-jwt"
401 {"error":"oauth.decode_error"}

# Expired token
curl -s http://127.0.0.1:8080/whoami -H "X-Diagrid-User-Token: Bearer $EXPIRED"
401 {"error":"oauth.expired"}
```

And if the sidecar cannot be reached:

```bash
curl -s http://127.0.0.1:8080/downstream -H "X-Diagrid-User-Token: Bearer $TOKEN"
502 {"error":"downstream_unreachable"}
```

`downstream_unreachable` is this example's own error string, not an SDK code.

## Notes

- **Unauthenticated routes.** Set `OAuthConfig(require_auth=False)` to let health and
  readiness endpoints share the app. A token that *is* present is still verified, and
  an invalid one still rejected.
- **Local development.** `OAuthConfig(allow_insecure_jwks=True)` permits a plaintext
  JWKS URI on a non-loopback host. It relaxes the rule to plain http only — a
  `file://` JWKS URI, or any other scheme, stays refused. It is a local-development
  escape hatch only: the key set is the entire root of trust, so it must not be set
  in production.
- **Where the token comes from.** The Catalyst sidecar signs the calling user's
  identity into the `X-Diagrid-User-Token` header on every inbound request. The
  middleware accepts it with or without the `Bearer ` prefix.
- **A client you cannot replace.** `AsyncClient` is the outbound path — the app never
  assembles identity headers itself. When the client is handed to you already built,
  install the same behaviour as a request hook instead:
  `httpx2.AsyncClient(event_hooks={"request": [attach_identity_headers_async]})`, or
  `attach_identity_headers` on a synchronous client. Both come from
  `diagrid.identity.http` and carry the same send-time read, header clearing and
  origin pinning the factories do, as long as they are the client's last request hook.

## A custom agent framework

`custom_framework.py` is what a framework that runs its own Dapr workflow does to
run its tool calls as the user. The `diagrid.agent` runners do the same for you.

1. **Start the run as the user.** The workflow client is built with
   `DaprWorkflowClient(interceptors=start_interceptors())`, and the run is started
   inside `acting_as(token)`. The token goes to the sidecar as `StartInstance`
   metadata only, never in the workflow input, and the sidecar attaches a session
   grant to the run.
2. **Propagate the session.** The workflow schedules each tool activity with
   `propagation=SESSION_PROPAGATION`, so the activity can read the session grant from
   its run's start event.
3. **Send the session.** Each tool activity is decorated with `with_workflow_session`.
   Its MCP client runs on `diagrid.identity.http.AsyncClient` and its HTTP call on
   `Client`, so both send `x-diagrid-workflow-session` and
   `x-diagrid-workflow-execution` to the sidecar, which exchanges them for a token
   minted for the tool. The activity never sends a user token, even one left in its
   context.

A run started without a user has no session, so its tool calls carry no credential.
When the sidecar refuses a session, the activity fails with `map_session_error`'s
non-retryable failure, since retrying cannot help.

The MCP server is reached through the sidecar's MCP route,
`<sidecar>/v1.0/diagrid/mcp/$MCP_SERVER$MCP_PATH` (`identity-tools` and `/mcp` by
default), and calls the tool named by `$MCP_TOOL` (`whoami` by default). The HTTP
call is the downstream app's `whoami`, through service invocation as above.

### Run it

Install the MCP client beside the SDK, then run the script behind a Catalyst
sidecar that has the MCP server in scope:

```bash
uv sync --all-packages --extra identity
uv pip install "mcp>=1.26,<2"

cd examples/identity
USER_TOKEN=<the user's access token> diagrid dev run --id identity-custom \
  -- python3 custom_framework.py
```

The token must come from the identity provider the project federates, not a
Microsoft Graph token. Leave `USER_TOKEN` unset to start the run with no user: against
an MCP server that requires a user, the MCP call is then refused.

The second activity calls the app named by `$DOWNSTREAM_APP_ID` (default
`identity-downstream`), so run that app too: `identity_service.py` started as
`identity-downstream`, as in [Run it](#run-it) above. To run without it, set
`SKIP_DOWNSTREAM=1`, and the run makes the MCP call only:

```bash
SKIP_DOWNSTREAM=1 USER_TOKEN=<the user's access token> \
  diagrid dev run --id identity-custom -- python3 custom_framework.py
```

The script prints one line naming the run, its status, and its output or the
reason it failed: `run <id> COMPLETED: {"mcp": "…"}`, or
`run <id> FAILED: <error type>: <reason>`, and exits non-zero unless the run
completed. `diagrid workflow get <id>` shows the run's full history.
