#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: Verified Identity with Starlette

This example demonstrates the three things `diagrid.identity` does for an app:
it verifies the caller's Catalyst user token before any handler runs, it hands
the handler a typed `VerifiedUser`, and it puts that same caller's identity
back on the outbound call the handler makes.

The outbound call goes through the app's own sidecar, using Dapr service
invocation.  The SDK only sends the caller's credential to the sidecar, and
the sidecar exchanges it for a token minted for the downstream app, so the
downstream service never sees the user's raw token.

Prerequisites:
    1. Required packages: uv sync --all-packages --extra identity
    2. An ASGI server: uv pip install uvicorn
    3. A Catalyst sidecar, which sets X-Diagrid-User-Token on inbound
       requests and publishes the issuer and JWKS coordinates the
       middleware discovers.  An OSS Dapr sidecar publishes no identity
       block, so `diagrid dev run` is what supplies them.

Run (two instances, one calling the other through the sidecar):
    APP_PORT=8081 diagrid dev run --id identity-downstream --app-port 8081 \
        -- python3 identity_service.py
    diagrid dev run --id identity-caller --app-port 8080 \
        -- python3 identity_service.py

Run it bare (python3 identity_service.py) and a tokenless request to /whoami
is still 401 oauth.missing_token, while a token-carrying one is 503
oauth.not_configured: there is nothing to verify it against.
"""

import contextlib
import os
from typing import AsyncIterator

import httpx2
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from diagrid.identity import OAuthConfig
from diagrid.identity.asgi import OAuthMiddleware, verified_user
from diagrid.identity.http import AsyncClient

API_TOKEN_HEADER = "dapr-api-token"
DEFAULT_DOWNSTREAM_APP_ID = "identity-downstream"
DEFAULT_LISTEN_PORT = 8080
DEFAULT_SIDECAR_HOST = "127.0.0.1"
DEFAULT_SIDECAR_PORT = "3500"
DOWNSTREAM_METHOD = "whoami"
DOWNSTREAM_UNREACHABLE = "downstream_unreachable"
HTTP_BAD_GATEWAY = 502
LISTEN_HOST = "127.0.0.1"


def sidecar_url() -> str:
    """The app's own sidecar, read from the Dapr environment.

    The same resolution the identity client uses to decide where credentials
    may go: `DAPR_HTTP_ENDPOINT`, else `DAPR_RUNTIME_HOST` and `DAPR_HTTP_PORT`.
    """
    endpoint = os.environ.get("DAPR_HTTP_ENDPOINT")
    if endpoint:
        return endpoint.rstrip("/")
    host = os.environ.get("DAPR_RUNTIME_HOST") or DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or DEFAULT_SIDECAR_PORT
    return f"http://{host}:{port}"


def downstream_url() -> str:
    """The downstream app's `/whoami`, addressed through service invocation."""
    app_id = os.environ.get("DOWNSTREAM_APP_ID") or DEFAULT_DOWNSTREAM_APP_ID
    return f"{sidecar_url()}/v1.0/invoke/{app_id}/method/{DOWNSTREAM_METHOD}"


async def whoami(request: Request) -> JSONResponse:
    """Return the verified caller the middleware put on this request.

    It cannot be None here: `require_auth` is left at its fail-closed
    default, so a request carrying no token is rejected with 401 before this
    handler runs.
    """
    user = verified_user(request)
    return JSONResponse(
        {
            "subject": user.subject,
            "tenant": user.tenant,
            "scopes": list(user.scopes),
            "hasRead": user.has_scope("read"),
        }
    )


async def downstream(request: Request) -> JSONResponse:
    """Call one downstream service as the caller who reached this route.

    One client built at startup is shared by every request: `AsyncClient`
    reads the caller's token at *send* time rather than at construction.
    """
    client: httpx2.AsyncClient = request.app.state.downstream_client
    try:
        response = await client.get(downstream_url())
    except httpx2.HTTPError:
        return JSONResponse(
            {"error": DOWNSTREAM_UNREACHABLE}, status_code=HTTP_BAD_GATEWAY
        )
    return JSONResponse({"downstream": response.text})


@contextlib.asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    """Build the outbound client once, and close it on shutdown.

    Its default auth finds the sidecar from the same Dapr environment as
    `sidecar_url`, so the caller's credential goes to the sidecar and nowhere
    else.  A Catalyst-hosted sidecar also wants the project's API token.
    """
    api_token = os.environ.get("DAPR_API_TOKEN")
    headers = {API_TOKEN_HEADER: api_token} if api_token else {}
    async with AsyncClient(headers=headers) as client:
        app.state.downstream_client = client
        yield


WHOAMI_PATH = "/whoami"
DOWNSTREAM_PATH = "/downstream"

app = Starlette(
    routes=[
        Route(WHOAMI_PATH, whoami),
        Route(DOWNSTREAM_PATH, downstream),
    ],
    lifespan=lifespan,
)

# Issuer, audience and JWKS URI are left unset so the sidecar's metadata
# endpoint supplies them.  No scopes are required of every caller, which keeps
# the example runnable — /whoami shows the per-caller check with has_scope.
# Only the user-facing routes need a user: the sidecar's own calls carry none.
config = OAuthConfig()
app.add_middleware(
    OAuthMiddleware, config=config, protected_paths={WHOAMI_PATH, DOWNSTREAM_PATH}
)


if __name__ == "__main__":
    port = int(os.environ.get("APP_PORT") or DEFAULT_LISTEN_PORT)
    uvicorn.run(app, host=LISTEN_HOST, port=port)
