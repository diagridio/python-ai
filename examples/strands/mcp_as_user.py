# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A durable Strands agent whose MCP tool calls act as the caller of ``/ask``."""

import os
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import uvicorn
from mcp.client.streamable_http import streamable_http_client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.status import HTTP_401_UNAUTHORIZED, HTTP_502_BAD_GATEWAY
from strands import Agent
from strands.models.openai import OpenAIModel
from strands.tools.mcp import MCPClient
from strands.types.exceptions import MCPClientInitializationError

from diagrid.agent.strands import DurableAgent
from diagrid.identity import OAuthConfig, UserTokenRejectedError
from diagrid.identity.asgi import OAuthMiddleware, acting_as_verified_caller
from diagrid.identity.auth import DiagridIdentityAuth
from diagrid.identity.http import AsyncClient

env = os.environ.get
SIDECAR = env("DAPR_HTTP_ENDPOINT") or "http://127.0.0.1:3500"
MCP_SERVER, MCP_PATH = env("MCP_SERVER", "identity-tools"), env("MCP_PATH", "/mcp")
MCP_URL = f"{SIDECAR}/v1.0/diagrid/mcp/{MCP_SERVER}{MCP_PATH}"
HEADERS = {"dapr-api-token": env("DAPR_API_TOKEN", "")} if env("DAPR_API_TOKEN") else {}
# A run starts as its caller only when the identity provider's issuer is pinned.
# Its audience is required then, or a token it issued for any other app is accepted.
if env("OAUTH_ISSUER") and not env("OAUTH_AUDIENCE"):
    raise SystemExit("OAUTH_AUDIENCE is required when OAUTH_ISSUER is set")
OAUTH = OAuthConfig(
    issuer=env("OAUTH_ISSUER"),
    audience=env("OAUTH_AUDIENCE"),
    jwks_uri=env("OAUTH_JWKS_URI"),
)


def mcp_client_factory(auth: DiagridIdentityAuth) -> MCPClient:
    """Called once per MCP tool activity, with ``auth`` bound to the run's session."""

    # streamable_http_client leaves a client it is given open, so close it here.
    @asynccontextmanager
    async def transport() -> AsyncIterator[Any]:
        async with AsyncClient(auth=auth, headers=HEADERS) as http:
            async with streamable_http_client(MCP_URL, http_client=http) as streams:
                yield streams

    return MCPClient(transport)


agent = Agent(model=OpenAIModel(model_id=env("OPENAI_MODEL", "gpt-4o-mini")))
durable = DurableAgent(agent, name="ask", mcp_client_factory=mcp_client_factory)
# A DurableAgent is one conversation, so runs take turns and each starts fresh.
_run_lock = threading.Lock()
_tools_listed = False


def _list_tools_once() -> None:
    """List the tools as the first caller: older sidecars refuse a listing with no user."""
    global _tools_listed
    if not _tools_listed:
        with mcp_client_factory(DiagridIdentityAuth()) as client:
            agent.tool_registry.process_tools(client.list_tools_sync())
        # Start the worker only now: a run it resumes after a restart needs the tools.
        durable.start()
        _tools_listed = True


def ask(request: Request) -> JSONResponse:
    # A sync handler keeps the request's context, so the listing and the run's
    # start both carry the caller, and the sidecar grants the run their session.
    task = request.query_params.get("task", "Who am I?")
    try:
        with _run_lock, acting_as_verified_caller(request, OAUTH):
            _list_tools_once()
            agent.messages.clear()
            return JSONResponse({"result": durable(task)})
    except UserTokenRejectedError as error:
        return JSONResponse({"error": error.code}, status_code=HTTP_401_UNAUTHORIZED)
    except MCPClientInitializationError as error:
        # The sidecar answers 404 for an MCP server that is missing or that this
        # app ID has no access to, which the MCP client reports as a failed start.
        hint = f"is MCP server {MCP_SERVER!r} there, and is this app ID granted access?"
        return JSONResponse(
            {"error": f"{error} ({hint})"}, status_code=HTTP_502_BAD_GATEWAY
        )
    except (TimeoutError, RuntimeError) as error:
        # The run timed out or its workflow failed.
        return JSONResponse({"error": str(error)}, status_code=HTTP_502_BAD_GATEWAY)


ASK_PATH = "/ask"
app = Starlette(routes=[Route(ASK_PATH, ask)])
# Only /ask needs a user: the sidecar's own calls to the app carry none.
app.add_middleware(OAuthMiddleware, config=OAUTH, protected_paths={ASK_PATH})

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(env("APP_PORT", "8080")))
