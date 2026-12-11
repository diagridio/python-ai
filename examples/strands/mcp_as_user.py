# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A durable Strands agent whose MCP tool calls act as the caller of ``/ask``."""

import json
import os
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import uvicorn
from dapr.ext.workflow import DaprWorkflowClient
from mcp.client.streamable_http import streamable_http_client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from strands import Agent
from strands.models.openai import OpenAIModel
from strands.tools.mcp import MCPClient

from diagrid.agent.core.workflow.naming import build_workflow_name
from diagrid.agent.strands import DurableAgent
from diagrid.identity import OAuthConfig
from diagrid.identity.asgi import OAuthMiddleware
from diagrid.identity.auth import DiagridIdentityAuth
from diagrid.identity.http import AsyncClient, Client

env = os.environ.get
SIDECAR = env("DAPR_HTTP_ENDPOINT") or "http://127.0.0.1:3500"
MCP_APP, MCP_METHOD = env("MCP_APP_ID", "mcp-server"), env("MCP_METHOD", "mcp")
MCP_URL = f"{SIDECAR}/v1.0/invoke/{MCP_APP}/method/{MCP_METHOD}"
WORKFLOW = build_workflow_name("strands", "ask")
START_URL = f"{SIDECAR}/v1.0/workflows/dapr/{WORKFLOW}/start"
HEADERS = {"dapr-api-token": env("DAPR_API_TOKEN", "")} if env("DAPR_API_TOKEN") else {}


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
_setup_lock = threading.Lock()
_workflows: list[DaprWorkflowClient] = []


def _setup() -> DaprWorkflowClient:
    """List the tools, as the first caller, and start the workflow worker once."""
    with _setup_lock:
        if not _workflows:
            with mcp_client_factory(DiagridIdentityAuth()) as client:
                agent.tool_registry.process_tools(client.list_tools_sync())
            durable._initialize_dapr()  # start this app's workflow worker
            _workflows.append(DaprWorkflowClient())
        return _workflows[0]


def ask(request: Request) -> JSONResponse:
    # A sync handler keeps the request's context, so the caller's token goes on
    # the listing and the start, and the sidecar grants the run their session.
    workflows = _setup()
    run_id, task = uuid.uuid4().hex, request.query_params.get("task", "Who am I?")
    with Client(headers=HEADERS) as http:
        body = {"task": task, "messages": []}
        response = http.post(START_URL, params={"instanceID": run_id}, json=body)
        response.raise_for_status()
    state = workflows.wait_for_workflow_completion(run_id)
    if state is None or state.serialized_output is None:
        status = str(state.runtime_status) if state else "MISSING"
        return JSONResponse({"run_id": run_id, "status": status}, status_code=502)
    return JSONResponse(json.loads(state.serialized_output))


app = Starlette(routes=[Route("/ask", ask)])
app.add_middleware(OAuthMiddleware, config=OAuthConfig())

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(env("APP_PORT", "8080")))
