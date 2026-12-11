#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: a durable Strands agent that calls an MCP tool as the user

Each MCP tool call is a workflow activity that builds its own MCPClient from
``mcp_client_factory``, bound to the run's user session, and closes it after
the call. The MCP server (app ID ``$MCP_APP_ID``, MCP at method ``$MCP_METHOD``)
is reached through this app's sidecar, the only place the credentials go.

Run with Dapr (needs OPENAI_API_KEY and diagrid[strands,identity]):
    dapr run --app-id strands-mcp-user --resources-path ./resources -- python3 mcp_as_user.py
"""

import os

from mcp.client.streamable_http import streamable_http_client
from strands import Agent
from strands.models.openai import OpenAIModel
from strands.tools.mcp import MCPClient

from diagrid.agent.strands import DurableAgent
from diagrid.identity.auth import DiagridIdentityAuth
from diagrid.identity.http import AsyncClient

SIDECAR = os.environ.get("DAPR_HTTP_ENDPOINT") or (
    f"http://127.0.0.1:{os.environ.get('DAPR_HTTP_PORT') or '3500'}"
)
MCP_APP_ID = os.environ.get("MCP_APP_ID") or "mcp-server"
MCP_METHOD = os.environ.get("MCP_METHOD") or "mcp"
MCP_URL = f"{SIDECAR.rstrip('/')}/v1.0/invoke/{MCP_APP_ID}/method/{MCP_METHOD}"


def mcp_client_factory(auth: DiagridIdentityAuth) -> MCPClient:
    """Called once per MCP tool activity, with ``auth`` bound to the run's session."""
    return MCPClient(
        lambda: streamable_http_client(MCP_URL, http_client=AsyncClient(auth=auth))
    )


def main() -> None:
    # The tool specs for the model; the calls go out on per-activity clients.
    with mcp_client_factory(DiagridIdentityAuth()) as client:
        tools = client.list_tools_sync()

    agent = Agent(model=OpenAIModel(model_id="gpt-4o-mini"), tools=tools)
    with DurableAgent(
        agent, name="mcp-as-user", mcp_client_factory=mcp_client_factory
    ) as durable:
        print(durable("Who am I? Use your tools to find out."))


if __name__ == "__main__":
    main()
