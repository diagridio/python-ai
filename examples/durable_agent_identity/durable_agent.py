#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: a dapr-agents DurableAgent whose MCP tool calls run as the user

Two pieces of wiring, both through public arguments:

1. `DurableAgent(tool_call_headers=session_tool_call_headers(mcp))`: each
   tool call of a run started on a user's behalf sends the run's workflow
   session to the sidecar, which exchanges it for a token minted for the MCP
   server.  The MCP server never sees the user's token.
2. `AgentRunner(wf_client=workflow_client())`, with the run started inside
   `acting_as(...)`: the user's token goes to the sidecar on the run's start
   request only, never in the workflow input and on no other call.

A run started without a user has no session, and its tool calls carry no
user credential.

Prerequisites:
    1. Required packages: uv sync --all-packages --extra agent-core --extra identity
    2. A Catalyst sidecar with a conversation component for the LLM, and the
       MCP server named by $MCP_SERVER in scope.

Run:
    USER_TOKEN=<the user's access token> diagrid dev run --id durable-agent-identity \
        -- python3 durable_agent.py

Leave USER_TOKEN unset to start the run with no user.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from typing import ContextManager, Dict, Optional

from dapr_agents import AgentRunner, DurableAgent
from dapr_agents.agents.configs import AgentMCPConfig
from dapr_agents.tool.mcp import MCPClient

from diagrid.identity import acting_as
from diagrid.identity.durable_agent import session_tool_call_headers
from diagrid.identity.start import workflow_client

API_TOKEN_HEADER = "dapr-api-token"
DEFAULT_MCP_PATH = "/mcp"
DEFAULT_MCP_SERVER = "identity-tools"
DEFAULT_SIDECAR_HOST = "127.0.0.1"
DEFAULT_SIDECAR_PORT = "3500"
DEFAULT_TASK = "Call the whoami tool and tell me who I am."
RUN_TIMEOUT_SECONDS = 120
USER_TOKEN_ENV = "USER_TOKEN"


def sidecar_url() -> str:
    """The app's own sidecar, resolved as the identity clients resolve it."""
    endpoint = os.environ.get("DAPR_HTTP_ENDPOINT")
    if endpoint:
        return endpoint.rstrip("/")
    host = os.environ.get("DAPR_RUNTIME_HOST") or DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or DEFAULT_SIDECAR_PORT
    return f"http://{host}:{port}"


def mcp_url() -> str:
    """The MCP server named by `$MCP_SERVER`, through the sidecar's MCP route."""
    server = os.environ.get("MCP_SERVER") or DEFAULT_MCP_SERVER
    path = os.environ.get("MCP_PATH") or DEFAULT_MCP_PATH
    return f"{sidecar_url()}/v1.0/diagrid/mcp/{server}{path}"


def sidecar_headers() -> Dict[str, str]:
    """The project's API token, which a Catalyst-hosted sidecar requires."""
    api_token = os.environ.get("DAPR_API_TOKEN")
    return {API_TOKEN_HEADER: api_token} if api_token else {}


def as_user(token: Optional[str]) -> ContextManager[object]:
    """Start runs as the user holding *token*, or with no user when it is unset."""
    return acting_as(token) if token else contextlib.nullcontext()


async def main() -> None:
    # Every tool call opens its own MCP session for its own run, so one
    # user's calls never share a session with another's.
    mcp = MCPClient(persistent_connections=False)
    await mcp.connect_streamable_http(
        "tools", mcp_url(), headers=sidecar_headers() or None
    )

    agent = DurableAgent(
        name="assistant",
        role="Assistant",
        instructions=["Answer with the tools you have."],
        tools=mcp.get_all_tools(),
        tool_call_headers=session_tool_call_headers(mcp),
        # Tools come from the MCPClient above only, so every call goes out
        # with the run's session.
        mcp=AgentMCPConfig(enabled=False),
    )

    client = workflow_client()
    runner = AgentRunner(wf_client=client, timeout_in_seconds=RUN_TIMEOUT_SECONDS)
    try:
        with as_user(os.environ.get(USER_TOKEN_ENV)):
            output = await runner.run(agent, {"task": DEFAULT_TASK})
        print(f"Output: {output}", flush=True)
    finally:
        runner.shutdown(agent)
        # The runner leaves a client it was handed open.
        client.close()
        await mcp.close()


if __name__ == "__main__":
    asyncio.run(main())
