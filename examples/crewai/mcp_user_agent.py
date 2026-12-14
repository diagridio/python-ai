#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: a CrewAI agent that calls an MCP tool as the user

The agent's MCP server is registered with the project, and the agent reaches
it through its own sidecar's MCP route.  The run starts inside
``acting_as(token)``, with the user's token from ``$USER_TOKEN``, so the
sidecar grants it that user's session.  Each MCP tool call runs as a workflow
activity under that session, and the tools are listed the same way before the
first LLM call, so each request carries the run's x-diagrid-workflow-session
and x-diagrid-workflow-execution headers.  The sidecar forwards the user to
the server, and the agent asks the server's ``whoami`` tool who arrived.

Prerequisites:
    1. The MCP server from ../langgraph/mcp_server.py, registered with the
       project as ``$MCP_SERVER_NAME`` (default ``langgraph-tools``)
    2. uv sync --all-packages --extra crewai --extra identity

Run with:
    cd examples/crewai
    USER_TOKEN=<the user's access token> diagrid dev run --id crewai-mcp-agent \
        -- python3 mcp_user_agent.py
"""

import asyncio
import os
import sys
from typing import Dict

from crewai import Agent, Task
from crewai.mcp import MCPServerHTTP

from diagrid.agent.crewai import DaprWorkflowAgentRunner
from diagrid.identity import acting_as

DEFAULT_SIDECAR_HOST = "127.0.0.1"
DEFAULT_SIDECAR_PORT = "3500"
DEFAULT_MCP_SERVER_NAME = "langgraph-tools"
MCP_PATH = "/mcp"
USER_TOKEN_ENV = "USER_TOKEN"


def _mcp_url() -> str:
    """The MCP server's registered route on this app's own sidecar."""
    if os.environ.get("MCP_URL"):
        return os.environ["MCP_URL"]
    # The same lookup the identity client uses, so the session goes here.
    host = os.environ.get("DAPR_RUNTIME_HOST") or DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or DEFAULT_SIDECAR_PORT
    sidecar = os.environ.get("DAPR_HTTP_ENDPOINT") or f"http://{host}:{port}"
    name = os.environ.get("MCP_SERVER_NAME") or DEFAULT_MCP_SERVER_NAME
    return f"{sidecar}/v1.0/diagrid/mcp/{name}{MCP_PATH}"


def _extra_headers() -> Dict[str, str]:
    """``dapr-api-token`` when set, which a hosted sidecar requires."""
    token = os.environ.get("DAPR_API_TOKEN")
    return {"dapr-api-token": token} if token else {}


async def main() -> None:
    user_token = os.environ.get(USER_TOKEN_ENV)
    if not user_token:
        sys.exit(f"set {USER_TOKEN_ENV} to the user's access token to run as them")

    # These headers go on every call; the session headers are added per call,
    # never to this object.
    mcp_server = MCPServerHTTP(url=_mcp_url(), headers=_extra_headers())

    agent = Agent(
        role="Personal Assistant",
        goal="Answer questions about the user's own data",
        backstory="You use the user's tools to look things up for them.",
        mcps=[mcp_server],
        llm=os.getenv("CREWAI_LLM", "openai/gpt-4o-mini"),
    )
    task = Task(
        description="Call the whoami tool and report which user you act for.",
        expected_output="The whoami tool's answer, word for word.",
        agent=agent,
    )

    runner = DaprWorkflowAgentRunner(agent=agent, name="mcp-user-agent")
    runner.start()
    try:
        # The run is started on the first iteration, so iterate inside the block.
        with acting_as(user_token):
            async for event in runner.run_async(
                task=task, session_id="mcp-user-example-001"
            ):
                if event["type"] == "workflow_completed":
                    print(f"\nOutput: {event.get('final_response')}", flush=True)
                elif event["type"] in ("workflow_failed", "workflow_error"):
                    print(f"\nFailed: {event.get('error')}", flush=True)
    finally:
        runner.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
