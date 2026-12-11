#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: a CrewAI agent that calls an MCP tool as the user

The agent's MCP server is another app, reached through this app's own sidecar
with service invocation. Each MCP tool call runs as a workflow activity under
the run's workflow session, and the tools are listed the same way before each
LLM call, so each request carries the run's x-diagrid-workflow-session and
x-diagrid-workflow-execution headers. A server
that requires a user sees who the run acts for; a run without a user sends
neither header, and a refused session is shown to the model as a tool error.

Prerequisites:
    1. An MCP server app that requires a user, with app ID $MCP_APP_ID
       (default: user-mcp), serving streamable HTTP at /mcp
    2. pip install 'diagrid[crewai,identity]'

Run with Dapr:
    dapr run --app-id crewai-mcp-agent --app-port 5001 \
        --resources-path ./resources -- python3 mcp_user_agent.py
"""

import os

from crewai import Agent
from crewai.mcp import MCPServerHTTP

from diagrid.agent.crewai import DaprWorkflowAgentRunner


def _sidecar_url() -> str:
    host = os.getenv("DAPR_RUNTIME_HOST") or "127.0.0.1"
    port = os.getenv("DAPR_HTTP_PORT") or "3500"
    return os.getenv("DAPR_HTTP_ENDPOINT") or f"http://{host}:{port}"


def main() -> None:
    mcp_app_id = os.getenv("MCP_APP_ID") or "user-mcp"
    # The headers here are copied for each call; the session headers are added
    # to the copy, never to this object.
    mcp_server = MCPServerHTTP(
        url=f"{_sidecar_url()}/v1.0/invoke/{mcp_app_id}/method/mcp",
        headers={"x-example": "crewai-mcp"},
    )

    agent = Agent(
        role="Personal Assistant",
        goal="Answer questions about the user's own data",
        backstory="You use the user's tools to look things up for them.",
        mcps=[mcp_server],
        llm=os.getenv("CREWAI_LLM", "openai/gpt-4o-mini"),
    )

    runner = DaprWorkflowAgentRunner(agent=agent, name="mcp-user-agent")
    runner.serve(port=int(os.getenv("APP_PORT", "5001")))


if __name__ == "__main__":
    main()
