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
    2. uv sync --all-packages --extra crewai (includes the identity extra)

Run with:
    cd examples/crewai
    USER_TOKEN=<the user's access token> diagrid dev run --id crewai-mcp-agent \
        -- python3 mcp_user_agent.py
"""

import asyncio
import os
import sys
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

from crewai import Agent, Task
from crewai.mcp import MCPServerHTTP

from diagrid.agent.crewai import DaprWorkflowAgentRunner
from diagrid.identity import acting_as

DEFAULT_SIDECAR_HOST = "127.0.0.1"
DEFAULT_SIDECAR_PORT = "3500"
DEFAULT_MCP_SERVER_NAME = "langgraph-tools"
MCP_PATH = "/mcp"
DEFAULT_PORTS = {"http": 80, "https": 443}
USER_TOKEN_ENV = "USER_TOKEN"


def _sidecar_url() -> str:
    """This app's own sidecar, found the way the identity client finds it."""
    host = os.environ.get("DAPR_RUNTIME_HOST") or DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or DEFAULT_SIDECAR_PORT
    return os.environ.get("DAPR_HTTP_ENDPOINT") or f"http://{host}:{port}"


def _mcp_url() -> str:
    """The MCP server's registered route on this app's own sidecar."""
    if os.environ.get("MCP_URL"):
        return os.environ["MCP_URL"]
    name = os.environ.get("MCP_SERVER_NAME") or DEFAULT_MCP_SERVER_NAME
    return f"{_sidecar_url()}/v1.0/diagrid/mcp/{name}{MCP_PATH}"


def _origin(url: str) -> Optional[Tuple[str, str, Optional[int]]]:
    """``url``'s scheme, host and port, or ``None`` without a host or with a bad port.

    Host case and a default port are normalised, so ``https://Sidecar`` and
    ``https://sidecar:443`` match.  Anything else must match exactly:
    ``localhost`` does not match ``127.0.0.1``.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if not parts.hostname:
        return None
    return (
        scheme,
        parts.hostname,
        port if port is not None else DEFAULT_PORTS.get(scheme),
    )


def _extra_headers(url: str) -> Dict[str, str]:
    """``dapr-api-token`` when set, which a hosted sidecar requires.

    Only for a URL on the sidecar: unlike the session headers, the CrewAI
    integration does not strip it from a request to any other host, and it
    follows a redirect off the sidecar.
    """
    token = os.environ.get("DAPR_API_TOKEN")
    origin = _origin(url)
    if not token or origin is None or origin != _origin(_sidecar_url()):
        return {}
    return {"dapr-api-token": token}


async def main() -> None:
    user_token = os.environ.get(USER_TOKEN_ENV)
    if not user_token:
        sys.exit(f"set {USER_TOKEN_ENV} to the user's access token to run as them")

    # These headers go on every call; the session headers are added per call,
    # never to this object.
    url = _mcp_url()
    mcp_server = MCPServerHTTP(url=url, headers=_extra_headers(url))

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
