# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
A small MCP server for the LangGraph MCP example.

Serves two tools over streamable HTTP at ``/mcp``, on ``$APP_PORT`` (default
8000).  The agent reaches it through its own sidecar, with Dapr service
invocation.

Run with:
    cd examples/langgraph
    dapr run --app-id mcp-tools --app-port 8000 -- python3 mcp_server.py
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

DEFAULT_PORT = 8000

server = FastMCP(
    "langgraph-example-tools",
    host="127.0.0.1",
    port=int(os.environ.get("APP_PORT", DEFAULT_PORT)),
    # Plain JSON answers and no per-client session state, so every call can
    # pass through service invocation on its own.
    json_response=True,
    stateless_http=True,
)


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@server.tool()
def shout(text: str) -> str:
    """Return the text in upper case."""
    return text.upper()


if __name__ == "__main__":
    server.run(transport="streamable-http")
