# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
LangGraph MCP Example: call MCP tools as the run's user

A two-node graph that lists an MCP server's tools and calls one of them.  Both
nodes run as durable activities under the run's workflow session, so the MCP
calls go through the app's sidecar on behalf of the user who started the run.

Each node loads the tools itself, on every run.  A tool list fetched under
one user's session is never reused for another.

Prerequisites:
    - The MCP server from mcp_server.py, running as app ``mcp-tools``
    - Install dependencies: uv sync --all-packages --extra langgraph --extra identity

Run with:
    cd examples/langgraph
    dapr run --app-id langgraph-mcp --resources-path ./resources -- python3 mcp_agent.py
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph

from diagrid.agent.langgraph import DaprWorkflowGraphRunner
from diagrid.agent.langgraph.mcp import load_run_tools, sidecar_connection

DEFAULT_SIDECAR_HOST = "127.0.0.1"
DEFAULT_SIDECAR_PORT = "3500"
DEFAULT_MCP_APP_ID = "mcp-tools"


def _mcp_url() -> str:
    """The MCP server's endpoint, through this app's own sidecar."""
    if os.environ.get("MCP_URL"):
        return os.environ["MCP_URL"]
    # The same lookup the identity client uses, so the session goes here.
    host = os.environ.get("DAPR_RUNTIME_HOST") or DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or DEFAULT_SIDECAR_PORT
    sidecar = os.environ.get("DAPR_HTTP_ENDPOINT") or f"http://{host}:{port}"
    app_id = os.environ.get("MCP_APP_ID", DEFAULT_MCP_APP_ID)
    return f"{sidecar}/v1.0/invoke/{app_id}/method/mcp"


def _extra_headers() -> Dict[str, str]:
    """``dapr-api-token`` when set, which a hosted sidecar requires."""
    token = os.environ.get("DAPR_API_TOKEN")
    return {"dapr-api-token": token} if token else {}


# Holds no credential, so one connection serves every run.
CONNECTION = sidecar_connection(_mcp_url(), headers=_extra_headers())


class State(TypedDict):
    tool: str
    arguments: Dict[str, Any]
    tools: List[str]
    result: str


async def list_tools(state: State) -> dict:
    """List the tools this run's user can see."""
    tools = await load_run_tools(CONNECTION)
    names = sorted(tool.name for tool in tools)
    print(f"  [list_tools] {names}", flush=True)
    return {"tools": names}


async def call_tool(state: State) -> dict:
    """Call the requested tool as this run's user."""
    if state["tool"] not in state["tools"]:
        return {"result": f"no tool named {state['tool']!r}"}
    tools = {tool.name: tool for tool in await load_run_tools(CONNECTION)}
    blocks = await tools[state["tool"]].ainvoke(state["arguments"])
    if isinstance(blocks, str):
        result = blocks
    else:
        result = "".join(b["text"] for b in blocks if b.get("type") == "text")
    print(f"  [call_tool] {state['tool']} -> {result}", flush=True)
    return {"result": result}


def build_graph() -> StateGraph:
    graph = StateGraph(State)
    graph.add_node("list_tools", list_tools)
    graph.add_node("call_tool", call_tool)
    graph.add_edge(START, "list_tools")
    graph.add_edge("list_tools", "call_tool")
    graph.add_edge("call_tool", END)
    return graph


async def main() -> None:
    runner = DaprWorkflowGraphRunner(
        graph=build_graph().compile(), max_steps=10, name="mcp_agent"
    )
    runner.start()
    try:
        input_state = {
            "tool": "add",
            "arguments": {"a": 2, "b": 3},
            "tools": [],
            "result": "",
        }
        async for event in runner.run_async(
            input=input_state, thread_id="mcp-example-001"
        ):
            if event["type"] == "workflow_completed":
                print(f"\nOutput: {event.get('output')}", flush=True)
            elif event["type"] in ("workflow_failed", "workflow_error"):
                print(f"\nFailed: {event.get('error')}", flush=True)
    finally:
        runner.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
