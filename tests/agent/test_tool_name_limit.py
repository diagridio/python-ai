# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""No adapter shows the model a tool name over 64 characters.

Model providers reject such a name with a 400.  Each case builds a tool the
way its adapter does, records the names the model is offered, and calls the
tool by the name offered, which must reach the tool with its own name.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, List, Optional
from unittest import mock

import pytest

pytest.importorskip("crewai")
pytest.importorskip("dapr_agents")
pytest.importorskip("langchain_mcp_adapters")
pytest.importorskip("strands")

from crewai.tools import BaseTool as CrewAIBaseTool  # noqa: E402
from dapr_agents.tool.base import AgentTool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from langchain_mcp_adapters.tools import (  # noqa: E402
    convert_mcp_tool_to_langchain_tool,
)
from mcp.types import CallToolResult, TextContent, Tool  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from strands.tools.mcp import MCPAgentTool  # noqa: E402

import diagrid.agent.langgraph.mcp as lg_mcp  # noqa: E402
from diagrid.agent.core.tool_names import (  # noqa: E402
    MAX_TOOL_NAME_LENGTH,
    cap_tool_name,
    sanitize_tool_name,
)
from diagrid.agent.crewai import runner as crewai_runner  # noqa: E402
from diagrid.agent.crewai.workflow import (  # noqa: E402
    clear_tool_registry,
    get_registered_tool,
    register_tool,
)
from diagrid.agent.strands.tool_specs import find_tool, model_tool_specs  # noqa: E402

VALID_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
LONG_FUNCTION_NAME = "summarize_" + "the_most_recently_updated_" * 3 + "issues"
# An MCP tool named after the server URL it was reached through, then the tool.
LONG_MCP_NAME = (
    "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my-tools_mcp_whoami"
)
_SCHEMA = {"type": "object", "properties": {}}


@dataclass
class Offer:
    """The names a model is offered, and a call by one of them.

    ``call`` returns the name the tool was reached by, or is ``None`` when the
    framework refuses to build such a tool at all.
    """

    names: List[str]
    call: Optional[Callable[[str], str]]


class _RecordingSession:
    """An MCP client session that records the names its tools are called by."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    async def call_tool(self, name: str, arguments: Any, **kwargs: Any) -> Any:
        self.calls.append(name)
        return CallToolResult(content=[TextContent(type="text", text="ok")])


def _langgraph(name: str) -> Offer:
    session = _RecordingSession()
    mcp_tool = Tool(name=name, inputSchema=_SCHEMA)
    listed = [convert_mcp_tool_to_langchain_tool(session, mcp_tool)]
    with mock.patch.object(
        lg_mcp, "load_mcp_tools", mock.AsyncMock(return_value=listed)
    ):
        tools = asyncio.run(
            lg_mcp.load_run_tools(lg_mcp.sidecar_connection("http://x"))
        )
    by_name = {tool.name: tool for tool in tools}

    def call(model_name: str) -> str:
        asyncio.run(by_name[model_name].ainvoke({}))
        return session.calls[-1]

    return Offer([convert_to_openai_tool(t)["function"]["name"] for t in tools], call)


def _dapr_agents(name: str) -> Offer:
    # dapr-agents builds every tool, an MCP one included, as an AgentTool, and
    # AgentTool refuses a name over 64 characters, so the model never sees one.
    async def run() -> str:
        """Run the tool."""
        return "ok"

    with pytest.raises(ValidationError, match="max 64"):
        AgentTool(name=name, description="d", func=run)
    return Offer([], None)


class _CrewAITool(CrewAIBaseTool):
    name: str = "tool"
    description: str = "A tool."

    def _run(self) -> str:
        return "ok"


def _crewai(name: str) -> Offer:
    tool = _CrewAITool(name=name)
    runner = object.__new__(crewai_runner.DaprWorkflowAgentRunner)
    definition = runner._create_tool_definition(tool)
    register_tool(definition.name, tool, definition)

    def call(model_name: str) -> str:
        found = get_registered_tool(model_name)
        assert found is tool
        return str(found.name)

    return Offer([definition.name], call)


class _RecordingMCPClient:
    """Stands in for Strands' ``MCPClient``: records the names called."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    async def call_tool_async(self, tool_use_id: str, name: str, **kwargs: Any) -> Any:
        self.calls.append(name)
        return {"toolUseId": tool_use_id, "status": "success", "content": []}


def _strands(name: str) -> Offer:
    client = _RecordingMCPClient()
    tool = MCPAgentTool(Tool(name=name, inputSchema=_SCHEMA), client)
    registry = {tool.tool_name: tool}

    def call(model_name: str) -> str:
        found = find_tool(registry, model_name)
        assert found is not None
        tool_use = {"toolUseId": "t0", "name": model_name, "input": {}}

        async def drain() -> None:
            async for _ in found.stream(tool_use, {}):
                pass

        asyncio.run(drain())
        return client.calls[-1]

    return Offer([spec["name"] for spec in model_tool_specs(registry)], call)


def _core(name: str) -> Offer:
    # A custom framework names its own tools and runs its own loop, so the
    # core API's part is the helper it names them with.
    tools = {cap_tool_name(name): SimpleNamespace(name=name)}
    return Offer(list(tools), lambda model_name: tools[model_name].name)


@pytest.fixture(autouse=True)
def _clean_crewai_registry():
    clear_tool_registry()
    yield
    clear_tool_registry()


@pytest.mark.parametrize(
    "offer",
    [_langgraph, _dapr_agents, _crewai, _strands, _core],
    ids=["langgraph", "dapr-agents", "crewai", "strands", "core"],
)
@pytest.mark.parametrize(
    "name", [LONG_FUNCTION_NAME, LONG_MCP_NAME], ids=["function", "mcp"]
)
def test_model_never_sees_a_tool_name_over_64(offer, name):
    assert len(name) > MAX_TOOL_NAME_LENGTH

    offered = offer(name)

    assert all(VALID_NAME.match(n) for n in offered.names)
    if offered.call is None:
        assert offered.names == []
        return
    assert offered.names == [sanitize_tool_name(name)]
    assert offered.call(offered.names[0]) == name
