# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for the tool names the CrewAI runner gives the LLM."""

import re
from unittest import mock

import pytest
from crewai.mcp.config import MCPServerHTTP
from crewai.tools.mcp_native_tool import MCPNativeTool

from diagrid.agent.core.tool_names import MAX_TOOL_NAME_LENGTH
from diagrid.agent.crewai import mcp_session, runner as runner_mod
from diagrid.agent.crewai import workflow as workflow_mod
from diagrid.agent.crewai.mcp_session import SessionMCPTool
from diagrid.agent.crewai.models import ExecuteToolInput, ToolCall
from diagrid.agent.crewai.workflow import clear_tool_registry, get_registered_tool

VALID_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MCP_URL = "http://127.0.0.1:3500/v1.0/invoke/mcp/method/mcp"
# How CrewAI names a tool from an MCP server reached through the sidecar:
# the server URL, then the tool.  71 characters once sanitized.
LONG_SERVER = "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my-tools_mcp"
LONG_MCP_NAME = f"{LONG_SERVER}_whoami"
# Pinned so a change to the scheme, which would rename tools that runs
# already in flight call by name, fails here.
LONG_MCP_CAPPED = "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my_95e4803b"
LONG_MCP_OTHER_CAPPED = (
    "http-prj0001_7f000001_nip_io_30443_v1_0_diagrid_mcp_my_52f66f8f"
)


@pytest.fixture(autouse=True)
def _clean_registry():
    clear_tool_registry()
    yield
    clear_tool_registry()


@pytest.fixture
def runner_cls(monkeypatch):
    def fake_base_init(self, name, **kwargs):
        self._name, self._state_store = name, None

    cls = runner_mod.DaprWorkflowAgentRunner
    monkeypatch.setattr(runner_mod.BaseWorkflowRunner, "__init__", fake_base_init)
    monkeypatch.setattr(cls, "_register_agent_metadata", lambda self, **kw: None)
    monkeypatch.setattr(cls, "_register_workflow_components", lambda s: None)
    return cls


def _session_tool(tool_name: str) -> SessionMCPTool:
    native = MCPNativeTool(
        client_factory=mock.Mock(side_effect=AssertionError("client used")),
        tool_name=tool_name,
        tool_schema={"description": "Who am I"},
        server_name=LONG_SERVER,
    )
    return SessionMCPTool(native, MCPServerHTTP(url=MCP_URL))


def test_runner_lists_and_looks_up_a_long_mcp_tool_by_its_capped_name(
    monkeypatch, runner_cls
):
    whoami, whereami = _session_tool("whoami"), _session_tool("whereami")
    resolve = mock.Mock(return_value=[whoami, whereami])
    monkeypatch.setattr(mcp_session, "resolve_session_mcp_tools", resolve)
    agent = mock.Mock(tools=[], mcps=[MCPServerHTTP(url=MCP_URL)], max_iter=5)
    runner_cls(agent, name="agent")

    (source,) = workflow_mod._tool_sources
    names = [d.name for d in source()]
    assert names[0] == LONG_MCP_CAPPED
    assert len(set(names)) == 2
    assert all(VALID_NAME.match(n) for n in names)
    # The name the LLM is shown is the one a tool call is dispatched by.
    assert get_registered_tool(names[0]) is whoami
    assert get_registered_tool(names[1]) is whereami
    # A later listing, as on another replica or a replay, gives the same names.
    assert [d.name for d in source()] == names


def test_static_tool_with_a_long_function_name_is_capped(runner_cls):
    def a_tool_whose_function_name_runs_well_past_the_sixty_four_char_limit():
        """Does a thing."""

    static = mock.Mock(
        func=a_tool_whose_function_name_runs_well_past_the_sixty_four_char_limit,
        spec=["func", "description"],
    )
    static.description = "static"
    agent = mock.Mock(tools=[static], mcps=[], max_iter=5)
    runner = runner_cls(agent, name="agent")

    (definition,) = runner._get_agent_config().tool_definitions
    assert VALID_NAME.match(definition.name)
    assert definition.name.startswith("a_tool_whose_function_name")
    assert len(definition.name) == MAX_TOOL_NAME_LENGTH
    assert get_registered_tool(definition.name) is static


def test_tool_call_by_capped_name_runs_the_mcp_tool(monkeypatch, runner_cls):
    whoami = _session_tool("whoami")
    resolve = mock.Mock(return_value=[whoami])
    monkeypatch.setattr(mcp_session, "resolve_session_mcp_tools", resolve)
    execute = mock.Mock(return_value="me")
    monkeypatch.setattr(workflow_mod, "_execute_tool", execute)
    agent = mock.Mock(tools=[], mcps=[MCPServerHTTP(url=MCP_URL)], max_iter=5)
    runner_cls(agent, name="agent")

    call = ExecuteToolInput(
        tool_call=ToolCall(id="call-1", name=LONG_MCP_CAPPED, args={}),
        agent_role="role",
        session_id="session",
    )
    ctx = mock.Mock(workflow_id="run-1")
    output = workflow_mod._execute_tool_call(ctx, call.to_dict())

    assert output["tool_result"]["error"] is None
    assert output["tool_result"]["result"] == "me"
    execute.assert_called_once_with(whoami, {})


def test_mcp_tool_whose_capped_name_is_a_static_tool_is_skipped(
    monkeypatch, runner_cls
):
    whoami = _session_tool("whoami")
    resolve = mock.Mock(return_value=[whoami])
    monkeypatch.setattr(mcp_session, "resolve_session_mcp_tools", resolve)
    static = mock.Mock(spec=["func", "description"], description="static")
    static.func.__name__ = LONG_MCP_CAPPED
    agent = mock.Mock(tools=[static], mcps=[MCPServerHTTP(url=MCP_URL)], max_iter=5)
    runner_cls(agent, name="agent")

    (source,) = workflow_mod._tool_sources
    assert source() == []
    assert get_registered_tool(LONG_MCP_CAPPED) is static
