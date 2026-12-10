# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A dapr-agents ``DurableAgent`` with a scripted LLM and a stub tool.

The LLM asks for ``RunShape.calls_in_turn(turn)`` tool calls on each of the
shape's turns and answers without tools after the last one.  Every assistant
message and tool result is ``RunShape.payload_bytes`` long, the same shape
``history_size.build_history`` models.
"""

from __future__ import annotations

import json
from importlib import metadata
from typing import Any, Dict, Iterable, List

import pytest

from tests.perf import history_size as hs

# The first dapr-agents release with ``tool_call_headers``, which makes
# ``run_tool`` propagate the run's own history.
MIN_DAPR_AGENTS = (1, 2, 0)
AGENT_NAME = "assistant"


def require_dapr_agents(*, fail: bool) -> None:
    """Skip, or fail when ``fail``, if dapr-agents is older than 1.2.0."""
    try:
        version = metadata.version("dapr-agents")
    except metadata.PackageNotFoundError:
        version = "(not installed)"
    release = tuple(int(p) for p in version.split(".")[:3] if p.isdigit())
    if release < MIN_DAPR_AGENTS:
        message = f"dapr-agents {version} predates tool_call_headers (needs >=1.2.0)"
        if fail:
            pytest.fail(message)
        pytest.skip(message)


def _role(message: Any) -> Any:
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "role", None)


def tool_call(turn: int, index: int) -> Dict[str, Any]:
    call_id = f"call_{turn:03d}_{index:02d}"
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "lookup", "arguments": json.dumps({"query": call_id})},
    }


def build_agent(shape: hs.RunShape) -> Any:
    """A ``DurableAgent`` that runs ``shape`` with headers on every tool call."""
    from dapr_agents import DurableAgent, tool
    from dapr_agents.agents.configs import AgentExecutionConfig, ToolExecutionMode
    from dapr_agents.llm.chat import ChatClientBase
    from dapr_agents.types.message import (
        AssistantMessage,
        LLMChatCandidate,
        LLMChatResponse,
    )

    class ScriptedLLM(ChatClientBase):
        def generate(self, messages: Iterable[Any] = (), **_: Any) -> Any:
            turn = 1 + sum(_role(m) == "assistant" for m in messages or [])
            if turn > shape.llm_turns:
                message = AssistantMessage(content="done")
            else:
                calls: List[Dict[str, Any]] = [
                    tool_call(turn, i) for i in range(shape.calls_in_turn(turn))
                ]
                message = AssistantMessage(
                    content=hs._payload(shape.payload_bytes, f"llm {turn}"),
                    tool_calls=calls,
                )
            return LLMChatResponse(results=[LLMChatCandidate(message=message)])

        @classmethod
        def from_prompty(cls, *_: Any, **__: Any) -> Any:
            raise NotImplementedError

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return hs._payload(shape.payload_bytes, query)

    mode = (
        ToolExecutionMode.SEQUENTIAL if shape.sequential else ToolExecutionMode.PARALLEL
    )
    return DurableAgent(
        name=AGENT_NAME,
        llm=ScriptedLLM(),
        tools=[lookup],
        execution=AgentExecutionConfig(
            max_iterations=shape.llm_turns + 1, tool_execution_mode=mode
        ),
        tool_call_headers=lambda start: {},
    )
