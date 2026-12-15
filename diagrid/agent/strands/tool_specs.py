# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The tool names a Strands agent's model sees, and the tools they name.

Strands registers a tool under any name, an MCP tool under the server's own,
and sends that name to the model, which rejects one over 64 characters.
The durable loops here send each tool's spec under its
:func:`~diagrid.agent.core.tool_names.cap_tool_name` name instead,
and find the tool a model's tool use names by that same name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, cast

from diagrid.agent.core.tool_names import MAX_TOOL_NAME_LENGTH, cap_tool_name

if TYPE_CHECKING:
    from strands.types.tools import ToolSpec

__all__ = ["find_tool", "model_tool_specs"]


def _by_model_name(tools: Mapping[str, Any]) -> Dict[str, Any]:
    """*tools*, keyed by the name the model sees.

    Raises:
        ValueError: Two tools would show the model the same name.
    """
    named: Dict[str, Any] = {}
    owners: Dict[str, str] = {}
    for registered, tool in tools.items():
        model_name = cap_tool_name(registered)
        if model_name in owners:
            raise ValueError(
                f"tools {owners[model_name]!r} and {registered!r} would both be "
                f"named {model_name!r}"
            )
        owners[model_name] = registered
        named[model_name] = tool
    return named


def model_tool_specs(tools: Mapping[str, Any]) -> List[ToolSpec]:
    """The specs to send the model for a Strands tool registry's *tools*.

    Raises:
        ValueError: Two tools would show the model the same name.
    """
    return [
        cast("ToolSpec", {**tool.tool_spec, "name": model_name})
        for model_name, tool in _by_model_name(tools).items()
    ]


def find_tool(tools: Mapping[str, Any], name: str) -> Optional[Any]:
    """The tool in *tools* that the model calls *name*, else ``None``.

    A name within the limit is its own model name, so only a capped one
    needs the registry scanned.
    """
    if len(name) <= MAX_TOOL_NAME_LENGTH and name in tools:
        return tools[name]
    return next(
        (
            tool
            for registered, tool in tools.items()
            if cap_tool_name(registered) == name
        ),
        None,
    )
