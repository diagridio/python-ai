# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tool names that LLM providers accept.

Providers such as OpenAI and Bedrock reject a tool whose name does not match
``^[a-zA-Z0-9_-]{1,64}$`` with a 400.
:func:`sanitize_tool_name` makes any name match it,
and :func:`cap_tool_name` shortens only a name over the length limit.
"""

import hashlib
import re

__all__ = [
    "MAX_TOOL_NAME_LENGTH",
    "UNKNOWN_TOOL_NAME",
    "cap_tool_name",
    "sanitize_tool_name",
]

MAX_TOOL_NAME_LENGTH = 64
"""The longest tool name LLM providers accept."""

UNKNOWN_TOOL_NAME = "unknown_tool"
"""The name of a tool whose name has no valid character left."""

# Hex digits of the hash that keeps a shortened tool name unique.
_TOOL_NAME_HASH_LENGTH = 8
_INVALID_TOOL_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_-]")
_REPEATED_UNDERSCORES = re.compile(r"_+")


def sanitize_tool_name(name: str) -> str:
    """Make *name* a valid tool name for LLM providers: ``^[a-zA-Z0-9_-]{1,64}$``.

    A longer name is cut and ends in a hash of the whole name,
    as CrewAI's own ``sanitize_tool_name`` does,
    so two names that share a long prefix stay distinct.
    The hash is SHA-256, never Python's ``hash()``,
    so a name is the same in every process and on every replay.
    Unlike CrewAI it keeps case and hyphens.
    It still rewrites a name within the limit that has an invalid character
    or a doubled, leading or trailing underscore.
    """
    sanitized = _INVALID_TOOL_NAME_CHARS.sub("_", name)
    sanitized = _REPEATED_UNDERSCORES.sub("_", sanitized).strip("_")
    if not sanitized:
        return UNKNOWN_TOOL_NAME
    if len(sanitized) <= MAX_TOOL_NAME_LENGTH:
        return sanitized
    digest = hashlib.sha256(sanitized.encode()).hexdigest()[:_TOOL_NAME_HASH_LENGTH]
    suffix = f"_{digest}"
    prefix = sanitized[: MAX_TOOL_NAME_LENGTH - len(suffix)].rstrip("_-")
    return prefix + suffix


def cap_tool_name(name: str) -> str:
    """*name*, or its :func:`sanitize_tool_name` form if it is over the limit.

    A name within the limit comes back unchanged, whatever its characters,
    so tool calls a run already recorded under it still find the tool.
    """
    if len(name) <= MAX_TOOL_NAME_LENGTH:
        return name
    return sanitize_tool_name(name)
