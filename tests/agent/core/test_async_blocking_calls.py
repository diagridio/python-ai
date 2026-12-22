# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""No coroutine calls the workflow client directly.

Its methods are blocking gRPC calls. On the event loop, one that waits for Dapr
also stops the server from answering Dapr, which can be what it waits for.
Checked in the source, so it covers HolmesGPT, whose package is not installed
here, and runners added later.
"""

import ast
from pathlib import Path
from typing import Iterator

import pytest

import diagrid.agent.core

AGENT_DIR = Path(diagrid.agent.core.__file__).parent.parent
BLOCKING = {
    "schedule_new_workflow",
    "get_workflow_state",
    "get_workflow_status",
    "raise_workflow_event",
}


def calls_in_coroutines(node: ast.AST, in_coroutine: bool = False) -> Iterator[str]:
    for child in ast.iter_child_nodes(node):
        inside = in_coroutine
        if isinstance(child, ast.AsyncFunctionDef):
            inside = True
        elif isinstance(child, (ast.FunctionDef, ast.Lambda)):
            inside = False
        elif (
            inside
            and isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr in BLOCKING
        ):
            yield f"line {child.lineno}: {child.func.attr}"
        yield from calls_in_coroutines(child, inside)


@pytest.mark.parametrize(
    "path",
    sorted(AGENT_DIR.rglob("*.py")),
    ids=lambda path: str(path.relative_to(AGENT_DIR)),
)
def test_no_blocking_workflow_call_on_the_event_loop(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert list(calls_in_coroutines(tree)) == []
