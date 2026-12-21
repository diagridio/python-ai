# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The tool activity and the model/tool loop shared by the Strands wrappers.

:class:`~diagrid.agent.strands.durable_agent.DurableAgent` and
:class:`~diagrid.agent.strands.runner.DaprWorkflowAgentRunner` each register
their own workflow and activities under their own names, but both build the
tool activity with :func:`make_execute_tool_activity` and drive the model and
tool calls with :func:`run_agent_loop`.
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from typing import TYPE_CHECKING, Any, Callable, Generator, Optional

from dapr.ext.workflow import TaskFailedError

from diagrid.agent.strands.session import (
    SESSION_PROPAGATION,
    McpClientFactory,
    NonRetryableError,
    run_tool,
    session_error_result,
)
from diagrid.agent.strands.tool_result import tool_result_from_event
from diagrid.agent.strands.tool_specs import find_tool
from diagrid.identity.workflow import workflow_session

if TYPE_CHECKING:
    from strands.types.tools import ToolUse

logger = logging.getLogger(__name__)

ToolActivity = Callable[[Any, dict], dict]  # type: ignore[type-arg]


def make_execute_tool_activity(
    agent: Any,
    mcp_client_factory: Optional[McpClientFactory] = None,
    *,
    verbose: bool = False,
    unknown_tool_id_key: str = "toolUseId",
) -> ToolActivity:
    """Build the activity that runs one tool call of *agent* as the run's user.

    Each call returns a new function, so each wrapper registers its own under
    its own activity name.  Schedule it with ``propagation=SESSION_PROPAGATION``.

    Args:
        agent: The Strands agent whose tool registry holds the tools.
        mcp_client_factory: Builds a session-bound MCP client per activity.
        verbose: Print progress to stdout, as ``DurableAgent`` does, instead
            of logging errors only.
        unknown_tool_id_key: Key of the tool use id in the result for a tool
            the agent does not have.
    """

    def execute_tool_activity(ctx: Any, input_data: dict) -> dict:  # type: ignore[type-arg]
        """Activity that executes a single tool."""
        tool_name = input_data.get("tool_name")
        tool_use_id = input_data.get("tool_use_id")
        tool_input = input_data.get("tool_input", {})

        if verbose:
            print(
                f"[ACTIVITY:tool:{tool_name}] Executing with input: {tool_input}",
                flush=True,
            )

        try:
            tool = find_tool(agent.tool_registry.registry, tool_name or "")
            if not tool:
                return {
                    unknown_tool_id_key: tool_use_id,
                    "status": "error",
                    "content": [{"text": f"Unknown tool: {tool_name}"}],
                }

            tool_use: ToolUse = {
                "name": tool_name or "",
                "toolUseId": tool_use_id or "",
                "input": tool_input,
            }

            # Execute the tool as the run's user
            with workflow_session(ctx) as session:
                events = asyncio.run(
                    run_tool(tool, tool_use, session, mcp_client_factory)
                )
            result = events[-1] if events else None

            tool_result = tool_result_from_event(result, tool_use_id)

            if verbose:
                print(
                    f"[ACTIVITY:tool:{tool_name}] Completed: {tool_result.get('status')}",
                    flush=True,
                )
            return tool_result

        except NonRetryableError:
            raise
        except Exception as e:
            if verbose:
                print(f"[ACTIVITY:tool:{tool_name}] Error: {e}", flush=True)
            else:
                logger.error("execute_tool_activity failed for %s: %s", tool_name, e)
            traceback.print_exc()
            return {
                "toolUseId": tool_use_id,
                "status": "error",
                "content": [{"text": f"Error: {str(e)}"}],
            }

    return execute_tool_activity


def run_agent_loop(
    ctx: Any,
    messages: list[dict[str, Any]],
    *,
    system_prompt: str,
    max_iterations: int,
    call_model_activity: Any,
    execute_tool_activity: Any,
    verbose: bool = False,
) -> Generator[Any, Any, tuple[str, list[dict[str, Any]], bool]]:
    """Call the model, then each tool it asks for, until it answers.

    Use with ``yield from`` inside a workflow.  Appends each assistant turn and
    tool-result turn to *messages* in place, and returns the final text, every
    tool call made, and whether the model finished within *max_iterations*
    without an error.
    """
    completed = False
    final_text = ""
    all_tool_calls: list[dict[str, Any]] = []

    for iteration in range(max_iterations):
        if verbose:
            print(f"[WORKFLOW] Iteration {iteration + 1}", flush=True)

        # Step 1: Call the model (as an activity)
        model_result = yield ctx.call_activity(
            call_model_activity,
            input={
                "messages": messages,
                "system_prompt": system_prompt,
            },
        )

        if model_result.get("error"):
            final_text = f"Error: {model_result['error']}"
            break

        tool_uses = model_result.get("tool_uses", [])
        text = model_result.get("text", "")
        stop_reason = model_result.get("stop_reason")
        content = model_result.get("content", [])

        # Add assistant message to history
        messages.append({"role": "assistant", "content": content})

        # If no tool calls, we're done
        if not tool_uses or stop_reason == "end_turn":
            final_text = text
            completed = True
            if verbose:
                print(f"[WORKFLOW] Model finished: {stop_reason}", flush=True)
            break

        # Step 2: Execute each tool (as separate activities)
        if verbose:
            print(f"[WORKFLOW] Executing {len(tool_uses)} tools", flush=True)

        tool_results = []
        for tool_use in tool_uses:
            tool_name = tool_use.get("name")
            tool_use_id = tool_use.get("toolUseId")
            tool_input = tool_use.get("input", {})

            all_tool_calls.append(
                {
                    "tool_name": tool_name,
                    "tool_use_id": tool_use_id,
                    "input": tool_input,
                }
            )

            try:
                result = yield ctx.call_activity(
                    execute_tool_activity,
                    input={
                        "tool_name": tool_name,
                        "tool_use_id": tool_use_id,
                        "tool_input": tool_input,
                    },
                    propagation=SESSION_PROPAGATION,
                )
            except TaskFailedError as e:
                result = session_error_result(e, tool_use_id)
            tool_results.append({"toolResult": result})

        # Add tool results to messages
        messages.append({"role": "user", "content": tool_results})

    return final_text, all_tool_calls, completed
