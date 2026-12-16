# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Dapr Workflow definitions for durable CrewAI agent execution."""

import json
import logging
import threading
from collections import OrderedDict
from datetime import timedelta
from typing import Any, Callable, Generator, Optional

from dapr.ext.workflow import (
    DaprWorkflowContext,
    WorkflowActivityContext,
    RetryPolicy,
    TaskFailedError,
)

# dapr 1.19.0 defines NonRetryableError only in this private module and does
# not re-export it from dapr.ext.workflow; move to the public name once it does.
from dapr.ext.workflow._durabletask.task import NonRetryableError

from diagrid.identity.errors import WorkflowSessionError
from diagrid.identity.workflow import (
    SESSION_PROPAGATION,
    map_session_error,
    workflow_session,
)

from .models import (
    AgentConfig,
    AgentWorkflowInput,
    AgentWorkflowOutput,
    CallLlmInput,
    CallLlmOutput,
    ExecuteToolInput,
    ExecuteToolOutput,
    Message,
    MessageRole,
    TaskConfig,
    ToolCall,
    ToolResult,
    ToolDefinition,
)

logger = logging.getLogger(__name__)


# Global tool registry - tools are registered by the runner
_tool_registry: dict[str, Any] = {}
_tool_definitions: dict[str, ToolDefinition] = {}
# Called under the run's session; each registers its tools, returns their defs.
_tool_sources: list[Callable[[], list[ToolDefinition]]] = []
_default_workflow_input_factory: Optional[Callable[[str], dict[str, Any]]] = None

# The registry is shared by every run on this replica, so the tools a source
# listed are kept per run (workflow instance ID): the model sees, and a tool
# call may use, only what that run's own listing showed.  Each run lists once
# per replica, not on every LLM turn; the oldest runs are dropped past the cap.
_RUN_LISTINGS_MAX = 1024
_run_listings: "OrderedDict[str, list[ToolDefinition]]" = OrderedDict()
_session_tool_names: set[str] = set()
_run_listings_lock = threading.Lock()


def register_tool(
    name: str, tool: Any, definition: Optional[ToolDefinition] = None
) -> None:
    """Register a tool for use by the execute_tool activity.

    Args:
        name: The tool name
        tool: The actual tool object (CrewAI BaseTool or callable)
        definition: Optional serializable tool definition
    """
    _tool_registry[name] = tool
    if definition:
        _tool_definitions[name] = definition


def get_registered_tool(name: str) -> Optional[Any]:
    """Get a registered tool by name."""
    return _tool_registry.get(name)


def get_tool_definition(name: str) -> Optional[ToolDefinition]:
    """Get a tool definition by name."""
    return _tool_definitions.get(name)


def set_default_workflow_input_factory(
    factory: Callable[[str], dict[str, Any]],
) -> None:
    """Store a factory that builds AgentWorkflowInput dicts from a task string."""
    global _default_workflow_input_factory
    _default_workflow_input_factory = factory


def clear_tool_registry() -> None:
    """Clear all registered tools."""
    global _default_workflow_input_factory
    _tool_registry.clear()
    _tool_definitions.clear()
    _tool_sources.clear()
    _default_workflow_input_factory = None
    with _run_listings_lock:
        _run_listings.clear()
        _session_tool_names.clear()


def register_tool_source(source: Callable[[], list[ToolDefinition]]) -> None:
    """Add tools listed per run, as its user, on the run's first LLM call."""
    _tool_sources.append(source)


def _run_tool_definitions(
    ctx: WorkflowActivityContext, refresh: bool = False
) -> list[ToolDefinition]:
    """The tools the sources list for this run; call it under its session.

    Listed on the run's first use on this replica and reused after that, so
    a tool the server adds or removes mid-run shows up only when *refresh*
    lists again.
    """
    run_id = ctx.workflow_id
    if not refresh:
        with _run_listings_lock:
            cached = _run_listings.get(run_id)
            if cached is not None:
                _run_listings.move_to_end(run_id)
                return cached
    definitions: list[ToolDefinition] = []
    for source in _tool_sources:
        definitions.extend(source())
    with _run_listings_lock:
        _run_listings[run_id] = definitions
        _run_listings.move_to_end(run_id)
        while len(_run_listings) > _RUN_LISTINGS_MAX:
            _run_listings.popitem(last=False)
        _session_tool_names.update(d.name for d in definitions)
    return definitions


def agent_workflow(
    ctx: DaprWorkflowContext, input_data: dict[str, Any]
) -> Generator[Any, Any, Any]:
    """Dapr Workflow that orchestrates a CrewAI agent execution.

    This workflow:
    1. Calls the LLM to get the next action (as an activity)
    2. If the LLM returns tool calls, executes each tool (as separate activities)
    3. Loops back until the LLM returns a final response

    All iterations run within a single workflow instance, making the entire
    agent execution durable and resumable.

    Args:
        ctx: The Dapr workflow context
        input_data: Dictionary containing AgentWorkflowInput data

    Returns:
        AgentWorkflowOutput as a dictionary
    """
    # Deserialize input - handle orchestrator calls with {"task": "..."}
    if "agent_config" in input_data:
        workflow_input = AgentWorkflowInput.from_dict(input_data)
    elif _default_workflow_input_factory is not None:
        task = input_data.get("task", "")
        workflow_input = AgentWorkflowInput.from_dict(
            _default_workflow_input_factory(task)
        )
    else:
        raise ValueError(
            "Received input without 'agent_config' and no default factory is set. "
            "Ensure the runner has been started before the workflow is invoked."
        )

    # Retry policy for activities
    retry_policy = RetryPolicy(
        max_number_of_attempts=3,
        first_retry_interval=timedelta(seconds=1),
        backoff_coefficient=2.0,
        max_retry_interval=timedelta(seconds=30),
    )

    iteration = workflow_input.iteration

    # Main agent loop - runs until final response or max iterations
    while iteration < workflow_input.max_iterations:
        # Activity: Call LLM to get next action
        llm_input = CallLlmInput(
            agent_config=workflow_input.agent_config,
            task_config=workflow_input.task_config,
            messages=workflow_input.messages,
        )

        llm_output_data = yield ctx.call_activity(
            call_llm_activity,
            input=llm_input.to_dict(),
            propagation=SESSION_PROPAGATION,
            retry_policy=retry_policy,
        )
        llm_output = CallLlmOutput.from_dict(llm_output_data)

        # Handle LLM errors
        if llm_output.error:
            return AgentWorkflowOutput(
                final_response=None,
                messages=workflow_input.messages,
                iterations=iteration,
                status="error",
                error=llm_output.error,
            ).to_dict()

        # Add LLM response to messages
        workflow_input.messages.append(llm_output.message)

        # If this is a final response (no tool calls), return
        if llm_output.is_final:
            return AgentWorkflowOutput(
                final_response=llm_output.message.content,
                messages=workflow_input.messages,
                iterations=iteration + 1,
                status="completed",
            ).to_dict()

        # Execute each tool call sequentially (CrewAI executes one at a time
        # to allow the LLM to reflect on each result)
        for tool_call in llm_output.message.tool_calls:
            tool_input = ExecuteToolInput(
                tool_call=tool_call,
                agent_role=workflow_input.agent_config.role,
                session_id=workflow_input.session_id,
            )

            try:
                tool_output_data = yield ctx.call_activity(
                    execute_tool_activity,
                    input=tool_input.to_dict(),
                    retry_policy=retry_policy,
                    propagation=SESSION_PROPAGATION,
                )
                tool_output = ExecuteToolOutput.from_dict(tool_output_data)
            except TaskFailedError as e:
                # Show any NonRetryableError to the LLM as the tool's error so
                # it can answer the user.  The tool activity raises one only
                # for a refused session (map_session_error); a new one raised
                # there would reach the model the same way.
                if e.details.error_type != NonRetryableError.__name__:
                    raise
                tool_output = ExecuteToolOutput(
                    tool_result=ToolResult(
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                        result=None,
                        error=e.details.message,
                    )
                )

            # Create tool result message — include error text so the
            # LLM can see what went wrong and self-correct.
            tr = tool_output.tool_result
            if tr.error:
                content = f"Error: {tr.error}"
            elif tr.result is not None:
                content = str(tr.result)
            else:
                content = ""
            tool_result_message = Message(
                role=MessageRole.TOOL,
                content=content,
                tool_call_id=tr.tool_call_id,
                name=tr.tool_name,
            )
            workflow_input.messages.append(tool_result_message)

            # If tool has result_as_answer, return immediately
            if tool_output.result_as_answer:
                return AgentWorkflowOutput(
                    final_response=str(tool_output.tool_result.result),
                    messages=workflow_input.messages,
                    iterations=iteration + 1,
                    status="completed",
                ).to_dict()

        # Increment iteration counter
        iteration += 1

    # Max iterations reached
    return AgentWorkflowOutput(
        final_response=None,
        messages=workflow_input.messages,
        iterations=iteration,
        status="max_iterations_reached",
        error=f"Max iterations ({workflow_input.max_iterations}) reached",
    ).to_dict()


def call_llm_activity(
    ctx: WorkflowActivityContext, input_data: dict[str, Any]
) -> dict[str, Any]:
    """Activity that calls the LLM model to decide the next action.

    This activity uses the LiteLLM library (via CrewAI's LLM class) to call
    the configured model with the conversation history and tool definitions.

    Args:
        ctx: The workflow activity context
        input_data: Dictionary containing CallLlmInput data

    Returns:
        CallLlmOutput as a dictionary
    """
    llm_input = CallLlmInput.from_dict(input_data)

    try:
        # Import LiteLLM for model calls
        from litellm import completion

        # Build messages for the LLM
        messages = []

        # Add system message with agent context
        system_content = _build_system_prompt(
            llm_input.agent_config, llm_input.task_config
        )
        messages.append(
            {
                "role": "system",
                "content": system_content,
            }
        )

        # Convert workflow messages to LiteLLM format
        for msg in llm_input.messages:
            if msg.role == MessageRole.USER:
                messages.append(
                    {
                        "role": "user",
                        "content": msg.content or "",
                    }
                )
            elif msg.role == MessageRole.ASSISTANT:
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                }
                if msg.content:
                    assistant_msg["content"] = msg.content
                if msg.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.args),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                messages.append(assistant_msg)
            elif msg.role == MessageRole.TOOL:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "",
                        "name": msg.name or "",
                        "content": msg.content or "",
                    }
                )

        # Build tool definitions for the LLM
        tools: list[dict[str, Any]] = []
        session_defs: list[ToolDefinition] = []
        if _tool_sources:
            with workflow_session(ctx):
                session_defs = _run_tool_definitions(ctx)
        for tool_def in [*llm_input.agent_config.tool_definitions, *session_defs]:
            func_schema: dict[str, Any] = {
                "name": tool_def.name,
                "description": tool_def.description,
            }
            if tool_def.parameters:
                func_schema["parameters"] = tool_def.parameters
            else:
                # Default to empty object schema if no parameters defined
                func_schema["parameters"] = {
                    "type": "object",
                    "properties": {},
                }
            tools.append({"type": "function", "function": func_schema})

        # Call the LLM
        from diagrid.agent.core.telemetry import get_tracer

        _tracer = get_tracer("crewai.agent")
        _span = _tracer.start_span("LLM.completion") if _tracer else None
        if _span:
            _span.set_attribute("llm.model", llm_input.agent_config.model)
        try:
            response = completion(
                model=llm_input.agent_config.model,
                messages=messages,
                tools=tools if tools else None,
            )
        except Exception:
            if _span:
                _span.set_attribute("error", True)
            raise
        finally:
            if _span:
                _span.end()

        # Parse response
        choice = response.choices[0]
        response_message = choice.message

        # Extract tool calls
        tool_calls = []
        if response_message.tool_calls:
            for tc in response_message.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}

                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        args=args,
                    )
                )

        # Create response message
        output_message = Message(
            role=MessageRole.ASSISTANT,
            content=response_message.content,
            tool_calls=tool_calls,
        )

        # Determine if this is a final response (no tool calls)
        is_final = len(tool_calls) == 0

        return CallLlmOutput(
            message=output_message,
            is_final=is_final,
        ).to_dict()

    except Exception:
        logger.exception("Error calling LLM")
        raise


def _build_system_prompt(agent_config: AgentConfig, task_config: TaskConfig) -> str:
    """Build the system prompt for the agent."""
    # Use custom template if provided, otherwise build default
    if agent_config.system_template:
        return agent_config.system_template.format(
            role=agent_config.role,
            goal=agent_config.goal,
            backstory=agent_config.backstory,
            task_description=task_config.description,
            expected_output=task_config.expected_output,
        )

    return f"""You are {agent_config.role}.

Your Goal: {agent_config.goal}

Background: {agent_config.backstory}

Current Task:
{task_config.description}

Expected Output:
{task_config.expected_output}

{f"Additional Context: {task_config.context}" if task_config.context else ""}

Instructions:
- Use the available tools when needed to complete the task
- Think step by step about what you need to do
- When you have the final answer, provide it clearly without using tools
- Be concise but thorough in your responses"""


def execute_tool_activity(
    ctx: WorkflowActivityContext, input_data: dict[str, Any]
) -> dict[str, Any]:
    """Activity that executes a single CrewAI tool.

    This activity runs under the run's workflow session, so MCP tools call
    their server as the run's user.  It:
    1. Gets the tool from the registry
    2. Executes the tool with the provided arguments
    3. Returns the result

    Args:
        ctx: The workflow activity context
        input_data: Dictionary containing ExecuteToolInput data

    Returns:
        ExecuteToolOutput as a dictionary

    Raises:
        NonRetryableError: The tool raised :class:`WorkflowSessionError`.
    """
    with workflow_session(ctx):
        return _execute_tool_call(ctx, input_data)


def _listed_for_run(ctx: WorkflowActivityContext, name: str) -> bool:
    """Whether this run's own listing shows the tool *name*."""
    if any(d.name == name for d in _run_tool_definitions(ctx)):
        return True
    # Another replica, or a later turn, may have listed it after this one.
    return any(d.name == name for d in _run_tool_definitions(ctx, refresh=True))


def _execute_tool_call(
    ctx: WorkflowActivityContext, input_data: dict[str, Any]
) -> dict[str, Any]:
    tool_input = ExecuteToolInput.from_dict(input_data)
    tool_call = tool_input.tool_call

    # Get the tool from registry
    tool = get_registered_tool(tool_call.name)
    if _tool_sources and (tool is None or tool_call.name in _session_tool_names):
        # An MCP tool: allowed only when this run's own listing shows it, not
        # because another run's listing registered the name on this replica.
        listed = _listed_for_run(ctx, tool_call.name)
        tool = get_registered_tool(tool_call.name) if listed else None
    tool_def = get_tool_definition(tool_call.name)

    if tool is None:
        return ExecuteToolOutput(
            tool_result=ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                result=None,
                error=f"Tool '{tool_call.name}' not found in registry",
            )
        ).to_dict()

    from diagrid.agent.core.telemetry import get_tracer

    _tracer = get_tracer("crewai.agent")
    _span = _tracer.start_span("Tool.execute") if _tracer else None
    if _span:
        _span.set_attribute("tool.name", tool_call.name)
    try:
        # Execute the tool based on its type
        result = _execute_tool(tool, tool_call.args)

        # Serialize result
        if hasattr(result, "model_dump"):
            result = result.model_dump()
        elif hasattr(result, "to_dict"):
            result = result.to_dict()
        elif not isinstance(result, (str, int, float, bool, list, dict, type(None))):
            result = str(result)

        # Check if this tool's result should be the final answer
        result_as_answer = tool_def.result_as_answer if tool_def else False

        return ExecuteToolOutput(
            tool_result=ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                result=result,
            ),
            result_as_answer=result_as_answer,
        ).to_dict()

    except Exception as e:
        logger.error(f"Error executing tool '{tool_call.name}': {e}")
        if _span:
            _span.set_attribute("error", True)
        if isinstance(e, WorkflowSessionError):
            # The run's session is the same on every attempt, so skip retries.
            raise map_session_error(e).activity_failure from None
        return ExecuteToolOutput(
            tool_result=ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                result=None,
                error=str(e),
            ),
        ).to_dict()
    finally:
        if _span:
            _span.end()


def _execute_tool(tool: Any, args: dict[str, Any]) -> Any:
    """Execute a tool and return the result.

    Handles different tool types:
    - CrewAI BaseTool instances (with run() or _run() methods)
    - Callable functions
    - LangChain-style tools
    """
    import asyncio

    # Check if it's a CrewAI BaseTool
    if hasattr(tool, "_run"):
        # CrewAI BaseTool - call _run directly
        result = tool._run(**args)
        if asyncio.iscoroutine(result):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(result)
            finally:
                loop.close()
        return result

    elif hasattr(tool, "run"):
        # Tool with run method
        result = tool.run(**args)
        if asyncio.iscoroutine(result):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(result)
            finally:
                loop.close()
        return result

    elif hasattr(tool, "invoke"):
        # LangChain-style tool
        result = tool.invoke(args)
        if asyncio.iscoroutine(result):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(result)
            finally:
                loop.close()
        return result

    elif callable(tool):
        # Plain callable
        result = tool(**args)
        if asyncio.iscoroutine(result):
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(result)
            finally:
                loop.close()
        return result

    else:
        raise TypeError(
            f"Tool {tool} is not callable and has no run/_run/invoke method"
        )
