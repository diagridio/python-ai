# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1
#
# Adapted from the Azure Durable Task integration in pydantic-ai-harness
# (https://github.com/pydantic/pydantic-ai/tree/v2.78.0/src/pydantic_ai_harness/pydantic_ai_harness/azure_durable_task),
# Copyright (c) 2026 Pydantic Services Inc., used under the MIT License:
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

"""The Pydantic AI capability that runs an agent's model requests and tool calls as Dapr Workflow activities."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import Any, ClassVar, Literal

from dapr.ext.workflow import RetryPolicy, WorkflowRuntime
from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_json
from pydantic_ai.agent import EventStreamHandler
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    DurabilityEngineSpec,
    DurableOperationId,
    RoleBasedOperationConfig,
    ToolsetCallToolId,
    ToolsetValidateToolArgumentsId,
    conversation_id_from_run_id,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolsetTool

from ._backend import DaprWorkflowOperationBackend, SerializationFailure
from ._bridge import current_loop, next_run_key
from ._run_context import ActivityRunContext, ContextSnapshot
from ._transports import DaprWorkflowParameterTransports

__all__ = ("DaprWorkflowDurability", "ToolRetryPolicyResolver")

ToolRetryPolicyResolver = Callable[
    [DurableOperationId, object | None, str],
    RetryPolicy | Literal[False] | None,
]
"""Resolves a tool's retry policy from its operation ID, the tool (`None` for a toolset's default) and its name."""


@dataclass(init=False)
class DaprWorkflowDurability(BaseDurabilityCapability[AgentDepsT]):
    """Run an agent's model requests and tool calls as activities of a Dapr workflow.

    Write the workflow yourself and call the agent from it with `run_durable`. Before starting
    the workflow runtime, register the agent's activities on it with
    `DaprWorkflowDurability.register_agent(agent, runtime)`. Outside a workflow, the agent runs as
    it would without this capability.

    Activities can run more than once, so keep their side effects idempotent, using
    `RunContext.run_id` and `RunContext.tool_call_id` as keys. Dependencies must be JSON
    serializable: activities rebuild them from the agent's `deps_type`.

    Each activity's input, which holds the run's dependencies and its tool calls' arguments,
    secrets included, is stored in the workflow's history in the Dapr state store, in plaintext.
    Give tools credentials from the worker's environment or a Dapr secret store instead. An
    argument typed as a Pydantic secret, such as `SecretStr`, is no exception: the tool's activity
    needs its value, so that's what is stored, and the worker logs a warning the first time a tool
    gets one.
    """

    engine_spec: ClassVar[DurabilityEngineSpec] = DurabilityEngineSpec(
        engine_name="Dapr Workflow",
        durable_unit_noun="activity",
        durable_unit_plural="activities",
        durable_container_noun="workflow",
        codec=JSON_CODEC,
        serialization_failure=SerializationFailure,
        toolset_lifecycles={
            "function": "enter-outside-durable",
            "mcp": "enter-outside-durable",
            "dynamic": "enter-never",
        },
        unsupported_runtime_toolset_kinds=frozenset({"function", "mcp", "dynamic"}),
        tool_config_key="dapr_workflow",
    )

    def __init__(
        self,
        *,
        models: Mapping[str, Model] | None = None,
        event_stream_handler: EventStreamHandler[AgentDepsT] | None = None,
        name: str | None = None,
        model_retry_policy: RetryPolicy | None = None,
        tool_retry_policy: RetryPolicy | None = None,
        event_retry_policy: RetryPolicy | None = None,
        capability_retry_policy: RetryPolicy | None = None,
        resolve_tool_retry_policy: ToolRetryPolicyResolver | None = None,
    ) -> None:
        """Configure the models activities may use, event handling, and activity retry policies.

        Args:
            models: Additional models activities can use, keyed by the model ID a run selects them by.
            event_stream_handler: Handler for the agent's stream events, called in an activity per event.
            name: Stable prefix for the activity names. Defaults to the agent's name.
            model_retry_policy: Retry policy for model request activities.
            tool_retry_policy: Retry policy for tool activities, including tool discovery.
            event_retry_policy: Retry policy for event handler activities.
            capability_retry_policy: Retry policy for other capabilities' `@durable_operation` methods.
            resolve_tool_retry_policy: Resolves a retry policy per tool. It's asked for a toolset's
                default with `tool=None`, then for each function tool with the tool and its name.
                Return `None` to keep `tool_retry_policy`, or `False` to run a function tool in the
                workflow itself, which then has to be deterministic and do no I/O. A function tool
                can also opt out with `metadata={'dapr_workflow': False}`.
        """
        super().__init__(
            models=models, event_stream_handler=event_stream_handler, name=name
        )
        self._operation_config = RoleBasedOperationConfig[RetryPolicy | None](
            model=model_retry_policy,
            tool=tool_retry_policy,
            event=event_retry_policy,
            capability=capability_retry_policy,
            resolve_tool=partial(
                _resolve_retry_policy, tool_retry_policy, resolve_tool_retry_policy
            ),
        )
        self._backend: DaprWorkflowOperationBackend | None = None
        # `AbstractAgent.deps_type` erases its type parameter; activities validate against it at runtime.
        self._deps_adapter: TypeAdapter[Any] | None = None
        self._activity_deps: ContextVar[AgentDepsT] = ContextVar(
            "dapr_workflow_activity_deps"
        )
        self._activity_toolsets: ContextVar[AsyncExitStack] = ContextVar(
            "dapr_workflow_activity_toolsets"
        )

    @property
    def in_durable_context(self) -> bool:
        return current_loop() is not None

    def _bind_to_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> None:
        self._deps_adapter = TypeAdapter(agent.deps_type)
        self._backend = DaprWorkflowOperationBackend(
            agent_name=self.name,
            default_model_id=self.default_model_id,
            config=self._operation_config,
            activity_scope=self._activity_scope,
            parameter_transports=DaprWorkflowParameterTransports(
                self._restore_context,
                self._activity_toolsets,
                engine_spec=self.engine_spec,
            ),
        )
        if self._event_stream_handler is not None:
            # Bind it now, so its activity is registered before the runtime starts.
            self._bound_event_operation = self._bind_event_operation(self._backend)
        super()._bind_to_agent(agent)

    def get_durable_operation_backend(self) -> DaprWorkflowOperationBackend:
        if self._backend is None:
            raise UserError(
                "Bind `DaprWorkflowDurability` to an agent before registering its activities."
            )
        return self._backend

    @classmethod
    def register_agent(
        cls, agent: AbstractAgent[Any, Any], runtime: WorkflowRuntime
    ) -> None:
        """Register an agent's activities on a workflow runtime, before starting it.

        Register your workflows on the runtime yourself.

        Raises:
            UserError: If the agent doesn't have a `DaprWorkflowDurability` capability.
        """
        capability = cls.from_agent(agent)
        if capability is None:
            raise UserError(
                f"Agent {agent.name!r} has no `DaprWorkflowDurability` capability: "
                "add `capabilities=[DaprWorkflowDurability()]` to the `Agent`."
            )
        capability.register(runtime)

    def register(self, runtime: WorkflowRuntime) -> None:
        """Register the agent's activities on a workflow runtime, before starting it.

        Call it on the bound capability `DaprWorkflowDurability.from_agent(agent)` returns, or use
        `DaprWorkflowDurability.register_agent(agent, runtime)`. Register your workflows on the
        runtime yourself.
        """
        self.get_durable_operation_backend().register_activities(runtime)

    @asynccontextmanager
    async def _activity_scope(self, deps_input: JsonValue) -> AsyncIterator[None]:
        assert self._deps_adapter is not None
        try:
            deps = self._deps_adapter.validate_json(to_json(deps_input))
        except ValidationError as exc:
            raise SerializationFailure(exc) from exc
        async with AsyncExitStack() as stack:
            deps_token = self._activity_deps.set(deps)
            toolsets_token = self._activity_toolsets.set(stack)
            try:
                yield
            finally:
                self._activity_toolsets.reset(toolsets_token)
                self._activity_deps.reset(deps_token)

    def _restore_context(self, snapshot: ContextSnapshot) -> RunContext[AgentDepsT]:
        return ActivityRunContext.restore(
            snapshot.context,
            deps=self._activity_deps.get(),
            agent=self.agent,
            engine_spec=self.engine_spec,
        )

    def get_default_run_id(self) -> str | None:
        loop = current_loop()
        if loop is None:
            return None
        return f"{loop.context.instance_id}:{self.name}:{next_run_key(loop.context)}"

    def get_default_conversation_id(self, run_id: str) -> str | None:
        return conversation_id_from_run_id(run_id) if self.in_durable_context else None

    async def get_run_start_time(self, run_id: str) -> datetime | None:
        loop = current_loop()
        return (
            loop.context.current_utc_datetime.replace(tzinfo=UTC)
            if loop is not None
            else None
        )

    def get_run_clock(self) -> Callable[[], datetime] | None:
        loop = current_loop()
        if loop is None:
            return None
        context = loop.context
        return lambda: context.current_utc_datetime.replace(tzinfo=UTC)


def _resolve_retry_policy(
    tool_retry_policy: RetryPolicy | None,
    resolve_tool_retry_policy: ToolRetryPolicyResolver | None,
    operation_id: DurableOperationId,
    tool: object | None,
    tool_name: str,
) -> RetryPolicy | Literal[False] | None:
    from_metadata = _opted_out_by_metadata(tool)
    resolved: RetryPolicy | Literal[False] | None
    if from_metadata:
        resolved = False
    elif resolve_tool_retry_policy is not None:
        static_name = (
            tool.original_name if isinstance(tool, FunctionToolsetTool) else None
        )
        resolved = resolve_tool_retry_policy(
            operation_id, tool, static_name or tool_name
        )
    else:
        resolved = None
    # The shared activity is registered before any concrete tool is known.
    if tool is None and resolved is False:
        return tool_retry_policy
    if resolved is False and not _is_function_tool_operation(operation_id):
        source = (
            "`metadata={'dapr_workflow': False}`"
            if from_metadata
            else "`resolve_tool_retry_policy`"
        )
        raise UserError(
            f"{source} can opt only function tools out of their activity; "
            f"{tool_name!r} is an MCP or dynamic tool, so it must run in a Dapr Workflow activity."
        )
    return tool_retry_policy if resolved is None else resolved


def _opted_out_by_metadata(tool: object | None) -> bool:
    return (
        isinstance(tool, ToolsetTool)
        and tool.tool_def.metadata is not None
        and tool.tool_def.metadata.get("dapr_workflow") is False
    )


def _is_function_tool_operation(operation_id: DurableOperationId) -> bool:
    return (
        isinstance(operation_id, ToolsetCallToolId | ToolsetValidateToolArgumentsId)
        and operation_id.toolset_kind == "function"
    )
