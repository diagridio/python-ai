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

"""How each durable operation's parameters cross into a Dapr Workflow activity as JSON."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Generic, Protocol, TypeVar, cast, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    Secret,
    SecretBytes,
    SecretStr,
    TypeAdapter,
    with_config,
)
from pydantic_ai.durable_exec import (
    CapabilityMethodDeclaration,
    CapabilityOperationParams,
    DurabilityEngineSpec,
    DynamicToolsetCallToolParams,
    EventStreamHandlerParams,
    ModelCancelSuspendedResponseParams,
    ModelCompactMessagesParams,
    ModelRequestParams,
    ParameterTransport,
    ParameterTransports,
    ToolsetCallToolParams,
    ToolsetGetToolsParams,
    WorkspaceCall,
    WorkspaceCallParams,
    revalidate_function_call,
)
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestContext, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, FunctionToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolsetTool
from pydantic_ai.workspaces import WorkspaceRef

from ._run_context import ContextSnapshot

logger = logging.getLogger(__name__)

_HISTORY_DOCS_URL = "https://github.com/diagridio/python-ai/blob/main/examples/pydantic_ai/README.md#secrets-and-dependencies"


@runtime_checkable
class _ToolDefinitionResolver(Protocol):
    """The tool-reconstruction hook an MCP toolset publishes with no shared base.

    The capability hands MCP toolsets over as `AbstractToolset`, which does not declare
    `tool_for_tool_def`, so this structural protocol narrows them without importing
    `pydantic_ai.mcp` and the `mcp` SDK.
    """

    def tool_for_tool_def(
        self, tool_def: ToolDefinition, *, ctx: RunContext[Any]
    ) -> ToolsetTool[Any]: ...


class _CompactionModelPlaceholder(Model):
    """Replaced by Pydantic AI's activity-side model scope before compaction."""

    @property
    def model_name(self) -> str:  # pragma: no cover
        return "dapr-workflow-compaction-placeholder"

    @property
    def system(self) -> str:  # pragma: no cover
        return "dapr-workflow"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:  # pragma: no cover
        raise RuntimeError(
            "The compaction model placeholder must be replaced before use."
        )


class _HasContext(Protocol):
    @property
    def context(self) -> ContextSnapshot | None: ...


ParamsT = TypeVar("ParamsT")
WireT = TypeVar("WireT", bound=_HasContext)
RestoreContext = Callable[[ContextSnapshot], RunContext[Any]]


@dataclass
class ActivityInput:
    """An activity's input: its operation's parameters, and the run's dependencies apart."""

    parameters: JsonValue
    deps_input: JsonValue


INPUT = TypeAdapter(ActivityInput)


class JsonTransport(ParameterTransport[ParamsT, JsonValue], ABC):
    """Base for every transport this capability installs, so activities load their input without asserting its wire type."""

    @abstractmethod
    def load(self, payload: object, *, runtime: object) -> ParamsT: ...


class _Transport(JsonTransport[ParamsT], Generic[ParamsT, WireT]):
    def __init__(
        self,
        adapter: TypeAdapter[WireT],
        dump: Callable[[ParamsT], WireT],
        load: Callable[[WireT], ParamsT],
    ) -> None:
        self._adapter = adapter
        self._dump = dump
        self._load = load

    def dump(self, params: ParamsT) -> JsonValue:
        wire = self._dump(params)
        payload = ActivityInput(
            parameters=self._adapter.dump_python(wire, mode="json", round_trip=True),
            deps_input=wire.context.deps_input if wire.context is not None else None,
        )
        return cast(JsonValue, INPUT.dump_python(payload, mode="json"))

    def load(self, payload: object, *, runtime: object) -> ParamsT:
        return self._load(
            self._adapter.validate_python(INPUT.validate_python(payload).parameters)
        )


@dataclass(kw_only=True)
class _Call:
    name: str
    tool_args: dict[str, Any]
    context: ContextSnapshot
    tool_def: ToolDefinition | None
    original_name: str | None = None


_CALL = TypeAdapter(_Call)
# By alias, so nested models and pydantic dataclasses revalidate through the tool's alias-reading schema.
# This adapter sees no field types, so a `TypedDict` or stdlib dataclass outside a model still ships by Python name.
_FUNCTION_TOOL_ARGS = TypeAdapter(dict[str, object])


def function_transport(
    toolset: FunctionToolset[Any], restore: RestoreContext
) -> _Transport[ToolsetCallToolParams, _Call]:
    def dump(params: ToolsetCallToolParams) -> _Call:
        tool = params.tool
        assert tool is not None
        # These transports override `prepare_function_call`, so Pydantic AI's dispatch has already
        # dumped the arguments whose parameter takes a `Json` value or a secret: a `Json` value as
        # its JSON string, a secret as its value rather than its mask.
        #
        # Sending a secret's value is deliberate. The tool runs in an activity, which gets its
        # arguments only from its input, so a mask would reach the tool as the secret. It also
        # means Dapr stores the value in the workflow's history in plaintext, the opposite of
        # what `SecretStr` promises. `DaprWorkflowDurability`'s docstring and "Secrets and
        # Dependencies" in examples/pydantic_ai/README.md warn about that, and
        # `prepare_function_call` logs a warning the first time a tool gets one.
        return _Call(
            name=params.name,
            tool_args=_FUNCTION_TOOL_ARGS.dump_python(
                params.tool_args, mode="json", by_alias=True, round_trip=True
            ),
            context=ContextSnapshot.capture(params.ctx),
            tool_def=tool.tool_def,
            original_name=(
                tool.original_name if isinstance(tool, FunctionToolsetTool) else None
            ),
        )

    def load(wire: _Call) -> ToolsetCallToolParams:
        ctx = restore(wire.context)
        assert wire.tool_def is not None
        try:
            tool = toolset.tool_for_tool_def(
                wire.tool_def, ctx=ctx, original_name=wire.original_name
            )
        except KeyError as exc:
            raise UserError(
                f"Tool {wire.name!r} is no longer available in toolset {toolset.id!r}. "
                "Keep registered tools compatible with running workflows."
            ) from exc
        return ToolsetCallToolParams(
            wire.name, tool_args=wire.tool_args, ctx=ctx, tool=tool
        )

    return _Transport(_CALL, dump, load)


def _holds_secret(value: object) -> bool:
    """Whether a validated tool argument is, or holds, a `SecretStr`, `SecretBytes` or `Secret[T]`."""
    if isinstance(value, (Secret, SecretStr, SecretBytes)):
        return True
    if isinstance(value, BaseModel):
        return _holds_secret(value.__dict__) or _holds_secret(value.model_extra)
    if is_dataclass(value) and not isinstance(value, type):
        return any(
            _holds_secret(getattr(value, field.name, None)) for field in fields(value)
        )
    if isinstance(value, Mapping):
        return any(_holds_secret(item) for item in value.values())
    return isinstance(value, (list, tuple, set, frozenset)) and any(
        _holds_secret(item) for item in value
    )


@dataclass
class _Discovery:
    context: ContextSnapshot


_DISCOVERY = TypeAdapter(_Discovery)


def discovery_transport(
    restore: RestoreContext,
) -> _Transport[ToolsetGetToolsParams, _Discovery]:
    return _Transport(
        _DISCOVERY,
        lambda params: _Discovery(ContextSnapshot.capture(params.ctx)),
        lambda wire: ToolsetGetToolsParams(restore(wire.context)),
    )


def dynamic_transport(
    restore: RestoreContext,
) -> _Transport[DynamicToolsetCallToolParams, _Call]:
    return _Transport(
        _CALL,
        lambda params: _Call(
            name=params.name,
            tool_args=params.tool_args,
            context=ContextSnapshot.capture(params.ctx),
            tool_def=params.tool_def,
        ),
        lambda wire: DynamicToolsetCallToolParams(
            wire.name,
            tool_args=wire.tool_args,
            ctx=restore(wire.context),
            tool_def=wire.tool_def,
        ),
    )


def mcp_transport(
    resolve_tool: Callable[[ToolDefinition, RunContext[Any]], ToolsetTool[Any]],
    restore: RestoreContext,
) -> _Transport[ToolsetCallToolParams, _Call]:
    def dump(params: ToolsetCallToolParams) -> _Call:
        assert params.tool is not None
        return _Call(
            name=params.name,
            tool_args=params.tool_args,
            tool_def=params.tool.tool_def,
            context=ContextSnapshot.capture(params.ctx),
        )

    def load(wire: _Call) -> ToolsetCallToolParams:
        assert wire.tool_def is not None
        ctx = restore(wire.context)
        return ToolsetCallToolParams(
            wire.name,
            tool_args=wire.tool_args,
            ctx=ctx,
            tool=resolve_tool(wire.tool_def, ctx),
        )

    return _Transport(_CALL, dump, load)


@dataclass(kw_only=True)
@with_config(ConfigDict(arbitrary_types_allowed=True))
class _Request:
    model_id: str | None
    messages: list[ModelMessage]
    model_settings: dict[str, Any] | None
    model_request_parameters: ModelRequestParameters
    context: ContextSnapshot
    streaming: bool = False
    instructions: str | None = None
    attempt: int = 1


_REQUEST = TypeAdapter(_Request)


def request_transport(
    restore: RestoreContext,
) -> _Transport[ModelRequestParams, _Request]:
    return _Transport(
        _REQUEST,
        lambda params: _Request(
            model_id=params.model_id,
            messages=params.messages,
            model_settings=(
                dict(params.model_settings)
                if params.model_settings is not None
                else None
            ),
            model_request_parameters=params.model_request_parameters,
            context=ContextSnapshot.capture(params.run_context),
            attempt=params.attempt,
        ),
        lambda wire: ModelRequestParams(
            wire.model_id,
            messages=wire.messages,
            model_settings=cast(ModelSettings | None, wire.model_settings),
            model_request_parameters=wire.model_request_parameters,
            run_context=restore(wire.context),
            attempt=wire.attempt,
        ),
    )


def compact_transport(
    restore: RestoreContext,
) -> _Transport[ModelCompactMessagesParams, _Request]:
    def load(wire: _Request) -> ModelCompactMessagesParams:
        # Pydantic AI's compaction handler installs the resolved model before using this context.
        request = ModelRequestContext(
            model=_CompactionModelPlaceholder(),
            messages=wire.messages,
            model_settings=cast(ModelSettings | None, wire.model_settings),
            model_request_parameters=wire.model_request_parameters,
        )
        request.model_id = wire.model_id
        request.streaming = wire.streaming
        return ModelCompactMessagesParams(
            wire.model_id,
            request_context=request,
            instructions=wire.instructions,
            run_context=restore(wire.context),
        )

    return _Transport(
        _REQUEST,
        lambda params: _Request(
            model_id=params.model_id,
            messages=params.request_context.messages,
            model_settings=(
                dict(params.request_context.model_settings)
                if params.request_context.model_settings is not None
                else None
            ),
            model_request_parameters=params.request_context.model_request_parameters,
            streaming=params.request_context.streaming,
            instructions=params.instructions,
            context=ContextSnapshot.capture(params.run_context),
        ),
        load,
    )


@dataclass(kw_only=True)
class _Cancel:
    model_id: str | None
    response: ModelResponse
    context: ContextSnapshot | None


_CANCEL = TypeAdapter(_Cancel)


def cancel_transport(
    restore: RestoreContext,
) -> _Transport[ModelCancelSuspendedResponseParams, _Cancel]:
    return _Transport(
        _CANCEL,
        lambda params: _Cancel(
            model_id=params.model_id,
            response=params.response,
            context=(
                ContextSnapshot.capture(params.run_context)
                if params.run_context is not None
                else None
            ),
        ),
        lambda wire: ModelCancelSuspendedResponseParams(
            wire.model_id,
            response=wire.response,
            run_context=restore(wire.context) if wire.context is not None else None,
        ),
    )


@dataclass(kw_only=True)
@with_config(ConfigDict(arbitrary_types_allowed=True))
class _Event:
    event: AgentStreamEvent
    context: ContextSnapshot


_EVENT = TypeAdapter(_Event)


def event_transport(
    restore: RestoreContext,
) -> _Transport[EventStreamHandlerParams, _Event]:
    return _Transport(
        _EVENT,
        lambda params: _Event(
            event=params.event, context=ContextSnapshot.capture(params.run_context)
        ),
        lambda wire: EventStreamHandlerParams(
            wire.event, run_context=restore(wire.context)
        ),
    )


@dataclass(kw_only=True)
class _CapabilityCall:
    arguments: dict[str, Any]
    context: ContextSnapshot
    model_id: str | None


_CAPABILITY_CALL = TypeAdapter(_CapabilityCall)


def capability_transport(
    restore: RestoreContext,
) -> _Transport[CapabilityOperationParams, _CapabilityCall]:
    return _Transport(
        _CAPABILITY_CALL,
        lambda params: _CapabilityCall(
            arguments=params.arguments,
            context=ContextSnapshot.capture(params.run_context),
            model_id=params.model_id,
        ),
        lambda wire: CapabilityOperationParams(
            restore(wire.context), arguments=wire.arguments, model_id=wire.model_id
        ),
    )


@dataclass(kw_only=True)
class _WorkspaceCall:
    call: WorkspaceCall
    ref: WorkspaceRef | None
    context: ContextSnapshot


_WORKSPACE_CALL = TypeAdapter(_WorkspaceCall)


def workspace_transport(
    restore: RestoreContext,
) -> _Transport[WorkspaceCallParams, _WorkspaceCall]:
    return _Transport(
        _WORKSPACE_CALL,
        lambda params: _WorkspaceCall(
            call=params.call,
            ref=params.ref,
            context=ContextSnapshot.capture(params.run_context),
        ),
        lambda wire: WorkspaceCallParams(
            run_context=restore(wire.context), ref=wire.ref, call=wire.call
        ),
    )


class DaprWorkflowParameterTransports(ParameterTransports):
    """JSON transports for every durable operation, restoring the run context inside the activity."""

    def __init__(
        self,
        restore: RestoreContext,
        toolsets: ContextVar[AsyncExitStack],
        *,
        engine_spec: DurabilityEngineSpec,
    ) -> None:
        self._restore = restore
        self._toolsets = toolsets
        self._engine_spec = engine_spec
        # The tools already warned about, by toolset ID and name, so each is warned about once.
        # Activities run on the worker's event loop, so one thread reads it and adds to it.
        self._warned_of_secrets: set[tuple[str | None, str]] = set()

    def model_request(
        self, result_type: object
    ) -> ParameterTransport[ModelRequestParams, JsonValue]:
        return request_transport(self._restore)

    def compact_messages(
        self,
    ) -> ParameterTransport[ModelCompactMessagesParams, JsonValue]:
        return compact_transport(self._restore)

    def cancel_suspended_response(
        self,
    ) -> ParameterTransport[ModelCancelSuspendedResponseParams, JsonValue]:
        return cancel_transport(self._restore)

    def event_stream_handler(
        self,
    ) -> ParameterTransport[EventStreamHandlerParams, JsonValue]:
        return event_transport(self._restore)

    def capability_operation(
        self, declaration: CapabilityMethodDeclaration
    ) -> ParameterTransport[CapabilityOperationParams, JsonValue]:
        return capability_transport(self._restore)

    def workspace_call(self) -> ParameterTransport[WorkspaceCallParams, JsonValue]:
        return workspace_transport(self._restore)

    def function_call(
        self, toolset: FunctionToolset[Any]
    ) -> ParameterTransport[ToolsetCallToolParams, JsonValue]:
        return function_transport(toolset, self._restore)

    async def prepare_function_call(
        self, toolset: FunctionToolset[Any], params: ToolsetCallToolParams
    ) -> ToolsetCallToolParams:
        await self._toolsets.get().enter_async_context(toolset)
        params = await revalidate_function_call(
            toolset, params, engine_spec=self._engine_spec
        )
        self._warn_of_secret_arguments(toolset, params)
        return params

    def _warn_of_secret_arguments(
        self, toolset: FunctionToolset[Any], params: ToolsetCallToolParams
    ) -> None:
        # Revalidation has just turned the values that crossed in plaintext back into secrets, so
        # this is where a tool that takes one can be told apart. See `function_transport`.
        tool = (toolset.id, params.name)
        if tool in self._warned_of_secrets:
            return
        # The arguments' names, never their values. CodeQL takes whatever is assigned to a name
        # that says "secret" for sensitive data, and reports logging it, so neither this list nor
        # the URL logged with it has such a name.
        names = [
            name for name, value in params.tool_args.items() if _holds_secret(value)
        ]
        if not names:
            return
        self._warned_of_secrets.add(tool)
        logger.warning(
            "Tool %r got a secret in its arguments (%s). A tool call's arguments are its "
            "activity's input, which Dapr stores in the workflow's history in plaintext, so the "
            "secret's value is stored there too. Give the tool its credentials from the worker's "
            "environment or a Dapr secret store instead. See %s",
            params.name,
            ", ".join(names),
            _HISTORY_DOCS_URL,
        )

    def mcp_call(
        self, toolset: AbstractToolset[Any]
    ) -> ParameterTransport[ToolsetCallToolParams, JsonValue]:
        assert isinstance(toolset, _ToolDefinitionResolver)
        return mcp_transport(
            lambda definition, ctx: toolset.tool_for_tool_def(definition, ctx=ctx),
            self._restore,
        )

    def get_tools(
        self, toolset: AbstractToolset[Any]
    ) -> ParameterTransport[ToolsetGetToolsParams, JsonValue]:
        return discovery_transport(self._restore)

    def get_instructions(
        self, toolset: AbstractToolset[Any]
    ) -> ParameterTransport[ToolsetGetToolsParams, JsonValue]:
        return discovery_transport(self._restore)

    def dynamic_get_tools(
        self, toolset: DynamicToolset[Any]
    ) -> ParameterTransport[ToolsetGetToolsParams, JsonValue]:
        return discovery_transport(self._restore)

    def dynamic_call(
        self, toolset: DynamicToolset[Any]
    ) -> ParameterTransport[DynamicToolsetCallToolParams, JsonValue]:
        return dynamic_transport(self._restore)
