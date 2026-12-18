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

"""Run Pydantic AI's durable operations as Dapr Workflow activities."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

from dapr.ext.workflow import RetryPolicy, WorkflowActivityContext, WorkflowRuntime
from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError
from pydantic_ai.durable_exec import (
    BoundDurableOperation,
    DurableOperation,
    DurableOperationConfig,
    JournalOperationNamer,
    ParameterTransports,
    RegisteredOperationBackend,
    ToolsetGetInstructionsId,
    ToolsetGetToolsId,
    durable_unit_scope,
)
from pydantic_ai.exceptions import UserError

from ._bridge import current_loop
from ._transports import INPUT, JsonTransport

if TYPE_CHECKING:
    # The SDK's public methods return this type; it has no public import path.
    from dapr.ext.workflow._durabletask.task import Task as DurableTask

ParamsT = TypeVar("ParamsT")
WireT = TypeVar("WireT")
ResultT = TypeVar("ResultT")

__all__ = ("DaprWorkflowOperationBackend", "SerializationFailure")

_JSON = TypeAdapter[JsonValue](JsonValue)
_RESULT_FORMAT: Literal["pydantic-ai-dapr-workflow-result-v1"] = (
    "pydantic-ai-dapr-workflow-result-v1"
)
_DEFAULT_CONFIG = object()

ActivityBody = Callable[[object], Awaitable[object]]


class SerializationFailure(UserError):
    """A value that can't cross the activity boundary as JSON, which no retry can fix."""

    def __init__(self, error: Exception) -> None:
        super().__init__(f"Dapr Workflow serialization failed: {error}")


@dataclass(kw_only=True)
class _ActivityResult:
    format: Literal["pydantic-ai-dapr-workflow-result-v1"]
    value: JsonValue = None
    error: str | None = None
    """An error a retry can't fix, which the workflow raises as a `UserError`.

    A retry policy retries every activity failure, so the activity completes with the error instead.
    """


_RESULT = TypeAdapter(_ActivityResult)


def _failure(error: UserError) -> object:
    return _RESULT.dump_python(
        _ActivityResult(format=_RESULT_FORMAT, error=str(error)), mode="json"
    )


class _BoundOperation(
    BoundDurableOperation[ParamsT, WireT, ResultT], Generic[ParamsT, WireT, ResultT]
):
    def __init__(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        name: str,
        retry_policy: RetryPolicy | None,
    ) -> None:
        self._operation = operation
        self._name = name
        self._retry_policy = retry_policy

    @property
    def operation(self) -> DurableOperation[ParamsT, WireT, ResultT]:
        return self._operation

    async def __call__(
        self, params: ParamsT, *, config: object | None = _DEFAULT_CONFIG
    ) -> ResultT:
        loop = current_loop()
        if loop is None:  # pragma: no cover - only called inside a durable context
            return await self.operation.handler(params)
        if loop.abandoned:
            # Fail fast, so best-effort cleanup like withdrawing a pending model response gives up instead of waiting.
            raise UserError(
                "Agent cleanup started durable work after its workflow was abandoned."
            )
        # Discovery passes `None` for inherited configuration, not for a per-tool override.
        if config is _DEFAULT_CONFIG or (
            config is None
            and isinstance(
                self.operation.operation_id,
                (ToolsetGetToolsId, ToolsetGetInstructionsId),
            )
        ):
            config = self._retry_policy
        if config is not None and not isinstance(config, RetryPolicy):
            raise UserError(
                "Dapr Workflow activity configuration must be a `dapr.ext.workflow.RetryPolicy`."
            )
        payload = _JSON.validate_python(self.operation.parameter_transport.dump(params))
        pending: DurableTask[object] = loop.context.call_activity(
            self._name, input=payload, retry_policy=config
        )
        recorded = _RESULT.validate_python(await loop.wait(pending))
        if recorded.error is not None:
            raise UserError(recorded.error)
        return self.operation.result_codec.load(recorded.value)


async def _run_operation(
    operation: DurableOperation[ParamsT, WireT, ResultT], params: ParamsT
) -> object:
    """Run the operation in its activity and record its result as JSON."""
    result = await operation.handler(params)
    try:
        value = _JSON.validate_python(operation.result_codec.dump(result))
    except (ValidationError, PydanticSerializationError, UnicodeDecodeError) as exc:
        return _failure(SerializationFailure(exc))
    return _RESULT.dump_python(
        _ActivityResult(format=_RESULT_FORMAT, value=value), mode="json"
    )


def _activity(
    name: str, body: ActivityBody
) -> Callable[[WorkflowActivityContext, object], Awaitable[object]]:
    # A new function each time: the runtime marks a function it registers, and refuses it after.
    async def activity(ctx: WorkflowActivityContext, payload: object) -> object:
        return await body(payload)

    activity.__name__ = activity.__qualname__ = name
    return activity


class DaprWorkflowOperationBackend(RegisteredOperationBackend[RetryPolicy | None]):
    """Register named Dapr Workflow activities for Pydantic AI's durable operations.

    Normally constructed by `DaprWorkflowDurability`. Retry policies apply to activities,
    not to the agent's own `ModelRetry` control flow.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        default_model_id: str | None = None,
        config: DurableOperationConfig[RetryPolicy | None],
        activity_scope: Callable[[JsonValue], AbstractAsyncContextManager[None]],
        parameter_transports: ParameterTransports | None = None,
    ) -> None:
        self._activity_scope = activity_scope
        self._activities: dict[str, ActivityBody] = {}
        super().__init__(
            namer=JournalOperationNamer(
                agent_name, default_model_id=default_model_id or "default"
            ),
            config=config,
            parameter_transports=parameter_transports,
        )

    def register(
        self,
        operation: DurableOperation[ParamsT, WireT, ResultT],
        *,
        name: str,
        config: RetryPolicy | None,
    ) -> tuple[
        BoundDurableOperation[ParamsT, WireT, ResultT],
        Sequence[Callable[..., object]],
    ]:
        if name in self._activities:  # pragma: no cover - the namer makes names unique
            raise UserError(
                f"Dapr Workflow activity name {name!r} is not unique. "
                "Choose distinct agent, model and toolset identities."
            )
        transport = operation.parameter_transport
        if not isinstance(
            transport, JsonTransport
        ):  # pragma: no cover - the capability installs every transport
            raise TypeError(
                f"{type(transport).__name__} does not accept the Dapr Workflow JSON wire."
            )
        json_transport: JsonTransport[ParamsT] = transport

        async def body(payload: object) -> object:
            try:
                wire = INPUT.validate_python(payload)
            except ValidationError as exc:
                return _failure(SerializationFailure(exc))
            try:
                async with self._activity_scope(wire.deps_input):
                    with durable_unit_scope():
                        try:
                            params = json_transport.load(payload, runtime=self)
                        except ValidationError as exc:
                            return _failure(SerializationFailure(exc))
                        return await _run_operation(operation, params)
            except UserError as exc:
                # A retry policy retries every activity failure. Record codec and configuration
                # errors instead, which no retry can fix, and raise them in the workflow.
                return _failure(exc)

        self._activities[name] = body
        return _BoundOperation(operation, name=name, retry_policy=config), [body]

    def register_activities(self, runtime: WorkflowRuntime) -> None:
        """Register an activity for each durable operation on a workflow runtime."""
        for name, body in self._activities.items():
            runtime.register_activity(_activity(name, body), name=name)
