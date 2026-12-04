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

"""The run context that crosses into a Dapr Workflow activity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import Field, JsonValue
from pydantic_core import to_jsonable_python
from pydantic_ai.durable_exec import DurableRunContext
from pydantic_ai.tools import RunContext

DepsT = TypeVar("DepsT")


class ActivityRunContext(DurableRunContext[DepsT]):
    """The run context a tool or model request sees inside a Dapr Workflow activity."""

    def unavailable_field_message(self, name: str) -> str:
        return f"{name!r} is not available inside a Dapr Workflow activity."


@dataclass(kw_only=True)
class ContextSnapshot:
    """The run context's serializable fields and its dependencies, as JSON."""

    context: dict[str, Any]
    deps_input: JsonValue = Field(default=None, exclude=True)

    @classmethod
    def capture(cls, ctx: RunContext[Any]) -> ContextSnapshot:
        return cls(
            context=ActivityRunContext.serialize_run_context(ctx),
            deps_input=to_jsonable_python(ctx.deps, round_trip=True),
        )
