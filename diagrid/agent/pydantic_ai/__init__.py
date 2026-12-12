# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Durable execution for Pydantic AI agents on Dapr Workflows.

Give the agent a `DaprWorkflowDurability` capability and call it from a Dapr workflow with
`run_durable`. Its model requests and tool calls then run as workflow activities, so a run that
crashes resumes from its last completed activity.

```python
from dapr.ext.workflow import DaprWorkflowContext, WorkflowRuntime
from pydantic_ai import Agent
from diagrid.agent.pydantic_ai import DaprWorkflowDurability, run_durable

agent = Agent(
    "openai:gpt-6.1-sol",
    name="weather",
    instructions="Answer questions about the weather.",
    capabilities=[DaprWorkflowDurability()],
)


def weather_workflow(ctx: DaprWorkflowContext, prompt: str):
    result = yield from run_durable(ctx, lambda: agent.run(prompt))
    return result.output


runtime = WorkflowRuntime()
runtime.register_workflow(weather_workflow)
DaprWorkflowDurability.register_agent(agent, runtime)
runtime.start()
```

To run the agent on Diagrid Catalyst, with its agent registry, telemetry and HTTP serving,
`DaprWorkflowAgentRunner` wraps the same capability. It needs the `agent-core` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._bridge import run_durable
from ._capability import DaprWorkflowDurability, ToolRetryPolicyResolver
from .version import __version__

if TYPE_CHECKING:
    from .runner import DaprWorkflowAgentRunner

__all__ = [
    "DaprWorkflowDurability",
    "DaprWorkflowAgentRunner",
    "ToolRetryPolicyResolver",
    "run_durable",
    "__version__",
]


def __getattr__(name: str) -> Any:
    # The runner needs the `agent-core` extra; the capability and `run_durable` don't.
    if name == "DaprWorkflowAgentRunner":
        from .runner import DaprWorkflowAgentRunner

        return DaprWorkflowAgentRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
