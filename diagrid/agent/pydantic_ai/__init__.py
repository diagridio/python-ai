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
DaprWorkflowDurability.from_agent(agent).register(runtime)
runtime.start()
```
"""

from ._bridge import run_durable
from ._capability import DaprWorkflowDurability, ToolRetryPolicyResolver
from .version import __version__

__all__ = [
    "DaprWorkflowDurability",
    "ToolRetryPolicyResolver",
    "run_durable",
    "__version__",
]
