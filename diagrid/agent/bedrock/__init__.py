# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Diagrid Agent Bedrock - Serve a durable agent on Amazon Bedrock AgentCore Runtime.

This extension serves a diagrid workflow agent runner on the AgentCore Runtime
HTTP contract: ``POST /invocations`` and ``GET /ping`` on port 8080. Each
AgentCore session runs its tasks as the Dapr Workflow instance named after the
session ID, so a run's progress and result outlive the AgentCore session.

Import this package before anything that imports the Dapr SDK: importing it
loads the keys of the AWS Secrets Manager secret named by ``AGENT_SECRET_ARN``
into the environment, and the SDK reads its variables when it is first imported.

Example:
    ```python
    from diagrid.agent.bedrock import BedrockRunner

    from strands import Agent
    from diagrid.agent.strands import DaprWorkflowAgentRunner

    agent = Agent(model=my_model, tools=[my_tool])
    runner = DaprWorkflowAgentRunner(agent=agent, name="my-agent")
    BedrockRunner(runner).serve()
    ```

Install:
    pip install diagrid[bedrock,strands]
"""

from diagrid.agent.bedrock.runner import (
    TRANSCRIPT_INSTRUCTION,
    BedrockRunner,
    load_secrets,
)
from diagrid.agent.bedrock.version import __version__

__all__ = [
    # Main runner class
    "BedrockRunner",
    # The system prompt line for runners whose task carries the conversation
    "TRANSCRIPT_INSTRUCTION",
    # Secrets
    "load_secrets",
    # Version
    "__version__",
]
