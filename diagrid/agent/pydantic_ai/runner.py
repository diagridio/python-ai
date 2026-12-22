# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Run a durable Pydantic AI agent on Diagrid Catalyst."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Generator, Mapping
from typing import Any, Optional

from dapr.ext.workflow import DaprWorkflowContext
from pydantic_core import to_jsonable_python
from pydantic_ai.agent.abstract import AbstractAgent
from pydantic_ai.exceptions import UserError

from ._bridge import run_durable
from ._capability import DaprWorkflowDurability

try:
    from diagrid.agent.core.types.type import SupportedFrameworks
    from diagrid.agent.core.workflow import BaseWorkflowRunner
except ImportError as exc:  # pragma: no cover - depends on the installed extras
    raise ImportError(
        "`DaprWorkflowAgentRunner` needs the `agent-core` extra: install "
        "`diagrid[pydantic_ai,agent-core]`. `DaprWorkflowDurability` and `run_durable` work "
        "without it."
    ) from exc

logger = logging.getLogger(__name__)

__all__ = ("DaprWorkflowAgentRunner",)


class DaprWorkflowAgentRunner(BaseWorkflowRunner):
    """Run a durable Pydantic AI agent as a Dapr workflow, with Diagrid Catalyst's platform features.

    The agent gets its durability from its `DaprWorkflowDurability` capability. The runner registers
    the agent's activities and a workflow that runs the agent on a task, under the workflow name
    Catalyst expects, `dapr.pydanticai.<Name>.workflow`. On top, it adds what every Diagrid runner
    has: the agent's metadata in the Catalyst agent registry, the agent memory state store,
    `run_async`, `run_sync`, `serve` with telemetry, and serving on Amazon Bedrock AgentCore.

    ```python
    from pydantic_ai import Agent
    from diagrid.agent.pydantic_ai import DaprWorkflowAgentRunner, DaprWorkflowDurability

    agent = Agent(
        "openai:gpt-6.1-sol",
        name="weather",
        instructions="Answer questions about the weather.",
        capabilities=[DaprWorkflowDurability()],
    )

    runner = DaprWorkflowAgentRunner(agent)
    runner.serve(port=8001)
    ```

    To call the agent from a workflow of your own instead, use `run_durable`.
    """

    def __init__(
        self,
        agent: AbstractAgent[Any, Any],
        *,
        name: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[str] = None,
        registry_config: Optional[Any] = None,
        state_store: Optional[Any] = None,
    ) -> None:
        """Build the runner.

        Args:
            agent: The agent to run. It must have a `DaprWorkflowDurability` capability.
            name: The name the workflow is registered under. Defaults to the capability's name,
                which defaults to the agent's name.
            host: Dapr sidecar host. Defaults to the Dapr SDK's.
            port: Dapr sidecar gRPC port. Defaults to the Dapr SDK's.
            registry_config: Registry configuration for the agent's Catalyst metadata.
            state_store: `DaprStateStore` for agent memory. Defaults to the `agent-memory` state
                store when the sidecar has one.
        """
        durability = DaprWorkflowDurability.from_agent(agent)
        if durability is None:
            raise UserError(
                "`DaprWorkflowAgentRunner` needs an agent with a `DaprWorkflowDurability` capability: "
                "add `capabilities=[DaprWorkflowDurability()]` to the `Agent`."
            )
        self._agent = agent
        self._durability = durability

        super().__init__(
            name or durability.name,
            framework=SupportedFrameworks.PYDANTIC_AI,
            host=host,
            port=port,
            state_store=state_store,
        )

        self._register_agent_metadata(
            agent=agent,
            framework=SupportedFrameworks.PYDANTIC_AI,
            registry=registry_config,
            state_store_name=(
                self._state_store.store_name if self._state_store else None
            ),
            name=self._name,
        )
        self._register_workflow_components()

    def _register_workflow_components(self) -> None:
        agent = self._agent

        def agent_workflow(
            ctx: DaprWorkflowContext, input_data: Any
        ) -> Generator[Any, Any, dict[str, Any]]:
            task = _task(input_data)
            result = yield from run_durable(ctx, lambda: agent.run(task))
            return _workflow_output(result.output)

        self._workflow_runtime.register_workflow(
            agent_workflow, name=self.workflow_name
        )
        self._durability.register(self._workflow_runtime)

    # ------------------------------------------------------------------
    # Run methods
    # ------------------------------------------------------------------

    async def run_async(
        self,
        user_message: str,
        session_id: str,
        *,
        workflow_id: Optional[str] = None,
        poll_interval: float = 0.5,
    ) -> AsyncIterator[dict[str, Any]]:
        """Start a workflow that runs the agent on `user_message`, and yield its progress.

        Args:
            user_message: The task for the agent.
            session_id: Session identifier, recorded in the workflow input and the events.
            workflow_id: Workflow instance ID. Generated when not given.
            poll_interval: Seconds between workflow status polls.

        Yields:
            Event dictionaries: `workflow_started`, `workflow_status_changed`, and finally one of
            `workflow_completed` (with `final_response`), `workflow_failed` or `workflow_terminated`.
        """
        if not self._started:
            raise RuntimeError("Runner not started. Call start() first.")
        assert self._workflow_client is not None

        if workflow_id is None:
            workflow_id = f"pydantic-ai-{session_id}-{uuid.uuid4().hex[:8]}"

        logger.info("Starting workflow: %s", workflow_id)
        # Off the loop: this is a blocking gRPC call (see _poll_workflow).
        await asyncio.to_thread(
            self._workflow_client.schedule_new_workflow,
            workflow=self.workflow_name,
            input={
                "messages": [{"role": "user", "content": user_message}],
                "session_id": session_id,
            },
            instance_id=workflow_id,
        )
        yield {
            "type": "workflow_started",
            "workflow_id": workflow_id,
            "session_id": session_id,
        }

        def _parse_output(wf_id: str, output: dict[str, Any]) -> dict[str, Any]:
            return {
                "type": "workflow_completed",
                "workflow_id": wf_id,
                "final_response": output.get("final_response"),
                "status": output.get("status", "completed"),
            }

        async for event in self._poll_workflow(
            workflow_id,
            session_id,
            poll_interval=poll_interval,
            parse_output=_parse_output,
        ):
            yield event

    def run_sync(
        self,
        user_message: str,
        session_id: str,
        *,
        workflow_id: Optional[str] = None,
        timeout: float = 300.0,
    ) -> Any:
        """Run the agent on `user_message` in a workflow and return its output as JSON."""

        async def _run() -> Any:
            async for event in self.run_async(
                user_message=user_message,
                session_id=session_id,
                workflow_id=workflow_id,
            ):
                if event["type"] == "workflow_completed":
                    return event.get("final_response")
                if event["type"] == "workflow_failed":
                    error = event.get("error") or {}
                    raise RuntimeError(
                        f"Workflow failed: {error.get('message', 'Unknown error')}"
                    )
                if event["type"] in ("workflow_error", "workflow_terminated"):
                    raise RuntimeError(
                        f"Workflow did not complete: {event.get('error', event['type'])}"
                    )
            return None

        return self._run_sync(_run(), timeout=timeout)

    # ------------------------------------------------------------------
    # Serve overrides
    # ------------------------------------------------------------------

    def _setup_telemetry(self) -> None:
        from diagrid.agent.core.telemetry import instrument_grpc, setup_telemetry

        setup_telemetry(self.__class__.__name__)
        instrument_grpc()

    def _setup_serve_defaults(self) -> None:
        # The workflow reads the task from its input itself, so it needs no input factory. See `_task`.
        pass

    async def _serve_run(
        self,
        request: dict[str, Any],
        session_id: str,
    ) -> AsyncIterator[dict[str, Any]]:
        async for event in self.run_async(
            user_message=request.get("task", ""), session_id=session_id
        ):
            yield event

    @property
    def agent(self) -> AbstractAgent[Any, Any]:
        """The Pydantic AI agent being run."""
        return self._agent


def _task(input_data: Any) -> str:
    """The task in the workflow's input.

    `run_async` starts the workflow with `{"messages": [...]}`, whose latest user message is the
    task, and an orchestrator starts it with `{"task": ...}`. Anything can start a workflow by its
    name, though, so a plain string is taken as the task too, and no input, like a mapping with
    neither key, as an empty one.

    Raises:
        ValueError: If the input is none of those, so that the workflow fails with the reason.
    """
    if isinstance(input_data, str):
        return input_data
    if input_data is None:
        return ""
    if not isinstance(input_data, Mapping):
        raise ValueError(
            "The workflow of `DaprWorkflowAgentRunner` takes its task as a string, as "
            '`{"task": ...}` or as the latest user message of `{"messages": [...]}`, '
            f"not a {type(input_data).__name__}."
        )
    messages = input_data.get("messages")
    for message in reversed(messages if isinstance(messages, list) else []):
        if isinstance(message, Mapping) and message.get("role") == "user":
            return str(message.get("content") or "")
    return str(input_data.get("task") or "")


def _workflow_output(output: Any) -> dict[str, Any]:
    """The workflow's result for the agent's output, as JSON.

    A run that fails fails the workflow, so a completed workflow always carries an answer.
    """
    return {"final_response": to_jsonable_python(output), "status": "completed"}
