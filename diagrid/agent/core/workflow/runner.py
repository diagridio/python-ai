# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Base workflow runner - shared logic for all framework runners."""

import asyncio
import json
import logging
import os
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import asynccontextmanager, nullcontext
from importlib import metadata
from typing import TYPE_CHECKING, Any, AsyncIterator, ContextManager, Optional

from dapr.ext.workflow import DaprWorkflowClient, WorkflowRuntime, WorkflowStatus
from dapr_agents.utils.signal.mixin import SignalMixin

from diagrid.agent.core.discovery import discover_components
from diagrid.agent.core.metadata.mixins import AgentRegistryMixin
from diagrid.agent.core.observability import resolve_observability_config
from diagrid.agent.core.workflow.naming import build_workflow_name
from diagrid.identity.errors import UserTokenErrorCodes, UserTokenRejectedError
from diagrid.identity.start import workflow_client

# ``diagrid-core`` ships the reporter. This distribution only pins
# ``diagrid-core>=0.1.0`` (through ``diagrid-cli``), so an application holding
# an older ``diagrid-core`` must keep working: fall back to a no-op.
if TYPE_CHECKING:
    from fastapi import FastAPI

    from diagrid.core.analytics import Sink
    from diagrid.identity import OAuthConfig

try:
    from diagrid.core.analytics import report_usage
except ImportError:  # pragma: no cover - older diagrid-core
    # ``sinks`` is accepted and ignored: an older core has no destination list.
    def report_usage(
        package: str, *, sinks: Sequence["Sink"] = (), **dimensions: object
    ) -> None:
        return None


logger = logging.getLogger(__name__)

# The environment variable that sets whether this process executes workflows.
# Its values are documented on ``BaseWorkflowRunner``.
WORKER_ENV = "AGENT_WORKER"


# HTTP status for a start refused for its user token.  A token the caller can
# fix by signing in again is 401; anything else about the token is 403.
_REAUTHENTICATE_CODES = frozenset(
    {
        "UNAUTHENTICATED",
        UserTokenErrorCodes.SIGN_IN_REQUIRED,
        UserTokenErrorCodes.STALE,
        UserTokenErrorCodes.MISSING,
    }
)
_HTTP_UNAUTHORIZED = 401
_HTTP_FORBIDDEN = 403
# The pub/sub response status that tells the sidecar not to redeliver.
_PUBSUB_DROP = "DROP"
_SERVE_DEPENDENCIES_MESSAGE = (
    "fastapi and uvicorn are required for serve(). "
    "Install them with: pip install fastapi uvicorn[standard]"
)


def _is_worker_from_env() -> bool:
    return os.environ.get(WORKER_ENV, "").strip().lower() not in ("false", "0")


# The distribution that carries each framework, keyed by the lower-cased
# framework label. First installed match wins. Used only for the
# ``framework_version`` usage dimension, so a miss costs nothing.
_FRAMEWORK_DISTRIBUTIONS: dict[str, tuple[str, ...]] = {
    "langgraph": ("langgraph",),
    "strands": ("strands-agents",),
    "crewai": ("crewai",),
    "adk": ("google-adk",),
    "openai": ("openai-agents",),
    "pydanticai": ("pydantic-ai-slim", "pydantic-ai"),
    "claudeagents": ("claude-agent-sdk",),
    "deepagents": ("deepagents",),
    "langchain": ("langchain-core", "langchain"),
    "smolagents": ("smolagents",),
    "dapr agents": ("dapr-agents",),
    "holmesgpt": ("holmesgpt",),
}


def _framework_version(framework: str) -> Optional[str]:
    """Return the installed version of the library behind ``framework``, or None."""
    for distribution in _FRAMEWORK_DISTRIBUTIONS.get(
        str(framework).strip().lower(), ()
    ):
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    return None


class BaseWorkflowRunner(SignalMixin, AgentRegistryMixin, ABC):
    """Base class for all framework workflow runners.

    Extracts the shared lifecycle, polling, status management, and serve
    logic that is duplicated across CrewAI, ADK, OpenAI Agents, Strands,
    and LangGraph runners.

    Mixes in ``SignalMixin`` so served processes shut the Dapr workflow
    runtime down gracefully on SIGINT/SIGTERM (e.g. Kubernetes pod
    termination), matching the dapr-agents behavior.

    Environment variables:
        ``AGENT_WORKER``: whether this process executes workflows. Read once,
        when the runner is constructed.

        - Unset, or any value other than ``false`` or ``0``: ``start()``
          starts the workflow runtime, which connects to Dapr and executes
          the runner's workflow and activities, and creates the workflow
          client. This is the default.
        - ``false`` or ``0`` (case-insensitive, surrounding spaces ignored):
          ``start()`` creates only the workflow client. The process starts
          workflows and reads their state, and a worker in another process
          of the same App ID executes them. A workflow started with no
          worker connected waits until one connects.

        Use ``false`` to split one agent into a front end that serves
        requests and separate workers that execute runs. Both must run the
        same agent code, because the front end schedules the workflow by
        the name the runner registers.

    Starting runs as a user:
        Runs started inside :func:`diagrid.identity.acting_as` start as that
        user, and ``serve(oauth=...)`` starts each request's run as its
        verified caller. ``require_user=True`` refuses a start with no user
        instead.

    Subclasses must implement:
        - ``_setup_telemetry(app)`` — framework-specific OTEL setup
        - ``_build_serve_workflow_input(request)`` — map HTTP request to
          workflow input dict
        - ``_register_workflow_components()`` — register workflow and
          activities on ``self._workflow_runtime``
    """

    def __init__(
        self,
        name: str,
        *,
        framework: str,
        host: Optional[str] = None,
        port: Optional[str] = None,
        max_iterations: int = 25,
        state_store: Any = None,
        require_user: bool = False,
    ) -> None:
        # Initialize SignalMixin state (shutdown event, captured loop, etc.)
        # so graceful shutdown on SIGINT/SIGTERM is available.
        super().__init__()
        # One anonymous usage event per process, never blocking. See
        # ``diagrid.core.analytics`` and the README "Usage analytics" section.
        report_usage(
            "diagrid",
            kind="agent",
            framework=framework,
            framework_version=_framework_version(framework),
        )
        self._name = name
        self._framework = framework
        self._host = host
        self._port = port
        self._max_iterations = max_iterations
        self._state_store = state_store
        self._worker = _is_worker_from_env()
        self._require_user = require_user
        # Subclasses register their workflow and activities on the runtime
        # whether or not this process is a worker: registering opens no
        # connection, and it sets the workflow name the client schedules by.
        self._workflow_runtime = WorkflowRuntime(host=host, port=port)
        self._workflow_client: Optional[DaprWorkflowClient] = None
        self._started = False

        # Run unified discovery and resolve observability config
        discovered = discover_components()
        self._observability_config = resolve_observability_config(
            runtime_conf=discovered.runtime_conf or None,
        )

        # Auto-configure state store from discovery if not explicitly provided
        if self._state_store is None and discovered.memory_store_name:
            from diagrid.agent.core.state import DaprStateStore

            self._state_store = DaprStateStore(store_name=discovered.memory_store_name)

    @property
    def workflow_name(self) -> str:
        """Return the canonical workflow name: ``dapr.<framework>.<name>.workflow``.

        The agent name is sanitized to TitleCase to match the convention
        used by dapr-agents (e.g. ``dapr.openai.CateringCoordinator.workflow``).
        """
        return build_workflow_name(self._framework, self._name)

    # ------------------------------------------------------------------
    # Shared lifecycle
    # ------------------------------------------------------------------

    @property
    def require_user(self) -> bool:
        """Whether a run may only start as a user. Set it before ``start()``."""
        return self._require_user

    @require_user.setter
    def require_user(self, value: bool) -> None:
        if self._started:
            raise RuntimeError("Set require_user before start().")
        self._require_user = value

    @property
    def is_worker(self) -> bool:
        """Whether this process executes workflows: false only for ``AGENT_WORKER=false`` or ``0``."""
        return self._worker

    def start(self) -> None:
        """Create the workflow client and, in a worker, start the workflow runtime.

        Must be called before running any workflows.
        """
        if self._started:
            return

        # Built first: it refuses require_user on a dapr without interceptors,
        # and that must not leave the runtime running.
        client = workflow_client(
            DaprWorkflowClient,
            require_user=self._require_user,
            host=self._host,
            port=self._port,
        )
        if self._worker:
            self._workflow_runtime.start()
        self._workflow_client = client
        self._started = True
        logger.info(
            "Dapr Workflow %s started",
            "runtime" if self._worker else "client (not a worker)",
        )

    def shutdown(self) -> None:
        """Shutdown the workflow runtime and clean up resources."""
        if not self._started:
            return

        if self._worker:
            self._workflow_runtime.shutdown()
        if self._state_store is not None:
            self._state_store.close()
        self._started = False
        logger.info("Dapr Workflow runtime stopped")

    async def graceful_shutdown(self) -> None:
        """Stop the Dapr workflow runtime and close resources.

        Overrides ``SignalMixin.graceful_shutdown`` so the same cleanup path
        runs on SIGINT/SIGTERM (or a programmatic ``request_shutdown()``).
        ``shutdown()`` is synchronous and idempotent.
        """
        self.shutdown()

    @asynccontextmanager
    async def _serve_lifespan(self, _app: Any) -> AsyncIterator[None]:
        """FastAPI lifespan that ties the Dapr runtime to the server lifecycle.

        Starts the runtime on server startup and runs ``graceful_shutdown()``
        on server shutdown. uvicorn's own SIGINT/SIGTERM handling drives the
        shutdown phase, so the Dapr runtime and state store are always closed
        cleanly when the process is terminated.
        """
        self.start()
        try:
            yield
        finally:
            await self.graceful_shutdown()

    # ------------------------------------------------------------------
    # Shared workflow management
    # ------------------------------------------------------------------

    def get_workflow_status(self, workflow_id: str) -> Optional[dict[str, Any]]:
        """Get the status of a workflow.

        Args:
            workflow_id: The workflow instance ID.

        Returns:
            Dictionary with workflow status or None if not found.
        """
        if not self._started:
            raise RuntimeError("Runner not started. Call start() first.")
        assert self._workflow_client is not None

        state = self._workflow_client.get_workflow_state(instance_id=workflow_id)
        if state is None:
            return None

        return {
            "workflow_id": workflow_id,
            "status": str(state.runtime_status),
            "custom_status": state.serialized_custom_status,
            "created_at": (str(state.created_at) if state.created_at else None),
            "last_updated_at": (
                str(state.last_updated_at) if state.last_updated_at else None
            ),
        }

    def terminate_workflow(self, workflow_id: str) -> None:
        """Terminate a running workflow.

        Args:
            workflow_id: The workflow instance ID.
        """
        if not self._started:
            raise RuntimeError("Runner not started. Call start() first.")
        assert self._workflow_client is not None

        self._workflow_client.terminate_workflow(instance_id=workflow_id)
        logger.info("Terminated workflow: %s", workflow_id)

    def purge_workflow(self, workflow_id: str) -> None:
        """Purge a completed or terminated workflow.

        Args:
            workflow_id: The workflow instance ID.
        """
        if not self._started:
            raise RuntimeError("Runner not started. Call start() first.")
        assert self._workflow_client is not None

        self._workflow_client.purge_workflow(instance_id=workflow_id)
        logger.info("Purged workflow: %s", workflow_id)

    # ------------------------------------------------------------------
    # Shared polling loop
    # ------------------------------------------------------------------

    async def _poll_workflow(
        self,
        workflow_id: str,
        session_id: str,
        *,
        poll_interval: float = 0.5,
        parse_output: Any = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Poll a running workflow and yield status/completion events.

        Args:
            workflow_id: The workflow instance ID.
            session_id: Session identifier for event metadata.
            poll_interval: Seconds between polls.
            parse_output: Optional callable to parse serialized output
                into a completion event dict. If None, raw output is
                returned.

        Yields:
            Event dictionaries with workflow progress updates.
        """
        assert self._workflow_client is not None

        previous_status = None

        while True:
            await asyncio.sleep(poll_interval)

            state = self._workflow_client.get_workflow_state(instance_id=workflow_id)

            if state is None:
                yield {
                    "type": "workflow_error",
                    "workflow_id": workflow_id,
                    "error": "Workflow state not found",
                }
                break

            if state.runtime_status != previous_status:
                yield {
                    "type": "workflow_status_changed",
                    "workflow_id": workflow_id,
                    "status": str(state.runtime_status),
                    "custom_status": state.serialized_custom_status,
                }
                previous_status = state.runtime_status

            if state.runtime_status == WorkflowStatus.COMPLETED:
                output_data = state.serialized_output
                if output_data:
                    try:
                        output_dict = (
                            json.loads(output_data)
                            if isinstance(output_data, str)
                            else output_data
                        )
                        if parse_output:
                            yield parse_output(workflow_id, output_dict)
                        else:
                            yield {
                                "type": "workflow_completed",
                                "workflow_id": workflow_id,
                                "output": output_dict,
                            }
                    except Exception as e:
                        yield {
                            "type": "workflow_completed",
                            "workflow_id": workflow_id,
                            "raw_output": output_data,
                            "parse_error": str(e),
                        }
                else:
                    yield {
                        "type": "workflow_completed",
                        "workflow_id": workflow_id,
                    }
                break

            elif state.runtime_status == WorkflowStatus.FAILED:
                error_info = None
                if state.failure_details:
                    fd = state.failure_details
                    error_info = {
                        "message": getattr(fd, "message", str(fd)),
                        "error_type": getattr(fd, "error_type", None),
                        "stack_trace": getattr(fd, "stack_trace", None),
                    }
                yield {
                    "type": "workflow_failed",
                    "workflow_id": workflow_id,
                    "error": error_info,
                }
                break

            elif state.runtime_status == WorkflowStatus.TERMINATED:
                yield {
                    "type": "workflow_terminated",
                    "workflow_id": workflow_id,
                }
                break

    # ------------------------------------------------------------------
    # Shared sync wrapper
    # ------------------------------------------------------------------

    def _run_sync(self, coro: Any, timeout: float = 300.0) -> Any:
        """Run an async coroutine synchronously with a timeout.

        Args:
            coro: The coroutine to execute.
            timeout: Maximum wait time in seconds.

        Returns:
            The coroutine result.
        """
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(asyncio.wait_for(coro, timeout=timeout))
        finally:
            loop.close()

    # ------------------------------------------------------------------
    # Shared serve pattern
    # ------------------------------------------------------------------

    def serve(
        self,
        *,
        port: int = 5001,
        host: str = "0.0.0.0",
        pubsub_name: Optional[str] = None,
        subscribe_topic: Optional[str] = None,
        publish_topic: Optional[str] = None,
        oauth: Optional["OAuthConfig"] = None,
    ) -> None:
        """Start an HTTP server exposing /agent/run endpoints.

        Creates a FastAPI app, calls ``_setup_telemetry()``, starts the
        runtime, and registers POST/GET ``/agent/run`` endpoints plus
        ``GET /`` and ``GET /healthz`` health routes that return 200 once
        startup has finished and 503 after the runner shuts down.

        When pub/sub parameters are provided, also registers Dapr
        programmatic subscription endpoints so the agent can receive
        tasks via pub/sub and publish results.

        Args:
            port: Port to listen on (default: 5001).
            host: Host to bind to (default: 0.0.0.0).
            pubsub_name: Dapr pub/sub component name for event-driven
                communication (e.g. ``"agent-pubsub"``).
            subscribe_topic: Topic to subscribe to for incoming tasks.
            publish_topic: Topic to publish results to after completion.
            oauth: Verify the caller on the ``/agent`` routes with
                :class:`diagrid.identity.asgi.OAuthMiddleware`, and start
                each run as that caller. Needs ``diagrid[identity]``. See
                :func:`diagrid.identity.asgi.acting_as_verified_caller` for
                which callers a run can start as. Runs started from pub/sub
                events carry no caller, so they start with no user; with
                ``require_user`` such an event is dropped.
        """
        try:
            import uvicorn
        except ImportError:
            raise ImportError(_SERVE_DEPENDENCIES_MESSAGE)

        app = self._build_serve_app(
            pubsub_name=pubsub_name,
            subscribe_topic=subscribe_topic,
            publish_topic=publish_topic,
            oauth=oauth,
        )
        uvicorn.run(app, host=host, port=port)

    def _build_serve_app(
        self,
        *,
        pubsub_name: Optional[str] = None,
        subscribe_topic: Optional[str] = None,
        publish_topic: Optional[str] = None,
        oauth: Optional["OAuthConfig"] = None,
    ) -> "FastAPI":
        """Build the FastAPI app ``serve()`` runs."""
        try:
            from fastapi import FastAPI, HTTPException, Request
            from fastapi.responses import JSONResponse
        except ImportError:
            raise ImportError(_SERVE_DEPENDENCIES_MESSAGE)

        app = FastAPI(lifespan=self._serve_lifespan)

        # With oauth, the /agent routes live on a mounted app of their own,
        # so the middleware does not also refuse the sidecar's pub/sub calls.
        agent_app = app
        agent_prefix = "/agent"
        if oauth is not None:
            from diagrid.identity.asgi import OAuthMiddleware

            agent_app = FastAPI()
            agent_app.add_middleware(OAuthMiddleware, config=oauth)
            app.mount(agent_prefix, agent_app)
            agent_prefix = ""

        self._setup_telemetry()
        self._setup_serve_defaults()

        # Set up pub/sub publisher if configured
        pubsub_client = None
        if pubsub_name and publish_topic:
            from diagrid.agent.core.pubsub import DaprPubSub

            pubsub_client = DaprPubSub(pubsub_name=pubsub_name)

        runner_ref = self

        async def _run_and_collect(request: dict) -> dict:  # type: ignore[type-arg]
            """Run the agent and collect the result."""
            session_id = request.get(
                "session_id",
                request.get("thread_id", uuid.uuid4().hex[:8]),
            )
            result: dict[str, Any] = {}
            async for event in runner_ref._serve_run(
                request=request, session_id=session_id
            ):
                if event["type"] == "workflow_started":
                    result["instance_id"] = event["workflow_id"]
                elif event["type"] == "workflow_completed":
                    result.update(event)
                    break
                elif event["type"] == "workflow_failed":
                    result.update(event)
                    break

            # Publish result to topic if configured
            if pubsub_client and publish_topic:
                try:
                    pubsub_client.publish(publish_topic, result)
                    logger.info("Published result to topic=%s", publish_topic)
                except Exception as e:
                    logger.error("Failed to publish result: %s", str(e))

            return result

        # Health routes: platforms probe the app (Catalyst uses ``GET /``)
        # and route no invocations to it until these answer 200. Uvicorn only
        # serves requests once the lifespan, which starts the runtime, is up;
        # after shutdown() the runner is no longer running and they answer 503.
        # They stay on the root app, outside the oauth middleware.
        @app.get("/")
        @app.get("/healthz")
        async def health() -> dict:  # type: ignore[type-arg]
            if not runner_ref.is_running:
                raise HTTPException(status_code=503, detail="not ready")
            return {"status": "ok"}

        def _acting_as_caller(http_request: Request) -> ContextManager[None]:
            if oauth is None:
                return nullcontext()
            from diagrid.identity.asgi import acting_as_verified_caller

            return acting_as_verified_caller(
                http_request, oauth, required=runner_ref._require_user
            )

        @agent_app.post(f"{agent_prefix}/run")
        async def run_agent(request: dict, http_request: Request) -> Any:  # type: ignore[type-arg]
            try:
                with _acting_as_caller(http_request):
                    return await _run_and_collect(request)
            except UserTokenRejectedError as err:
                status = (
                    _HTTP_UNAUTHORIZED
                    if err.code in _REAUTHENTICATE_CODES
                    else _HTTP_FORBIDDEN
                )
                return JSONResponse(
                    status_code=status,
                    content={"error": err.code, "message": str(err)},
                    headers={"Cache-Control": "no-store"},
                )

        @agent_app.get(f"{agent_prefix}/run/{{workflow_id}}")
        async def get_status(workflow_id: str) -> dict:  # type: ignore[type-arg]
            status = self.get_workflow_status(workflow_id)
            if status is None:
                raise HTTPException(status_code=404, detail="Workflow not found")
            return status

        # Register Dapr programmatic subscription if configured
        if pubsub_name and subscribe_topic:

            @app.get("/dapr/subscribe")
            async def dapr_subscribe() -> list:  # type: ignore[type-arg]
                return [
                    {
                        "pubsubname": pubsub_name,
                        "topic": subscribe_topic,
                        "route": f"/events/{subscribe_topic}",
                    }
                ]

            @app.post(f"/events/{subscribe_topic}")
            async def handle_topic_event(request: Request) -> dict:  # type: ignore[type-arg]
                body = await request.json()

                # Extract task from CloudEvent data
                data = body.get("data", body)
                if isinstance(data, str):
                    try:
                        data = json.loads(data)
                    except (json.JSONDecodeError, TypeError):
                        data = {"task": data}
                if isinstance(data, dict) and "task" not in data:
                    data = {"task": json.dumps(data) if data else ""}

                logger.info("Received event on topic=%s", subscribe_topic)
                try:
                    return await _run_and_collect(data)
                except UserTokenRejectedError as err:
                    # Redelivery cannot add a user to the event, so drop it
                    # rather than have the sidecar retry it forever.
                    logger.warning(
                        "Dropped event on topic=%s: %s", subscribe_topic, err.code
                    )
                    return {"status": _PUBSUB_DROP}

        return app

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the workflow runtime is running."""
        return self._started

    # ------------------------------------------------------------------
    # Abstract methods for subclasses
    # ------------------------------------------------------------------

    @abstractmethod
    def _setup_telemetry(self) -> None:
        """Set up framework-specific OpenTelemetry instrumentation."""
        ...

    @abstractmethod
    def _setup_serve_defaults(self) -> None:
        """Set up framework-specific serve defaults (e.g. workflow input factories)."""
        ...

    @abstractmethod
    async def _serve_run(
        self,
        request: dict,
        session_id: str,  # type: ignore[type-arg]
    ) -> AsyncIterator[dict[str, Any]]:
        """Handle a POST /agent/run request.

        Subclasses should map the request to a workflow input,
        start the workflow, and yield events.
        """
        ...
        # Make this an async generator
        yield  # type: ignore[misc]  # pragma: no cover

    @abstractmethod
    def _register_workflow_components(self) -> None:
        """Register workflow and activities on ``self._workflow_runtime``."""
        ...
