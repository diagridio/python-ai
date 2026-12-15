#!/usr/bin/env python3

# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""
Example: a custom agent framework whose tool calls run as the user

A framework that runs its own Dapr workflow cannot be wrapped by a
`diagrid.agent` runner, so it wires the three identity pieces in itself:

1. Start the run inside `acting_as(...)`, on a `DaprWorkflowClient` built with
   `interceptors=start_interceptors()`.  The user's token goes to the sidecar
   as start metadata only, never in the workflow input.
2. Schedule each tool activity with `propagation=SESSION_PROPAGATION`, so the
   activity can read the run's session grant from its start event.
3. Decorate each tool activity with `with_workflow_session`, and make its MCP
   and HTTP calls on `diagrid.identity.http` clients, whose
   `DiagridIdentityAuth` sends the session to the sidecar.  The sidecar
   exchanges it for a token minted for the tool, which never sees the user's.

A run started without a user has no session, and its tool calls carry no
credential at all.

Prerequisites:
    1. Required packages: uv sync --all-packages --extra identity
    2. The MCP client: uv pip install "mcp>=1.26,<2"
    3. A Catalyst sidecar with the MCP server named by $MCP_SERVER in scope,
       and the app named by $DOWNSTREAM_APP_ID reachable by service invocation.
       Set SKIP_DOWNSTREAM=1 to run without that app: the run then makes the
       MCP call only.

Run:
    USER_TOKEN=<the user's access token> diagrid dev run --id identity-custom \
        -- python3 custom_framework.py

Leave USER_TOKEN unset to start the run with no user.
"""

import contextlib
import os
from typing import Any, ContextManager, Dict, Generator, List, Optional, cast

from dapr.ext.workflow import (
    DaprWorkflowClient,
    DaprWorkflowContext,
    WorkflowActivityContext,
    WorkflowRuntime,
    WorkflowState,
    WorkflowStatus,
)
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from diagrid.identity import WorkflowSessionError, acting_as
from diagrid.identity.http import AsyncClient, Client
from diagrid.identity.start import start_interceptors
from diagrid.identity.workflow import (
    SESSION_PROPAGATION,
    map_session_error,
    with_workflow_session,
)

API_TOKEN_HEADER = "dapr-api-token"
DEFAULT_DOWNSTREAM_APP_ID = "identity-downstream"
DEFAULT_MCP_PATH = "/mcp"
DEFAULT_MCP_SERVER = "identity-tools"
DEFAULT_MCP_TOOL = "whoami"
DEFAULT_SIDECAR_HOST = "127.0.0.1"
DEFAULT_SIDECAR_PORT = "3500"
DOWNSTREAM_METHOD = "whoami"
RUN_TIMEOUT_SECONDS = 60
SKIP_DOWNSTREAM_ENV = "SKIP_DOWNSTREAM"
SKIP_DOWNSTREAM_VALUES = frozenset({"1", "true", "yes"})
USER_TOKEN_ENV = "USER_TOKEN"


def sidecar_url() -> str:
    """The app's own sidecar, resolved as the identity clients resolve it."""
    endpoint = os.environ.get("DAPR_HTTP_ENDPOINT")
    if endpoint:
        return endpoint.rstrip("/")
    host = os.environ.get("DAPR_RUNTIME_HOST") or DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or DEFAULT_SIDECAR_PORT
    return f"http://{host}:{port}"


def mcp_url() -> str:
    """The MCP server named by `$MCP_SERVER`, through the sidecar's MCP route."""
    server = os.environ.get("MCP_SERVER") or DEFAULT_MCP_SERVER
    path = os.environ.get("MCP_PATH") or DEFAULT_MCP_PATH
    return f"{sidecar_url()}/v1.0/diagrid/mcp/{server}{path}"


def downstream_url() -> str:
    """The downstream app's `/whoami`, addressed through service invocation."""
    app_id = os.environ.get("DOWNSTREAM_APP_ID") or DEFAULT_DOWNSTREAM_APP_ID
    return f"{sidecar_url()}/v1.0/invoke/{app_id}/method/{DOWNSTREAM_METHOD}"


def sidecar_headers() -> Dict[str, str]:
    """The project's API token, which a Catalyst-hosted sidecar requires."""
    api_token = os.environ.get("DAPR_API_TOKEN")
    return {API_TOKEN_HEADER: api_token} if api_token else {}


def workflow_client(
    host: Optional[str] = None, port: Optional[str] = None
) -> DaprWorkflowClient:
    """A workflow client whose starts carry the open `acting_as` user."""
    return DaprWorkflowClient(host=host, port=port, interceptors=start_interceptors())


def _text_of(content: List[Any]) -> str:
    return "\n".join(getattr(block, "text", "") for block in content)


def _first_session_error(
    group: BaseExceptionGroup[BaseException],
) -> Optional[WorkflowSessionError]:
    """The first refusal in *group*, which the MCP client's task group raised."""
    sessions, _ = group.split(WorkflowSessionError)
    error: Any = sessions
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return cast(Optional[WorkflowSessionError], error)


@with_workflow_session
async def call_mcp_tool(ctx: WorkflowActivityContext, call: Dict[str, Any]) -> str:
    """Call one MCP tool through the sidecar, as the run's user if it has one."""
    try:
        async with AsyncClient(headers=sidecar_headers()) as http_client:
            # mcp 1.x annotates http_client as httpx.AsyncClient, so a type
            # checker rejects the identity client; it works at runtime.
            async with streamable_http_client(
                mcp_url(),
                http_client=http_client,  # type: ignore[arg-type]
            ) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(
                        call["tool"], call.get("arguments") or {}
                    )
    except WorkflowSessionError as refusal:
        raise map_session_error(refusal).activity_failure from None
    except BaseExceptionGroup as group:
        # A refusal fails the activity without retry, even beside other errors.
        error = _first_session_error(group)
        if error is None:
            raise
        raise map_session_error(error).activity_failure from None
    return _text_of(result.content)


@with_workflow_session
def call_http_tool(ctx: WorkflowActivityContext, _: Any) -> str:
    """Call the downstream app through the sidecar, as the run's user if any."""
    try:
        with Client(headers=sidecar_headers()) as client:
            response = client.get(downstream_url())
    except WorkflowSessionError as error:
        raise map_session_error(error).activity_failure from None
    response.raise_for_status()
    return response.text


def tool_run(
    ctx: DaprWorkflowContext, task: Dict[str, Any]
) -> Generator[Any, Any, Dict[str, str]]:
    """A hand-written agent loop, cut down to the two tool calls it makes."""
    mcp_result = yield ctx.call_activity(
        call_mcp_tool,
        input={"tool": task["tool"], "arguments": {}},
        propagation=SESSION_PROPAGATION,
    )
    # A missing flag means the downstream call, so a run started before the
    # flag existed replays the same two activities.
    if not task.get("downstream", True):
        return {"mcp": mcp_result}
    http_result = yield ctx.call_activity(
        call_http_tool, input=None, propagation=SESSION_PROPAGATION
    )
    return {"mcp": mcp_result, "http": http_result}


def downstream_enabled() -> bool:
    """False when ``$SKIP_DOWNSTREAM`` asks to run without the downstream app."""
    value = os.environ.get(SKIP_DOWNSTREAM_ENV, "").strip().lower()
    return value not in SKIP_DOWNSTREAM_VALUES


def start_run(client: DaprWorkflowClient, user_token: Optional[str]) -> str:
    """Start one run, as the user when there is a token."""
    as_user: ContextManager[None] = (
        acting_as(user_token) if user_token else contextlib.nullcontext()
    )
    tool = os.environ.get("MCP_TOOL") or DEFAULT_MCP_TOOL
    task = {"tool": tool, "downstream": downstream_enabled()}
    with as_user:
        return client.schedule_new_workflow(tool_run, input=task)


def outcome(instance_id: str, state: WorkflowState) -> str:
    """One line naming the run, its status, and its output or why it failed."""
    status = state.runtime_status
    if status == WorkflowStatus.COMPLETED:
        return f"run {instance_id} {status.name}: {state.serialized_output}"
    failure = state.failure_details
    if failure is None:
        return f"run {instance_id} {status.name}"
    return f"run {instance_id} {status.name}: {failure.error_type}: {failure.message}"


def main() -> None:
    runtime = WorkflowRuntime()
    runtime.register_workflow(tool_run)
    runtime.register_activity(call_mcp_tool)
    runtime.register_activity(call_http_tool)
    runtime.start()
    try:
        client = workflow_client()
        instance_id = start_run(client, os.environ.get(USER_TOKEN_ENV))
        try:
            state = client.wait_for_workflow_completion(
                instance_id, timeout_in_seconds=RUN_TIMEOUT_SECONDS
            )
        except TimeoutError:
            raise SystemExit(
                f"run {instance_id} did not finish within {RUN_TIMEOUT_SECONDS}s"
            ) from None
        if state is None:
            raise SystemExit(f"run {instance_id} not found")
        print(outcome(instance_id, state))
        if state.runtime_status != WorkflowStatus.COMPLETED:
            raise SystemExit(1)
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    main()
