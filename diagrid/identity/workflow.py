# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The workflow session an activity acts under.

A run started on a user's behalf carries a session grant as the
``diagrid.io/session-grant`` tag on its ``ExecutionStarted`` event.  Schedule
activities with ``propagation=SESSION_PROPAGATION`` and decorate them with
:func:`with_workflow_session`; outbound calls made through
:class:`diagrid.identity.auth.DiagridIdentityAuth` then carry the session.
Child runs get no grant, and an activity never falls back to an ancestor's.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional, TypeVar, cast

from dapr.ext.workflow import PropagationScope

# dapr 1.19.0 defines NonRetryableError only in this private module and does
# not re-export it from dapr.ext.workflow; move to the public name once it does.
from dapr.ext.workflow._durabletask.task import NonRetryableError

from diagrid.identity.errors import WorkflowSessionError
from diagrid.identity.outbound import _current_user_token

logger = logging.getLogger(__name__)

SESSION_GRANT_TAG = "diagrid.io/session-grant"
SESSION_HEADER = "x-diagrid-workflow-session"
EXECUTION_HEADER = "x-diagrid-workflow-execution"
PROPAGATION_SETTING = "DIAGRID_SESSION_PROPAGATION"
_OWN_HISTORY = "own_history"

_F = TypeVar("_F", bound=Callable[..., Any])

__all__ = [
    "SESSION_PROPAGATION",
    "SessionErrorMapping",
    "WorkflowSession",
    "map_session_error",
    "session_from_activity",
    "with_workflow_session",
    "workflow_session",
]


def _select_propagation(
    scopes: Any = PropagationScope, setting: Optional[str] = None
) -> Any:
    """``START_EVENT_ONLY`` when the SDK has it, else ``OWN_HISTORY``.

    ``DIAGRID_SESSION_PROPAGATION=own_history`` forces ``OWN_HISTORY``.
    """
    if setting is None:
        setting = os.environ.get(PROPAGATION_SETTING, "")
    if setting.strip().lower() == _OWN_HISTORY:
        return scopes.OWN_HISTORY
    return getattr(scopes, "START_EVENT_ONLY", scopes.OWN_HISTORY)


SESSION_PROPAGATION: PropagationScope = _select_propagation()


@dataclass(frozen=True)
class WorkflowSession:
    """One run's session grant and the execution it was read from.

    No instance ID: the grant names its run.  ``repr`` redacts the grant.
    """

    grant: str
    execution_id: str

    def __repr__(self) -> str:
        return f"WorkflowSession(grant=<redacted>, execution_id={self.execution_id!r})"


_current_session: ContextVar[Optional[WorkflowSession]] = ContextVar(
    "_current_workflow_session", default=None
)
_missing_start_warned = False
_missing_execution_warned = False
_warn_lock = threading.Lock()


def _current_workflow_session() -> Optional[WorkflowSession]:
    """Internal: the session :class:`DiagridIdentityAuth` reads at send time."""
    return _current_session.get()


def _warn_missing_start_event() -> None:
    global _missing_start_warned
    with _warn_lock:
        if _missing_start_warned:
            return
        _missing_start_warned = True
    logger.warning(
        "an activity's propagated history lacks its own run's start event, so it "
        "runs without a workflow session; if the runtime mishandles the "
        "start-event-only scope, set %s=%s",
        PROPAGATION_SETTING,
        _OWN_HISTORY,
    )


def _warn_missing_execution_id() -> None:
    global _missing_execution_warned
    with _warn_lock:
        if _missing_execution_warned:
            return
        _missing_execution_warned = True
    logger.warning(
        "an activity's run start event carries a session grant but no execution "
        "ID, so it runs without a workflow session"
    )


def session_from_activity(ctx: Any) -> Optional[WorkflowSession]:
    """Read the run's session from an activity's propagated history.

    Takes the ``ExecutionStarted`` event in the chunk whose instance is
    ``ctx.workflow_id``, whether that chunk holds just the start event or the
    run's full history.  ``None`` when nothing was propagated or the run has no
    grant; also ``None``, after a one-time warning, when the history lacks the
    run's own start event or that event has a grant but no execution ID, so the
    call fails closed.
    """
    history = ctx.get_propagated_history()
    if history is None:
        return None
    instance_id = ctx.workflow_id
    for event in history.get_events_by_instance_id(instance_id):
        if not event.HasField("executionStarted"):
            continue
        started = event.executionStarted
        if started.workflowInstance.instanceId not in ("", instance_id):
            continue
        return _session_from_start(
            started.tags.get(SESSION_GRANT_TAG, ""),
            started.workflowInstance.executionId.value,
        )
    _warn_missing_start_event()
    return None


def _session_from_start(grant: str, execution_id: str) -> Optional[WorkflowSession]:
    """The session a run's start event names, or ``None``.

    ``None`` when the start carries no grant, and also, after a one-time
    warning, when it carries a grant but no execution ID.
    """
    if not grant:
        return None
    if execution_id:
        return WorkflowSession(grant=grant, execution_id=execution_id)
    _warn_missing_execution_id()
    return None


def _session_headers(session: WorkflowSession) -> Dict[str, str]:
    """The headers that carry *session* to the sidecar."""
    return {SESSION_HEADER: session.grant, EXECUTION_HEADER: session.execution_id}


@contextmanager
def workflow_session(ctx: Any) -> Iterator[Optional[WorkflowSession]]:
    """Make the run's session current for an activity body.

    Always sets the contextvar (to ``None`` without a session), so a pooled
    thread never keeps an earlier activity's session, and resets it in
    ``finally``.  Also clears the caller's user token for the body, so a
    session activity sends its run's grant or nothing, never a token inherited
    from the context that created it.
    """
    user_token = _current_user_token.set(None)
    token = _current_session.set(session_from_activity(ctx))
    try:
        yield _current_session.get()
    finally:
        _current_session.reset(token)
        _current_user_token.reset(user_token)


def with_workflow_session(fn: _F) -> _F:
    """Run activity ``fn(ctx, ...)``, sync or async, under :func:`workflow_session`."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(ctx: Any, *args: Any, **kwargs: Any) -> Any:
            with workflow_session(ctx):
                return await fn(ctx, *args, **kwargs)

        return cast(_F, async_wrapper)

    @functools.wraps(fn)
    def wrapper(ctx: Any, *args: Any, **kwargs: Any) -> Any:
        with workflow_session(ctx):
            return fn(ctx, *args, **kwargs)

    return cast(_F, wrapper)


@dataclass(frozen=True)
class SessionErrorMapping:
    """What a session activity does with a :class:`WorkflowSessionError`.

    Attributes:
        tool_error: Text to hand the model as the tool's error result.
        activity_failure: Raise it to fail the activity without retries: the
            runtime skips the retry policy for a ``NonRetryableError``.
    """

    tool_error: str
    activity_failure: NonRetryableError


def map_session_error(error: WorkflowSessionError) -> SessionErrorMapping:
    """Turn *error* into a model-visible tool error and a non-retryable failure.

    Both are built from the error's code and fixed description, never from its
    message, so neither can carry a grant.
    """
    tool_error = (
        f"Tool call refused ({error.code}): {error.description}. "
        "Retrying will not help."
    )
    return SessionErrorMapping(
        tool_error=tool_error, activity_failure=NonRetryableError(tool_error)
    )
