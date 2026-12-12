# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The workflow client interceptor that starts runs as the user.

Give it to the workflow client through the SDK's public hook::

    from dapr.ext.workflow import DaprWorkflowClient
    from diagrid.identity.start import start_interceptors

    client = DaprWorkflowClient(interceptors=start_interceptors())

The runners in ``diagrid.agent`` already do, through :func:`workflow_client`.
Inside an open :func:`diagrid.identity.acting_as` block, ``StartInstance``
carries the user's token as ``x-diagrid-user-token`` metadata.  Every other
call goes out unchanged, so the token is sent nowhere else.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, List, Optional, Tuple, Union, cast

import grpc

from diagrid.identity.acting import _open_acting_as, _start_token
from diagrid.identity.errors import UserTokenErrorCodes, UserTokenRejectedError
from diagrid.identity.outbound import USER_TOKEN_HEADER

__all__ = [
    "REQUIRE_SESSION_METADATA",
    "USER_TOKEN_METADATA",
    "UserTokenStartInterceptor",
    "start_interceptors",
    "workflow_client",
]

# gRPC metadata keys must be lower case.
USER_TOKEN_METADATA = USER_TOKEN_HEADER.lower()
REQUIRE_SESSION_METADATA = "x-diagrid-require-session"
_REQUIRE_SESSION_VALUE = "true"
_START_METHOD_SUFFIX = "TaskHubSidecarService/StartInstance"
_REDACTED = "<redacted>"

# The sidecar answers a refused start with these.  UNAVAILABLE (verification
# temporarily down) stays a plain RpcError, as for any transient failure.
_REFUSAL_CODES = frozenset({grpc.StatusCode.UNAUTHENTICATED})
_REQUIRED_REFUSAL_CODES = _REFUSAL_CODES | {grpc.StatusCode.FAILED_PRECONDITION}


_Metadata = Tuple[Tuple[str, Union[str, bytes]], ...]


class _ClientCallDetails(grpc.ClientCallDetails):
    """A concrete :class:`grpc.ClientCallDetails` with replaced metadata."""

    def __init__(self, details: grpc.ClientCallDetails, metadata: _Metadata) -> None:
        self.method = details.method
        self.timeout = details.timeout
        self.metadata = metadata
        self.credentials = details.credentials
        self.wait_for_ready = getattr(details, "wait_for_ready", None)
        self.compression = getattr(details, "compression", None)


class UserTokenStartInterceptor(grpc.UnaryUnaryClientInterceptor):
    """Adds the open :func:`~diagrid.identity.acting_as` user to ``StartInstance``.

    Args:
        require_user: Refuse a start with no open ``acting_as`` block, and
            send ``x-diagrid-require-session`` on every start, as
            ``acting_as(..., required=True)`` does.

    Raises (from the start call):
        UserTokenRejectedError: the token could not be used, a user is
            required and none is open, or the sidecar refused the start.
    """

    def __init__(self, require_user: bool = False) -> None:
        self._require_user = require_user

    def intercept_unary_unary(
        self,
        continuation: Callable[[grpc.ClientCallDetails, Any], Any],
        client_call_details: grpc.ClientCallDetails,
        request: Any,
    ) -> Any:
        if not _is_start(client_call_details.method):
            return continuation(client_call_details, request)

        state = _open_acting_as()
        required = self._require_user or (state is not None and state.required)
        if state is None:
            if required:
                raise UserTokenRejectedError(
                    UserTokenErrorCodes.MISSING,
                    "this runner requires a user, and the run was started "
                    "outside acting_as(...)",
                )
            return continuation(client_call_details, request)

        token = _start_token(state)
        extra = [(USER_TOKEN_METADATA, token)]
        if required:
            extra.append((REQUIRE_SESSION_METADATA, _REQUIRE_SESSION_VALUE))
        outcome = continuation(_with_metadata(client_call_details, extra), request)
        refusal_codes = _REQUIRED_REFUSAL_CODES if required else _REFUSAL_CODES
        if isinstance(outcome, grpc.RpcError) and outcome.code() in refusal_codes:
            # Not chained: the RpcError's own details are unredacted.
            raise _rejected(outcome, token) from None
        return outcome


def start_interceptors(
    require_user: bool = False,
) -> List[grpc.UnaryUnaryClientInterceptor]:
    """The interceptors to pass as ``DaprWorkflowClient(interceptors=...)``."""
    return [UserTokenStartInterceptor(require_user=require_user)]


_NO_INTERCEPTORS = (
    "the installed dapr's DaprWorkflowClient does not accept interceptors=, "
    "so runs cannot start as the user; upgrade dapr to a release whose "
    "workflow client takes interceptors"
)


def workflow_client(
    client_cls: Optional[Callable[..., Any]] = None,
    *,
    require_user: bool = False,
    **kwargs: Any,
) -> Any:
    """Build a workflow client that starts runs as the user.

    Passes :func:`start_interceptors` when *client_cls* (by default dapr's
    ``DaprWorkflowClient``) accepts ``interceptors=``.  An older dapr does
    not, and its client still works for runs that start with no user; a
    start inside :func:`~diagrid.identity.acting_as` then raises instead of
    going out without the user.

    Raises:
        RuntimeError: *require_user* is set and the client cannot take the
            interceptor.
    """
    if client_cls is None:
        from dapr.ext.workflow import DaprWorkflowClient

        # Typed loosely: a released dapr's stub has no interceptors= yet.
        client_cls = cast(Callable[..., Any], DaprWorkflowClient)
    if _accepts_interceptors(client_cls):
        return client_cls(
            interceptors=start_interceptors(require_user=require_user), **kwargs
        )
    if require_user:
        raise RuntimeError(f"require_user is set, but {_NO_INTERCEPTORS}")
    client = client_cls(**kwargs)
    _refuse_user_starts(client)
    return client


def _accepts_interceptors(client_cls: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(client_cls).parameters
    except (TypeError, ValueError):
        return True
    return "interceptors" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _refuse_user_starts(client: Any) -> None:
    """Make *client* refuse a start inside ``acting_as`` it cannot send."""
    schedule = client.schedule_new_workflow

    @functools.wraps(schedule)
    def schedule_new_workflow(*args: Any, **kwargs: Any) -> Any:
        if _open_acting_as() is not None:
            raise RuntimeError(
                f"this run was started inside acting_as(...), but {_NO_INTERCEPTORS}"
            )
        return schedule(*args, **kwargs)

    client.schedule_new_workflow = schedule_new_workflow


def _is_start(method: Any) -> bool:
    if isinstance(method, bytes):
        method = method.decode("ascii", errors="replace")
    return isinstance(method, str) and method.endswith(_START_METHOD_SUFFIX)


def _with_metadata(
    details: grpc.ClientCallDetails, extra: List[Tuple[str, str]]
) -> grpc.ClientCallDetails:
    """*details* with *extra* added and any caller-set copy of its keys dropped."""
    keys = {key for key, _ in extra}
    kept = tuple(
        (key, value)
        for key, value in (details.metadata or ())
        if key.lower() not in keys
    )
    return _ClientCallDetails(details, kept + tuple(extra))


def _rejected(error: grpc.RpcError, token: str) -> UserTokenRejectedError:
    code = error.code()
    name = code.name if code is not None else "UNKNOWN"
    reason = (error.details() or "no reason given").replace(token, _REDACTED)
    return UserTokenRejectedError(
        name,
        f"the sidecar refused to start this run as the user: {reason}. A token "
        "issued more than two hours ago must be refreshed before starting again",
    )
