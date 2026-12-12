# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Start workflow runs as the user: :func:`acting_as`.

Any run started inside the block starts as the user, whoever's code calls
``schedule_new_workflow``, as long as the workflow client carries the start
interceptor from :mod:`diagrid.identity.start`.  The token is sent only as
``StartInstance`` metadata, never in workflow input, and never logged.

Dependency-free on purpose: :mod:`diagrid.identity` re-exports
:func:`acting_as`, and importing that package has to work on a bare install.
"""

from __future__ import annotations

import base64
import binascii
import inspect
import json
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional, Union

from diagrid.identity.errors import (
    SignInRequired,
    UserTokenErrorCodes,
    UserTokenRejectedError,
)

__all__ = ["TokenProvider", "acting_as"]

TokenProvider = Callable[..., Any]
"""A synchronous callable returning an access token string.

It may accept ``force_refresh: bool`` (or ``**kwargs``), which python-ai passes
as ``True`` when the token it returned first is too old.
"""

FORCE_REFRESH_PARAMETER = "force_refresh"

# The dp Sentry refuses a token issued more than two hours before the start.
# Refreshing at 100 minutes leaves 20 for clock skew and a slow start.
_STALE_AFTER_MINUTES = 100
STALE_AFTER_SECONDS = _STALE_AFTER_MINUTES * 60

# Microsoft Graph audiences on the commercial cloud.  A Graph token can only
# be verified by Microsoft, so the dp Sentry always refuses it.
_GRAPH_AUDIENCES = frozenset(
    {
        "https://graph.microsoft.com",
        "https://graph.microsoft.com/",
        "00000003-0000-0000-c000-000000000000",
    }
)
_JWT_SEGMENTS = 3

_SIGN_IN_MESSAGE = "Sign in again to start this run as yourself."
_STALE_NOT_REFRESHABLE_MESSAGE = (
    f"the user token was issued more than {_STALE_AFTER_MINUTES} minutes ago "
    "and cannot be refreshed; pass a fresh token, or a token provider that "
    "accepts force_refresh"
)
_STALE_AFTER_REFRESH_MESSAGE = (
    "the identity provider returned a token issued more than "
    f"{_STALE_AFTER_MINUTES} minutes ago even after a forced refresh; its "
    "token cache or the clocks may be skewed"
)
_WRONG_AUDIENCE_MESSAGE = (
    "the user token is a Microsoft Graph token, which the sidecar cannot "
    "verify; request the .default scope of the API app registration your "
    "identity federation names (api://<app>/.default) instead of a Graph scope"
)


@dataclass(frozen=True)
class _ActingAs:
    """What an open :func:`acting_as` block starts runs with.  Never logged."""

    source: Union[str, TokenProvider]
    accepts_force_refresh: bool
    required: bool

    def __repr__(self) -> str:
        return f"_ActingAs(source=<redacted>, required={self.required!r})"


_acting_as: ContextVar[Optional[_ActingAs]] = ContextVar(
    "_diagrid_acting_as", default=None
)


@contextmanager
def acting_as(
    token_or_provider: Union[str, TokenProvider], required: bool = False
) -> Iterator[None]:
    """Start every run in this block as the user.

    Args:
        token_or_provider: The user's access token, or a synchronous
            :data:`TokenProvider` called just before each start.  A provider
            that accepts ``force_refresh`` is called again with
            ``force_refresh=True`` when its token is over 100 minutes old.
        required: Send ``x-diagrid-require-session`` with the start, so a
            sidecar that would start the run with no user refuses it instead.

    A token that cannot be used raises
    :class:`~diagrid.identity.errors.UserTokenRejectedError` at the start;
    the run is never started without a user instead.  The block is backed by
    a :class:`~contextvars.ContextVar`: a start on another thread sees it
    only when that thread runs in a :func:`contextvars.copy_context` copy.

    Raises:
        TypeError: *token_or_provider* is an ``async def`` function, or
            neither a string nor a callable.
    """
    reset = _acting_as.set(_state_for(token_or_provider, required))
    try:
        yield
    finally:
        _acting_as.reset(reset)


def _state_for(
    token_or_provider: Union[str, TokenProvider], required: bool
) -> _ActingAs:
    if isinstance(token_or_provider, str):
        return _ActingAs(
            token_or_provider, accepts_force_refresh=False, required=required
        )
    if inspect.iscoroutinefunction(token_or_provider):
        raise TypeError(
            "acting_as takes a synchronous token provider; an async def "
            "provider is not supported"
        )
    if not callable(token_or_provider):
        raise TypeError(
            "acting_as takes a token string or a token provider, not "
            f"{type(token_or_provider).__name__}"
        )
    return _ActingAs(
        token_or_provider,
        accepts_force_refresh=_accepts_force_refresh(token_or_provider),
        required=required,
    )


def _accepts_force_refresh(provider: TokenProvider) -> bool:
    """Whether *provider* takes ``force_refresh`` by name or through ``**kwargs``."""
    try:
        parameters = inspect.signature(provider).parameters.values()
    except (ValueError, TypeError):
        return False
    for parameter in parameters:
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if (
            parameter.name == FORCE_REFRESH_PARAMETER
            and parameter.kind is not inspect.Parameter.POSITIONAL_ONLY
        ):
            return True
    return False


def _open_acting_as() -> Optional[_ActingAs]:
    """Internal: the block the start interceptor reads, or ``None``."""
    return _acting_as.get()


def _start_token(state: _ActingAs, now: Optional[float] = None) -> str:
    """Internal: the checked token to send with one start.

    Raises:
        UserTokenRejectedError: the token is missing, too old or for Graph,
            or the provider failed.
    """
    if now is None:
        now = time.time()
    if isinstance(state.source, str):
        token = _checked(state.source)
        if _is_stale(token, now):
            raise UserTokenRejectedError(
                UserTokenErrorCodes.STALE, _STALE_NOT_REFRESHABLE_MESSAGE
            )
        return token

    token = _checked(_call_provider(state.source, force_refresh=False))
    if not _is_stale(token, now):
        return token
    if not state.accepts_force_refresh:
        raise UserTokenRejectedError(
            UserTokenErrorCodes.STALE, _STALE_NOT_REFRESHABLE_MESSAGE
        )
    token = _checked(_call_provider(state.source, force_refresh=True))
    if _is_stale(token, now):
        raise UserTokenRejectedError(
            UserTokenErrorCodes.STALE, _STALE_AFTER_REFRESH_MESSAGE
        )
    return token


def _call_provider(provider: TokenProvider, *, force_refresh: bool) -> Any:
    try:
        if force_refresh:
            result = provider(**{FORCE_REFRESH_PARAMETER: True})
        else:
            result = provider()
    except SignInRequired as err:
        raise UserTokenRejectedError(
            UserTokenErrorCodes.SIGN_IN_REQUIRED, _SIGN_IN_MESSAGE
        ) from err
    except Exception as err:
        raise UserTokenRejectedError(
            UserTokenErrorCodes.PROVIDER_FAILED,
            f"the token provider raised {type(err).__name__}; the start may "
            "succeed if retried",
            retryable=True,
        ) from err
    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        raise UserTokenRejectedError(
            UserTokenErrorCodes.PROVIDER_INVALID,
            "the token provider returned an awaitable; it must be synchronous",
        )
    if result is not None and not isinstance(result, str):
        raise UserTokenRejectedError(
            UserTokenErrorCodes.PROVIDER_INVALID,
            "the token provider must return the access token string, not "
            f"{type(result).__name__}",
        )
    return result


def _checked(token: Optional[str]) -> str:
    """*token*, refused when empty or a Graph token."""
    if not token:
        raise UserTokenRejectedError(
            UserTokenErrorCodes.SIGN_IN_REQUIRED, _SIGN_IN_MESSAGE
        )
    audience = _unverified_claims(token).get("aud")
    audiences = audience if isinstance(audience, list) else [audience]
    if any(isinstance(aud, str) and aud in _GRAPH_AUDIENCES for aud in audiences):
        raise UserTokenRejectedError(
            UserTokenErrorCodes.WRONG_AUDIENCE, _WRONG_AUDIENCE_MESSAGE
        )
    return token


def _is_stale(token: str, now: float) -> bool:
    issued_at = _unverified_claims(token).get("iat")
    if isinstance(issued_at, bool) or not isinstance(issued_at, (int, float)):
        return False
    return now - issued_at > STALE_AFTER_SECONDS


def _unverified_claims(token: str) -> Dict[str, Any]:
    """The JWT payload of *token*, unverified; empty when it is not a JWT.

    Only ever used to refuse a start or to refresh, never to let one
    through: the sidecar verifies the token.
    """
    segments = token.split(".")
    if len(segments) != _JWT_SEGMENTS:
        return {}
    payload = segments[1]
    try:
        decoded = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        claims = json.loads(decoded)
    except (binascii.Error, ValueError, RecursionError):
        return {}
    return claims if isinstance(claims, dict) else {}
