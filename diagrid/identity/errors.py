# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Wire error codes and the failure types the identity surface raises.

Dependency-free on purpose: :mod:`diagrid.identity` re-exports everything
here, and importing that package has to work on a bare install.
"""

from __future__ import annotations

import re
from typing import Final, Optional

__all__ = [
    "IdentityNotConfiguredError",
    "OAuthErrorCodes",
    "SessionConfigurationError",
    "SessionExpiredError",
    "SessionForwardUnsupportedError",
    "SessionInsufficientScopeError",
    "SessionInvalidError",
    "SignInRequired",
    "TokenVerificationError",
    "UserTokenErrorCodes",
    "UserTokenRejectedError",
    "VerifierNotReadyError",
    "WorkflowSessionError",
    "WorkflowSessionErrorCodes",
]


class OAuthErrorCodes:
    """The ``oauth.*`` codes returned as ``{"error": "<code>"}``.

    A frozen wire contract shared with every other Diagrid SDK.
    """

    MISSING_TOKEN: Final[str] = "oauth.missing_token"
    NOT_CONFIGURED: Final[str] = "oauth.not_configured"
    VERIFIER_UNAVAILABLE: Final[str] = "oauth.verifier_unavailable"
    EXPIRED: Final[str] = "oauth.expired"
    INVALID_ISSUER: Final[str] = "oauth.invalid_issuer"
    INVALID_AUDIENCE: Final[str] = "oauth.invalid_audience"
    INVALID_SIGNATURE: Final[str] = "oauth.invalid_signature"
    DECODE_ERROR: Final[str] = "oauth.decode_error"
    INVALID_TOKEN: Final[str] = "oauth.invalid_token"
    MISSING_SCOPE: Final[str] = "oauth.missing_scope"


class VerifierNotReadyError(Exception):
    """JWKS key material has not loaded yet."""


class TokenVerificationError(Exception):
    """Signature or claim validation failed.

    Attributes:
        code: The :class:`OAuthErrorCodes` value the middleware puts on the
            wire for this failure.
    """

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


class IdentityNotConfiguredError(RuntimeError):
    """Identity coordinates could not be resolved, or resolved unusably.

    Subclasses :class:`RuntimeError`, which is what the middleware catches.
    """


class SessionConfigurationError(ValueError):
    """The app is configured in a way that could send one user's session for another."""


class WorkflowSessionErrorCodes:
    """The codes a :class:`WorkflowSessionError` carries as ``code``.

    ``NO_SESSION`` and ``FORWARD_UNSUPPORTED`` are the ``workflow.*`` codes the
    sidecar returns as ``{"error": "<code>"}`` on a 403.
    """

    EXPIRED: Final[str] = "workflow.session_expired"
    NO_SESSION: Final[str] = "workflow.no_session"
    FORWARD_UNSUPPORTED: Final[str] = "workflow.forward_unsupported"
    INSUFFICIENT_SCOPE: Final[str] = "insufficient_scope"


class WorkflowSessionError(Exception):
    """The sidecar refused a request that carried a workflow session.

    Retrying the call cannot help: the run's session does not change.  The
    message, ``repr`` and attributes never hold the grant.

    Attributes:
        status: The HTTP status the sidecar answered with.
        code: The :class:`WorkflowSessionErrorCodes` value for the failure.
    """

    status: int = 0
    code: str = ""
    description: str = "the sidecar refused this run's workflow session"

    def __init__(self, message: str = "") -> None:
        super().__init__(
            message or f"{self.description} (HTTP {self.status}, {self.code})"
        )


class SessionExpiredError(WorkflowSessionError):
    """401: the run's session has expired or was revoked."""

    status = 401
    code = WorkflowSessionErrorCodes.EXPIRED
    description = "this run's user session has expired"


class SessionInvalidError(WorkflowSessionError):
    """403 ``workflow.no_session``: the sidecar holds no session for the grant."""

    status = 403
    code = WorkflowSessionErrorCodes.NO_SESSION
    description = "this run has no valid user session"


class SessionForwardUnsupportedError(WorkflowSessionError):
    """403 ``workflow.forward_unsupported``: the target cannot take a session."""

    status = 403
    code = WorkflowSessionErrorCodes.FORWARD_UNSUPPORTED
    description = "the target does not accept a forwarded user session"


class SessionInsufficientScopeError(WorkflowSessionError):
    """403 with ``WWW-Authenticate: ... error="insufficient_scope"``."""

    status = 403
    code = WorkflowSessionErrorCodes.INSUFFICIENT_SCOPE
    description = "this run's user session lacks the scope the call needs"


# One ``name=value`` auth-param; a quoted value is consumed whole, so text
# inside another parameter's quoted string never matches as a parameter.
_AUTH_PARAM = re.compile(r'([\w!#$%&\'*+.^`|~-]+)\s*=\s*("(?:[^"\\]|\\.)*"|[^\s,"]*)')
_QUOTED_PAIR = re.compile(r"\\(.)")


def _is_insufficient_scope(www_authenticate: str) -> bool:
    """Whether a challenge carries ``error="insufficient_scope"`` exactly."""
    for match in _AUTH_PARAM.finditer(www_authenticate):
        name, value = match.groups()
        if name.lower() != "error":
            continue
        if value.startswith('"'):
            value = _QUOTED_PAIR.sub(r"\1", value[1:-1])
        if value.lower() == WorkflowSessionErrorCodes.INSUFFICIENT_SCOPE:
            return True
    return False


def _session_error_for(
    status: int, www_authenticate: str = "", code: Optional[str] = None
) -> Optional[WorkflowSessionError]:
    """The error for a sidecar answer to a session-carrying request, or ``None``.

    *code* is the ``error`` field of the response body.  ``None`` for any
    status or 403 this module does not name, so the response passes through.
    """
    if status == 401:
        return SessionExpiredError()
    if status != 403:
        return None
    if _is_insufficient_scope(www_authenticate):
        return SessionInsufficientScopeError()
    if code == WorkflowSessionErrorCodes.NO_SESSION:
        return SessionInvalidError()
    if code == WorkflowSessionErrorCodes.FORWARD_UNSUPPORTED:
        return SessionForwardUnsupportedError()
    return None


class UserTokenErrorCodes:
    """The ``user_token.*`` codes a :class:`UserTokenRejectedError` carries.

    A refusal from the sidecar carries the sidecar's gRPC status name
    instead, such as ``UNAUTHENTICATED``.
    """

    SIGN_IN_REQUIRED: Final[str] = "user_token.sign_in_required"
    STALE: Final[str] = "user_token.stale"
    PROVIDER_FAILED: Final[str] = "user_token.provider_failed"
    PROVIDER_INVALID: Final[str] = "user_token.provider_invalid"
    WRONG_AUDIENCE: Final[str] = "user_token.wrong_audience"
    MISSING: Final[str] = "user_token.missing"
    NOT_STARTABLE: Final[str] = "user_token.not_startable"


class SignInRequired(Exception):
    """Raised by a token provider when its IdP needs an interactive sign-in.

    :func:`diagrid.identity.acting_as` turns it into a
    :class:`UserTokenRejectedError` with ``user_token.sign_in_required``.
    """


class UserTokenRejectedError(Exception):
    """A run could not be started as the user.

    Raised before the start when the token is unusable, and after it when
    the sidecar refuses the start.  The run is never started without a user
    instead.  The message, ``repr`` and attributes never hold the token.

    Attributes:
        code: A :class:`UserTokenErrorCodes` value, or the sidecar's gRPC
            status name for a refusal from the sidecar.
        retryable: Whether starting again unchanged may succeed.
    """

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        self.code = code
        self.retryable = retryable
        super().__init__(f"{message} ({code})")
