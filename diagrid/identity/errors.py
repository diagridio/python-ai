# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Wire error codes and the failure types the identity surface raises.

Dependency-free on purpose: :mod:`diagrid.identity` re-exports everything
here, and importing that package has to work on a bare install.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "IdentityNotConfiguredError",
    "OAuthErrorCodes",
    "SessionExpiredError",
    "SessionForwardUnsupportedError",
    "SessionInsufficientScopeError",
    "SessionInvalidError",
    "TokenVerificationError",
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


class WorkflowSessionErrorCodes:
    """The ``workflow.*`` codes the sidecar returns as ``{"error": "<code>"}``."""

    NO_SESSION: Final[str] = "workflow.no_session"
    FORWARD_UNSUPPORTED: Final[str] = "workflow.forward_unsupported"


class WorkflowSessionError(Exception):
    """The sidecar refused a call made with a workflow session.

    The message is ``tool_message``, fixed text a model may see; never the grant.
    """

    status_code = 0
    tool_message = "The call was refused for this run's user session; do not retry."

    def __init__(self) -> None:
        super().__init__(self.tool_message)


class SessionExpiredError(WorkflowSessionError):
    """401: the run's session has expired."""

    status_code = 401
    tool_message = "The user's session for this run has expired; do not retry."


class SessionInvalidError(WorkflowSessionError):
    """403 ``workflow.no_session``."""

    status_code = 403


class SessionForwardUnsupportedError(WorkflowSessionError):
    """403 ``workflow.forward_unsupported``: the target cannot take a session."""

    status_code = 403


class SessionInsufficientScopeError(WorkflowSessionError):
    """403 with ``WWW-Authenticate: ... error="insufficient_scope"``."""

    status_code = 403
    tool_message = "The user has not granted the access this needs; do not retry."
