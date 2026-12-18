# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""ASGI middleware for inbound user-token verification."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import contextmanager
from typing import Iterable, Iterator, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Scope

from diagrid.identity import (
    OAuthConfig,
    OAuthErrorCodes,
    TokenVerifier,
    VerifiedUser,
)
from diagrid.identity.acting import acting_as
from diagrid.identity.errors import UserTokenErrorCodes, UserTokenRejectedError
from diagrid.identity.outbound import (
    BEARER_PREFIX,
    USER_TOKEN_HEADER,
    clear_current_token,
    current_user_token,
    reset_current_token,
    set_current_token,
)
from diagrid.identity.verifier import (
    TokenVerificationError,
    VerifierNotReadyError,
    build_verifier,
)

logger = logging.getLogger(__name__)

# ``request.state`` is one namespace shared by every middleware in the stack,
# so the verified caller is namespaced rather than parked on ``state.user``.
_STATE_ATTRIBUTE = "diagrid_user"

# A path converter (``{path:path}``) routes ``//items/42`` as ``/items/42``,
# so repeated slashes are collapsed before a path is matched.
_REPEATED_SLASHES = re.compile(r"/{2,}")

__all__ = ["OAuthMiddleware", "acting_as_verified_caller", "verified_user"]


class OAuthMiddleware(BaseHTTPMiddleware):
    """Verifies ``X-Diagrid-User-Token`` on inbound requests.

    By default every request is verified.  An app behind a Dapr sidecar
    should pass *protected_paths*, the exact paths of its user-facing routes:
    the sidecar calls the app itself (``/dapr/config``, ``/dapr/subscribe``,
    health checks, actor and workflow routes) with no user token, and those
    calls must not be refused.  Any other path then passes through
    unverified, with no caller set, so a sidecar route added later is never
    blocked.  Paths are literal, not route templates, with a trailing slash
    ignored.

    An app with route templates (``/users/{user_id}``) passes *exempt_paths*
    instead: every request is verified except those under one of its
    entries, each matching that path and every path below it, for example
    ``{"/dapr", "/actors", "/healthz"}`` for the sidecar's calls.  A route
    added later is then verified unless it is exempted too.  Pass one of
    *protected_paths* and *exempt_paths*, not both.

    Both lists hold full paths as this app sees them: a parent app's mount
    or ``root_path`` is not part of them, but the prefix of a ``Mount``
    inside this app is, because the middleware runs before that mount
    strips it.  A ``Route("/ask")`` under this app's ``Mount("/api")`` is
    listed as ``/api/ask``.  Entries are literal, not wildcards.  Websocket
    connections are never verified.

    The verified caller is read with :func:`verified_user`.  The
    unnamespaced ``request.state.user`` slot is left alone — it belongs to
    the application.

    Usage::

        from fastapi import FastAPI, Request
        from diagrid.identity import OAuthConfig
        from diagrid.identity.asgi import OAuthMiddleware, verified_user

        app = FastAPI()
        app.add_middleware(
            OAuthMiddleware,
            config=OAuthConfig(scopes={"agent.invoke"}),
            protected_paths={"/invoke"},
        )

        @app.post("/invoke")
        async def invoke(request: Request):
            user = verified_user(request)
            return {"subject": user.subject}

    Pass *verifier* to supply the verifier yourself — a pre-built
    :class:`~diagrid.identity.verifier.JWKSVerifier`, or any
    :class:`~diagrid.identity.TokenVerifier` — instead of letting the
    middleware discover coordinates and build one on the first request.
    """

    def __init__(  # type: ignore[no-untyped-def]
        self,
        app,
        config: Optional[OAuthConfig] = None,
        verifier: Optional[TokenVerifier] = None,
        protected_paths: Optional[Iterable[str]] = None,
        exempt_paths: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__(app)
        if protected_paths is not None and exempt_paths is not None:
            raise ValueError("pass protected_paths or exempt_paths, not both")
        self._config = config or OAuthConfig()
        self._verifier: Optional[TokenVerifier] = verifier
        self._protected_paths: Optional[frozenset[str]] = (
            None
            if protected_paths is None
            else _path_set(protected_paths, "protected_paths")
        )
        self._exempt_paths: Optional[frozenset[str]] = (
            None if exempt_paths is None else _exempt_path_set(exempt_paths)
        )

    def _skips(self, scope: Scope) -> bool:
        """Whether the request at *scope* passes through unverified."""
        if self._protected_paths is None and self._exempt_paths is None:
            return False
        path = _normalise_path(_route_path(scope))
        if self._protected_paths is not None:
            return path not in self._protected_paths
        assert self._exempt_paths is not None
        return any(
            path == prefix or path.startswith(prefix + "/")
            for prefix in self._exempt_paths
        )

    def _get_verifier(self) -> TokenVerifier:
        if self._verifier is not None:
            return self._verifier
        self._verifier = build_verifier(
            issuer=self._config.issuer,
            audience=self._config.audience,
            jwks_uri=self._config.jwks_uri,
            allow_insecure_jwks=self._config.allow_insecure_jwks,
        )
        return self._verifier

    async def dispatch(self, request: Request, call_next):  # type: ignore[no-untyped-def]
        if self._skips(request.scope):
            clear_current_token()
            return await call_next(request)

        raw_header = request.headers.get(USER_TOKEN_HEADER, "")
        token = _trim_bearer(raw_header)

        if not token:
            if self._config.require_auth:
                return _error_response(401, OAuthErrorCodes.MISSING_TOKEN)
            clear_current_token()
            return await call_next(request)

        try:
            verifier = self._get_verifier()
        except RuntimeError:
            logger.warning("identity verifier not configured; rejecting request")
            return _error_response(503, OAuthErrorCodes.NOT_CONFIGURED)

        try:
            payload = verifier.verify(token)
        except VerifierNotReadyError:
            return _error_response(503, OAuthErrorCodes.VERIFIER_UNAVAILABLE)
        except TokenVerificationError as exc:
            status = 403 if exc.code == OAuthErrorCodes.MISSING_SCOPE else 401
            return _error_response(status, exc.code)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Ordered after the specific handlers: first, it would report a
            # correctly-rejected token as a verifier failure.  No caller can be
            # adjudicated, so the answer is 503 rather than a framework 500.
            logger.warning(
                "unexpected error verifying the user token (%s: %s); rejecting request",
                type(exc).__name__,
                exc,
            )
            return _error_response(503, OAuthErrorCodes.VERIFIER_UNAVAILABLE)

        scopes = _extract_scopes(payload)
        missing = self._config.scopes - scopes
        if missing:
            return _error_response(403, OAuthErrorCodes.MISSING_SCOPE)

        user = VerifiedUser(
            subject=payload.get("sub", ""),
            tenant=payload.get("tid", payload.get("tenant", "")),
            scopes=scopes,
            claims=payload,
            issuer_id=payload.get("iss", ""),
        )
        setattr(request.state, _STATE_ATTRIBUTE, user)
        cv_token = set_current_token(token)

        try:
            return await call_next(request)
        finally:
            reset_current_token(cv_token)


def verified_user(request: Request) -> Optional[VerifiedUser]:
    """The verified caller on *request*, or ``None``.

    ``None`` means the request carried no ``X-Diagrid-User-Token`` and the
    config allowed that (``require_auth=False``), or its path is not one of
    the middleware's *protected_paths* or is under one of its
    *exempt_paths*; a token that was present but invalid
    never reaches a protected handler.
    """
    user = getattr(request.state, _STATE_ATTRIBUTE, None)
    return user if isinstance(user, VerifiedUser) else None


@contextmanager
def acting_as_verified_caller(
    request: Request, config: OAuthConfig, *, required: bool = False
) -> Iterator[None]:
    """Start runs in this block as the caller :class:`OAuthMiddleware` verified.

    Only an identity provider's token can start a run as its user, so the
    block opens :func:`~diagrid.identity.acting_as` only when *config* pins
    ``issuer``: the verifier then accepts that issuer alone.  Without one it
    verifies the dataplane token service's tokens, which the inbound token
    exchange hands the app in place of the caller's own.  Such a caller, and
    a request with no token, start runs with no user, or are refused when
    *required* is set.

    Raises:
        UserTokenRejectedError: *required* is set and the caller cannot
            start a run as themselves.
    """
    user = verified_user(request)
    token = current_user_token()
    if user is None or not token:
        if required:
            raise UserTokenRejectedError(
                UserTokenErrorCodes.MISSING,
                "this agent requires a user, and the request carried no user token",
            )
        yield
        return
    if not config.issuer:
        if required:
            raise UserTokenRejectedError(
                UserTokenErrorCodes.NOT_STARTABLE,
                "the caller's token was issued by the dataplane token service, "
                "not an identity provider, so a run cannot start as its user",
            )
        _warn_not_startable()
        yield
        return
    with acting_as(token, required=required):
        yield


_not_startable_warned = False


def _warn_not_startable() -> None:
    global _not_startable_warned
    if _not_startable_warned:
        return
    _not_startable_warned = True
    logger.warning(
        "runs start with no user: the verified caller's token comes from the "
        "dataplane token service, which replaces the caller's identity provider "
        "token at the inbound token exchange; set OAuthConfig.issuer to the "
        "identity provider, and have callers reach the agent directly, to start "
        "runs as the caller"
    )


def _route_path(scope: Scope) -> str:
    """The path the router matches on: ``path`` with ``root_path`` removed.

    Under a mount or ``--root-path`` the ASGI ``path`` carries the prefix
    while routes are declared without it, so matching the raw path would let
    a protected route through unverified.  Mirrors Starlette's own
    route-path rule so the middleware and the router agree.
    """
    path: str = scope["path"]
    root_path: str = scope.get("root_path", "")
    if not root_path or not path.startswith(root_path):
        return path
    if path == root_path:
        return ""
    if path[len(root_path)] == "/":
        return path[len(root_path) :]
    return path


def _normalise_path(path: str) -> str:
    """*path* with repeated slashes collapsed and no trailing slash.

    ``/ask``, ``/ask/`` and ``//ask`` are one route, so none of them can
    reach a protected handler unverified.
    """
    return _REPEATED_SLASHES.sub("/", path).rstrip("/") or "/"


def _path_set(paths: Iterable[str], name: str) -> frozenset[str]:
    if isinstance(paths, str):
        raise TypeError(f"{name} must be a collection of paths, not a str")
    normalised = set()
    for path in paths:
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError(f"{name} entry {path!r} must start with '/'")
        if "{" in path or "*" in path:
            raise ValueError(
                f"{name} entry {path!r} is a route template or pattern; "
                "list literal paths"
            )
        normalised.add(_normalise_path(path))
    if not normalised:
        raise ValueError(f"{name} is empty; pass None to verify every request")
    return frozenset(normalised)


def _exempt_path_set(paths: Iterable[str]) -> frozenset[str]:
    normalised = _path_set(paths, "exempt_paths")
    if "/" in normalised:
        raise ValueError("exempt_paths entry '/' would exempt every request")
    return normalised


def _trim_bearer(value: str) -> str:
    value = value.strip()
    if value.upper().startswith(BEARER_PREFIX.upper()):
        value = value[len(BEARER_PREFIX) :]
    return value.strip()


def _extract_scopes(payload: dict) -> frozenset[str]:
    raw = payload.get("scp") or payload.get("scope") or payload.get("scopes", "")
    if isinstance(raw, list):
        return frozenset(raw)
    if isinstance(raw, str) and raw:
        return frozenset(raw.split())
    return frozenset()


def _error_response(status: int, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": code},
        headers={"Cache-Control": "no-store"},
    )
