# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Outbound credentials for calls to the app's own sidecar.

Each request carries one of: the workflow session (``x-diagrid-workflow-session``
and ``x-diagrid-workflow-execution``) inside a session activity; else the
caller's ``X-Diagrid-User-Token``; else nothing.  They only go to the sidecar:
``DAPR_HTTP_ENDPOINT``, else ``http://$DAPR_RUNTIME_HOST:$DAPR_HTTP_PORT``
(``127.0.0.1:3500`` by default), or the ``sidecar_url`` you pass.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Generator, Optional, Type, Union

import httpx2

from diagrid.identity.errors import (
    SessionExpiredError,
    SessionForwardUnsupportedError,
    SessionInsufficientScopeError,
    SessionInvalidError,
    WorkflowSessionError,
    WorkflowSessionErrorCodes,
)
from diagrid.identity.outbound import USER_TOKEN_HEADER, _outbound_identity_headers
from diagrid.identity.workflow import WorkflowSession, _current_workflow_session

logger = logging.getLogger(__name__)

SESSION_HEADER = "x-diagrid-workflow-session"
EXECUTION_HEADER = "x-diagrid-workflow-execution"
CREDENTIAL_HEADERS = (SESSION_HEADER, EXECUTION_HEADER, USER_TOKEN_HEADER)
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})

__all__ = [
    "DiagridIdentityAuth",
    "raise_for_session_error",
    "session_error_from_response",
    "workflow_session_headers",
]


def _is_sidecar(url: Union[str, httpx2.URL], sidecar_url: Optional[str]) -> bool:
    """Whether *url* has the sidecar's origin; loopback names count as one host."""
    if not sidecar_url:
        host = os.environ.get("DAPR_RUNTIME_HOST") or "127.0.0.1"
        port = os.environ.get("DAPR_HTTP_PORT") or "3500"
        sidecar_url = os.environ.get("DAPR_HTTP_ENDPOINT") or f"http://{host}:{port}"
    target, sidecar = httpx2.URL(url).origin, httpx2.URL(sidecar_url).origin
    return (target.scheme, target.port) == (sidecar.scheme, sidecar.port) and (
        target.host == sidecar.host or {target.host, sidecar.host} <= _LOOPBACK
    )


def _credential_headers(session: Optional[WorkflowSession]) -> Dict[str, str]:
    if session is not None:
        return {SESSION_HEADER: session.grant, EXECUTION_HEADER: session.execution_id}
    return _outbound_identity_headers()


def workflow_session_headers(
    url: Union[str, httpx2.URL, None] = None, *, sidecar_url: Optional[str] = None
) -> Dict[str, str]:
    """The headers :class:`DiagridIdentityAuth` would send, for plain-header clients.

    Use them only on calls to the sidecar; given a *url* that is not the
    sidecar, returns an empty dict.
    """
    if url is not None and not _is_sidecar(url, sidecar_url):
        return {}
    return _credential_headers(_current_workflow_session())


def _set_credentials(
    request: httpx2.Request,
    session: Optional[WorkflowSession],
    sidecar_url: Optional[str],
) -> None:
    """Clear every credential header on *request*, then set the chosen ones."""
    for name in CREDENTIAL_HEADERS:
        request.headers.pop(name, None)
    if not _is_sidecar(request.url, sidecar_url):
        logger.debug("credentials withheld: %s is not the sidecar", request.url)
        return
    request.headers.update(_credential_headers(session))


class DiagridIdentityAuth(httpx2.Auth):
    """``httpx2`` auth sending the workflow session or the user token.

    Unbound, it reads the context when each request is sent, so one instance
    is safe to share.  Bound to *session*, it always sends that session: use
    it for a client whose requests go out on another thread.
    """

    def __init__(
        self,
        session: Optional[WorkflowSession] = None,
        *,
        sidecar_url: Optional[str] = None,
    ) -> None:
        self._session = session
        self._sidecar_url = sidecar_url

    def __repr__(self) -> str:
        return f"DiagridIdentityAuth({'bound' if self._session else 'unbound'})"

    def auth_flow(
        self, request: httpx2.Request
    ) -> Generator[httpx2.Request, httpx2.Response, None]:
        session = self._session or _current_workflow_session()
        _set_credentials(request, session, self._sidecar_url)
        yield request


_FORBIDDEN_BY_CODE: Dict[str, Type[WorkflowSessionError]] = {
    WorkflowSessionErrorCodes.NO_SESSION: SessionInvalidError,
    WorkflowSessionErrorCodes.FORWARD_UNSUPPORTED: SessionForwardUnsupportedError,
}


def session_error_from_response(
    response: httpx2.Response,
) -> Optional[WorkflowSessionError]:
    """The session error a (read) response stands for, or ``None``.

    Only responses to requests that carried a session map; everything else
    passes through.
    """
    if SESSION_HEADER not in response.request.headers:
        return None
    if response.status_code == 401:
        return SessionExpiredError()
    if response.status_code != 403:
        return None
    try:
        body = json.loads(response.content or b"null")
    except ValueError:
        body = None
    code = body.get("error") if isinstance(body, dict) else None
    if isinstance(code, str) and code in _FORBIDDEN_BY_CODE:
        return _FORBIDDEN_BY_CODE[code]()
    if 'error="insufficient_scope"' in response.headers.get("WWW-Authenticate", ""):
        return SessionInsufficientScopeError()
    return None


def raise_for_session_error(response: httpx2.Response) -> None:
    """Raise the :class:`WorkflowSessionError` *response* stands for, if any."""
    error = session_error_from_response(response)
    if error is not None:
        raise error
