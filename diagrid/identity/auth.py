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
import threading
from typing import (
    Awaitable,
    Callable,
    Collection,
    Dict,
    Generator,
    Optional,
    Set,
    Union,
)

import httpx2

from diagrid.identity.errors import WorkflowSessionError, _session_error_for
from diagrid.identity.outbound import USER_TOKEN_HEADER, _outbound_identity_headers
from diagrid.identity.workflow import (
    EXECUTION_HEADER,
    SESSION_HEADER,
    WorkflowSession,
    _current_workflow_session,
    _session_headers,
)

logger = logging.getLogger(__name__)

CREDENTIAL_HEADERS = (SESSION_HEADER, EXECUTION_HEADER, USER_TOKEN_HEADER)
# The sidecar's API token: for the sidecar alone, whatever origin was called.
API_TOKEN_HEADER = "dapr-api-token"
_LOOPBACK_IPS = frozenset({"127.0.0.1", "::1"})
_DEFAULT_SIDECAR_HOST = "127.0.0.1"
_DEFAULT_SIDECAR_PORT = "3500"

# httpx2 copies a request's ``extensions`` onto each redirect hop it builds,
# so an origin stamped on the first hop survives to be compared against later
# ones, and the auth that ran for the request stays visible to every hop.
_ORIGIN_EXTENSION = "diagrid_identity_origin"
_AUTH_EXTENSION = "diagrid_identity_auth"

__all__ = [
    "DiagridIdentityAuth",
    "default_sidecar_url",
    "session_error_from_response",
    "workflow_session_headers",
]

_warned: Set[str] = set()
_warn_lock = threading.Lock()


def _warn_once(message: str, *args: object) -> None:
    """Log *message* at WARNING the first time this process sees it."""
    with _warn_lock:
        if message in _warned:
            return
        _warned.add(message)
    logger.warning(message, *args)


def default_sidecar_url() -> str:
    """The app's own sidecar, as the Dapr environment names it."""
    host = os.environ.get("DAPR_RUNTIME_HOST") or _DEFAULT_SIDECAR_HOST
    port = os.environ.get("DAPR_HTTP_PORT") or _DEFAULT_SIDECAR_PORT
    return os.environ.get("DAPR_HTTP_ENDPOINT") or f"http://{host}:{port}"


def _is_sidecar(url: Union[str, httpx2.URL], sidecar_url: Optional[str]) -> bool:
    """Whether *url* has the sidecar's origin.

    ``localhost`` matches either loopback address, but ``127.0.0.1`` and
    ``::1`` stay distinct: an IPv4 and an IPv6 socket on one port can belong
    to different processes.
    """
    if not sidecar_url:
        sidecar_url = default_sidecar_url()
    try:
        target, sidecar = httpx2.URL(url).origin, httpx2.URL(sidecar_url).origin
    except (ValueError, httpx2.InvalidURL):
        return False
    hosts = {target.host, sidecar.host}
    return (target.scheme, target.port) == (sidecar.scheme, sidecar.port) and (
        len(hosts) == 1 or ("localhost" in hosts and bool(hosts & _LOOPBACK_IPS))
    )


def _credential_headers(session: Optional[WorkflowSession]) -> Dict[str, str]:
    if session is not None:
        return _session_headers(session)
    return _outbound_identity_headers()


def workflow_session_headers(
    url: Union[str, httpx2.URL], *, sidecar_url: Optional[str] = None
) -> Dict[str, str]:
    """The headers :class:`DiagridIdentityAuth` would send to *url*.

    For plain-header clients.  Returns an empty dict when *url* is not the
    sidecar, so pass the URL the headers will actually be sent to.
    """
    if not _is_sidecar(url, sidecar_url):
        return {}
    return _credential_headers(_current_workflow_session())


def _is_original_origin(request: httpx2.Request) -> bool:
    """Whether *request* still addresses the origin first called.

    httpx2 strips only ``Authorization`` when a redirect leaves the origin,
    so without this a redirect from the sidecar would hand the credential to
    whatever host it names, and a redirect from elsewhere would aim it at the
    sidecar.  Scheme, host and port must all match: unlike httpx2, an upgrade
    from HTTP to HTTPS counts as a different origin.
    """
    origin = request.url.origin
    original = request.extensions.setdefault(_ORIGIN_EXTENSION, origin)
    return bool(origin == original)


def _drop_off_sidecar(
    headers: Collection[str],
    sidecar_url: Optional[str],
    *,
    sidecar_only: Optional[Collection[str]] = None,
) -> Callable[[httpx2.Request], Awaitable[None]]:
    """A request hook removing caller-set *headers* a hop must not carry.

    Every one of them is removed once a redirect leaves the origin first
    called.  Those in *sidecar_only*, all of *headers* when it is ``None``,
    are also removed from any request not to the sidecar.  httpx2 strips only
    ``Authorization`` on a cross-origin redirect, so a ``dapr-api-token``
    would otherwise follow a redirect to another host.  Withholding a
    *sidecar_only* header from the origin first called logs a warning once,
    since otherwise the only sign is the server's 401.
    """
    names = tuple(headers)
    sidecar_names = {
        name.lower() for name in (names if sidecar_only is None else sidecar_only)
    }
    sidecar_hint = (
        f"set to {sidecar_url}"
        if sidecar_url
        else "found from DAPR_HTTP_ENDPOINT or DAPR_RUNTIME_HOST:DAPR_HTTP_PORT"
    )

    async def hook(request: httpx2.Request) -> None:
        on_origin = _is_original_origin(request)
        on_sidecar = on_origin and _is_sidecar(request.url, sidecar_url)
        for name in names:
            if on_origin and name.lower() in sidecar_names and not on_sidecar:
                if request.headers.pop(name, None) is not None:
                    _warn_once(
                        "%s withheld from %s: it goes only to the sidecar, %s",
                        name,
                        _format_origin(request.url.origin),
                        sidecar_hint,
                    )
            elif not on_origin:
                request.headers.pop(name, None)

    return hook


def _clear_credentials(request: httpx2.Request) -> None:
    for name in CREDENTIAL_HEADERS:
        request.headers.pop(name, None)


def _format_origin(origin: httpx2.Origin) -> str:
    """*origin* as ``scheme://host:port``, an IPv6 host in brackets."""
    host = f"[{origin.host}]" if ":" in origin.host else origin.host
    return f"{origin.scheme}://{host}:{origin.port}"


def _set_credentials(
    request: httpx2.Request,
    session: Optional[WorkflowSession],
    sidecar_url: Optional[str],
) -> None:
    """Clear every credential header on *request*, then set the chosen ones.

    Sets them only when *request* addresses the sidecar and the origin first
    called, so it is safe to rerun on every redirect hop.
    """
    _clear_credentials(request)
    credentials = _credential_headers(session)
    if _is_original_origin(request) and _is_sidecar(request.url, sidecar_url):
        request.headers.update(credentials)
    elif credentials:
        target = _format_origin(request.url.origin)
        logger.debug("credentials withheld from %s", target)
        _warn_once(
            "credentials withheld from %s: only the sidecar, called directly,"
            " gets them; call other services through it with service invocation",
            target,
        )


def _may_be_session_error(request: httpx2.Request, status: int) -> bool:
    """Whether *request* carried a session and the answer can refuse it."""
    return status in (401, 403) and SESSION_HEADER in request.headers


def _body_code(body: bytes) -> Optional[str]:
    """The ``error`` field of a JSON *body*, else ``None``."""
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    code = payload.get("error") if isinstance(payload, dict) else None
    return code if isinstance(code, str) else None


def _raw_body_code(headers: httpx2.Headers, raw: bytes) -> Optional[str]:
    """:func:`_body_code` for a body still in its ``Content-Encoding``."""
    try:
        body = httpx2.Response(200, headers=headers, content=raw).content
    except httpx2.DecodingError:
        return None
    return _body_code(body)


def session_error_from_response(
    response: httpx2.Response,
) -> Optional[WorkflowSessionError]:
    """The :class:`WorkflowSessionError` for *response*, else ``None``.

    Only a 401 or 403 answering a request that carried the workflow session
    maps; every other response gives ``None``.  The ``Client`` and
    ``AsyncClient`` factories raise it themselves, so this is for a client
    using :func:`workflow_session_headers` or a request hook.  Read the
    response first: an unread 403 body cannot name its ``workflow.*`` code.
    """
    try:
        request = response.request
    except RuntimeError:
        return None
    if not _may_be_session_error(request, response.status_code):
        return None
    try:
        code = _body_code(response.content)
    except httpx2.ResponseNotRead:
        code = None
    return _session_error_for(
        response.status_code, response.headers.get("www-authenticate", ""), code
    )


class DiagridIdentityAuth(httpx2.Auth):
    """The workflow session or the user token, for the identity clients.

    Pass it as ``auth=`` to :func:`diagrid.identity.http.Client` or
    :func:`diagrid.identity.http.AsyncClient`, which choose its credentials on
    every redirect hop.  httpx2 runs an auth once per request and copies its
    headers onto each hop, so on a plain ``httpx2`` client it sends nothing
    and logs a warning.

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

    def _apply(self, request: httpx2.Request) -> None:
        _set_credentials(
            request, self._session or _current_workflow_session(), self._sidecar_url
        )

    def auth_flow(
        self, request: httpx2.Request
    ) -> Generator[httpx2.Request, httpx2.Response, None]:
        _clear_credentials(request)
        request.extensions[_AUTH_EXTENSION] = self
        yield request
        if _ORIGIN_EXTENSION not in request.extensions:
            _warn_once(
                "DiagridIdentityAuth sent no credentials: a plain httpx2 client"
                " cannot check redirect hops, so use diagrid.identity.http.Client"
                " or AsyncClient"
            )
