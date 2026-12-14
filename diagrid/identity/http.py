# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Identity-aware HTTP clients for outbound on-behalf-of calls.

The sidecar mints an OBO token for whoever it identifies on the *inbound*
request.  An outbound call through the app's own sidecar is a separate,
stateless request, so the caller's credential has to ride on it explicitly::

    from mcp.client.streamable_http import streamable_http_client

    from diagrid.identity.auth import DiagridIdentityAuth
    from diagrid.identity.http import AsyncClient

    client = AsyncClient(auth=DiagridIdentityAuth(sidecar_url=SIDECAR_URL))

    url = SIDECAR_URL + MCP_PATH
    async with streamable_http_client(url, http_client=client) as (read, write, _):
        ...

Credentials come from :class:`diagrid.identity.auth.DiagridIdentityAuth`:
the workflow session inside a session activity, else the caller's token. They
are read at *send* time rather than baked in at construction, which is what
makes one long-lived client safe to share: concurrent requests each carry
their own caller's credential.

A 401 or 403 answering a request that carried the workflow session raises the
matching :class:`diagrid.identity.errors.WorkflowSessionError`; every other
response, including any answer to a user-token request, comes back as before.

Credentials go only to the sidecar's origin (``sidecar_url``, else the one
:mod:`diagrid.identity.auth` reads from the Dapr environment), and only
while a request stays on the origin first called: the client's transport
chooses them again as every hop leaves, after all of its request hooks.
Withholding one logs a warning, once per process, and a debug line every
time.  On a client you cannot replace, install :func:`identity_hook` instead,
as its last request hook, since a hook that runs after it can still send the
request elsewhere::

    httpx2.Client(event_hooks={"request": [identity_hook(sidecar_url=SIDECAR_URL)]})

These header names are not ones log scrubbers and tracing SDKs redact by
default.

On mcp 1.x a type checker rejects ``http_client=``: it is annotated
``httpx.AsyncClient`` there, where 2.x uses ``httpx2``.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union, cast

import httpx2

from diagrid.identity.auth import (
    _AUTH_EXTENSION,
    DiagridIdentityAuth,
    _may_be_session_error,
    _raw_body_code,
)
from diagrid.identity.errors import _session_error_for

_EventHook = Callable[..., Any]
_AnyClient = Union[httpx2.Client, httpx2.AsyncClient]

__all__ = [
    "AsyncClient",
    "Client",
    "attach_identity_headers",
    "attach_identity_headers_async",
    "identity_hook",
]


def attach_identity_headers(request: httpx2.Request) -> None:
    """Set the caller's credential headers on *request*, in place.

    An httpx2 ``request`` event hook for a synchronous client — use it when
    you already own a client you cannot replace::

        httpx2.Client(event_hooks={"request": [attach_identity_headers]})

    Makes the same choice as :class:`DiagridIdentityAuth`. The credential
    headers are cleared first, so a request never carries an identity the
    current context does not hold, whatever set it.  Install it last: a hook
    that runs after it sees the credentials and can send them elsewhere.
    """
    DiagridIdentityAuth()._apply(request)


async def attach_identity_headers_async(request: httpx2.Request) -> None:
    """Async counterpart of :func:`attach_identity_headers`.

    httpx2 requires an awaitable event hook on an ``AsyncClient``.
    """
    attach_identity_headers(request)


def identity_hook(
    sidecar_url: Optional[str] = None, *, asynchronous: bool = False
) -> _EventHook:
    """:func:`attach_identity_headers` for a sidecar you name yourself.

    Pass ``asynchronous=True`` for an ``httpx2.AsyncClient``::

        hook = identity_hook("http://127.0.0.1:3501", asynchronous=True)
        httpx2.AsyncClient(event_hooks={"request": [hook]})
    """
    auth = DiagridIdentityAuth(sidecar_url=sidecar_url)

    def hook(request: httpx2.Request) -> None:
        auth._apply(request)

    if not asynchronous:
        return hook

    async def hook_async(request: httpx2.Request) -> None:
        hook(request)

    return hook_async


def _auth_for(
    request: httpx2.Request, default: DiagridIdentityAuth
) -> DiagridIdentityAuth:
    """The :class:`DiagridIdentityAuth` httpx2 ran for *request*, else *default*.

    A per-request ``auth=`` or a later ``client.auth`` replaces the one the
    factory captured, and a bound session in it must still be the one sent.
    """
    ran = request.extensions.get(_AUTH_EXTENSION)
    return ran if isinstance(ran, DiagridIdentityAuth) else default


def _checked(
    request: httpx2.Request, response: httpx2.Response, raw: bytes
) -> httpx2.Response:
    """Raise the session error *response* maps to, else rebuild it from *raw*.

    *response* has been read and closed; the rebuilt one streams the same
    still-encoded bytes, so a 401 or 403 that does not map passes through.
    """
    status = response.status_code
    code = _raw_body_code(response.headers, raw) if status == 403 else None
    error = _session_error_for(
        status, response.headers.get("www-authenticate", ""), code
    )
    if error is not None:
        raise error
    return httpx2.Response(
        status,
        headers=response.headers,
        stream=httpx2.ByteStream(raw),
        request=request,
        extensions=response.extensions,
    )


class _IdentityTransport(httpx2.BaseTransport):
    """Chooses the credentials as each request leaves, after every hook."""

    def __init__(self, inner: httpx2.BaseTransport, auth: DiagridIdentityAuth) -> None:
        self._inner = inner
        self._auth = auth

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        _auth_for(request, self._auth)._apply(request)
        response = self._inner.handle_request(request)
        if not _may_be_session_error(request, response.status_code):
            return response
        try:
            raw = b"".join(cast(httpx2.SyncByteStream, response.stream))
        finally:
            response.close()
        return _checked(request, response, raw)

    def __enter__(self) -> _IdentityTransport:
        self._inner.__enter__()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._inner.__exit__(*exc_info)

    def close(self) -> None:
        self._inner.close()


class _AsyncIdentityTransport(httpx2.AsyncBaseTransport):
    """Async counterpart of :class:`_IdentityTransport`."""

    def __init__(
        self, inner: httpx2.AsyncBaseTransport, auth: DiagridIdentityAuth
    ) -> None:
        self._inner = inner
        self._auth = auth

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        _auth_for(request, self._auth)._apply(request)
        response = await self._inner.handle_async_request(request)
        if not _may_be_session_error(request, response.status_code):
            return response
        try:
            stream = cast(httpx2.AsyncByteStream, response.stream)
            raw = b"".join([chunk async for chunk in stream])
        finally:
            await response.aclose()
        return _checked(request, response, raw)

    async def __aenter__(self) -> _AsyncIdentityTransport:
        await self._inner.__aenter__()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self._inner.__aexit__(*exc_info)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _identity_auth(auth: Any) -> DiagridIdentityAuth:
    """Refuse any other ``auth``: it would silently replace the identity."""
    if auth is not None and not isinstance(auth, DiagridIdentityAuth):
        raise TypeError("auth must be a DiagridIdentityAuth")
    return auth or DiagridIdentityAuth()


def _guard_transports(client: _AnyClient, wrap: Callable[[Any], Any]) -> None:
    """Wrap every transport *client* can send through, mounts and proxies too.

    httpx2 builds its default and proxy transports inside the constructor and
    only reads proxy settings from the environment when no ``transport=`` is
    given, so they are wrapped once built rather than passed in.  Those are
    private attributes: if an httpx2 release drops them, fail here rather than
    build a client that silently sends no credentials.
    """
    missing = [a for a in ("_transport", "_mounts") if not hasattr(client, a)]
    if missing:
        raise RuntimeError(
            f"this httpx2 release has no {', '.join(missing)} on its clients; "
            "diagrid.identity.http cannot guard its transports"
        )
    client._transport = wrap(client._transport)
    client._mounts = {
        pattern: None if transport is None else wrap(transport)
        for pattern, transport in client._mounts.items()
    }


def AsyncClient(**kwargs: Any) -> httpx2.AsyncClient:
    """An ``httpx2.AsyncClient`` that carries the calling user's identity.

    Takes every ``httpx2.AsyncClient`` keyword argument; ``auth`` may only be
    a :class:`DiagridIdentityAuth`, such as a bound one for a client used from
    another thread.  The credentials are chosen in the client's transports, so
    after every request hook, however it was added.  A ``transport=`` or
    ``mounts=`` you pass is wrapped, not replaced.

    A function returning a plain ``httpx2.AsyncClient``, not a subclass.
    """
    auth = _identity_auth(kwargs.pop("auth", None))
    client = httpx2.AsyncClient(auth=auth, **kwargs)
    _guard_transports(client, lambda inner: _AsyncIdentityTransport(inner, auth))
    return client


def Client(**kwargs: Any) -> httpx2.Client:
    """A synchronous ``httpx2.Client`` that carries the calling user's identity.

    See :func:`AsyncClient`.
    """
    auth = _identity_auth(kwargs.pop("auth", None))
    client = httpx2.Client(auth=auth, **kwargs)
    _guard_transports(client, lambda inner: _IdentityTransport(inner, auth))
    return client
