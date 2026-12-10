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

Credentials go only to the sidecar's origin (``sidecar_url``, else the one
:mod:`diagrid.identity.auth` reads from the Dapr environment), and only
while a request stays on the origin first called: they are chosen again on
every redirect hop, after the caller's own request hooks.  Withholding one
logs a warning, once per process, and a debug line every time.  On a client you cannot replace, install
:func:`identity_hook` instead::

    httpx2.Client(event_hooks={"request": [identity_hook(sidecar_url=SIDECAR_URL)]})

These header names are not ones log scrubbers and tracing SDKs redact by
default.

On mcp 1.x a type checker rejects ``http_client=``: it is annotated
``httpx.AsyncClient`` there, where 2.x uses ``httpx2``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional

import httpx2

from diagrid.identity.auth import _AUTH_EXTENSION, DiagridIdentityAuth

_REQUEST_EVENT_HOOK = "request"

_EventHook = Callable[..., Any]
_ChooseAuth = Callable[[httpx2.Request], DiagridIdentityAuth]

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
    current context does not hold, whatever set it.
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
    return _hook(lambda _request: auth, asynchronous)


def _auth_that_ran(default: DiagridIdentityAuth) -> _ChooseAuth:
    """The :class:`DiagridIdentityAuth` httpx2 ran for a request, else *default*.

    A per-request ``auth=`` or a later ``client.auth`` replaces the one the
    factory captured, and a bound session in it must still be the one sent.
    """

    def choose(request: httpx2.Request) -> DiagridIdentityAuth:
        ran = request.extensions.get(_AUTH_EXTENSION)
        return ran if isinstance(ran, DiagridIdentityAuth) else default

    return choose


def _hook(choose: _ChooseAuth, asynchronous: bool) -> _EventHook:
    """A request hook choosing credentials again on every hop.

    The factories put it after the caller's own hooks, so the credentials
    match the request as it is finally sent, wherever those hooks pointed it.
    """

    def hook(request: httpx2.Request) -> None:
        choose(request)._apply(request)

    if not asynchronous:
        return hook

    async def hook_async(request: httpx2.Request) -> None:
        hook(request)

    return hook_async


def _identity_auth(auth: Any) -> DiagridIdentityAuth:
    """Refuse any other ``auth``: it would silently replace the identity."""
    if auth is not None and not isinstance(auth, DiagridIdentityAuth):
        raise TypeError("auth must be a DiagridIdentityAuth")
    return auth or DiagridIdentityAuth()


def AsyncClient(**kwargs: Any) -> httpx2.AsyncClient:
    """An ``httpx2.AsyncClient`` that carries the calling user's identity.

    Takes every ``httpx2.AsyncClient`` keyword argument; ``auth`` may only be
    a :class:`DiagridIdentityAuth`, such as a bound one for a client used from
    another thread.  Caller-supplied ``event_hooks`` are kept, and the
    credentials are chosen after them.  A request hook appended to
    ``client.event_hooks`` later runs after that choice, so whatever it does
    to the request is sent as it stands; pass hooks here instead.

    A function returning a plain ``httpx2.AsyncClient``, not a subclass.
    """
    auth = _identity_auth(kwargs.pop("auth", None))
    return httpx2.AsyncClient(
        auth=auth,
        event_hooks=_with_identity_hook(
            kwargs.pop("event_hooks", None),
            _hook(_auth_that_ran(auth), asynchronous=True),
        ),
        **kwargs,
    )


def Client(**kwargs: Any) -> httpx2.Client:
    """A synchronous ``httpx2.Client`` that carries the calling user's identity.

    See :func:`AsyncClient`.
    """
    auth = _identity_auth(kwargs.pop("auth", None))
    return httpx2.Client(
        auth=auth,
        event_hooks=_with_identity_hook(
            kwargs.pop("event_hooks", None),
            _hook(_auth_that_ran(auth), asynchronous=False),
        ),
        **kwargs,
    )


def _with_identity_hook(
    event_hooks: Optional[Mapping[str, List[_EventHook]]], hook: _EventHook
) -> Dict[str, List[_EventHook]]:
    """Return a copy of *event_hooks* with *hook* appended to the request hooks.

    Copied so a mapping the caller reuses across clients is neither mutated
    nor left accumulating one hook per client.
    """
    merged = {name: list(hooks) for name, hooks in (event_hooks or {}).items()}
    merged[_REQUEST_EVENT_HOOK] = [*merged.get(_REQUEST_EVENT_HOOK, []), hook]
    return merged
