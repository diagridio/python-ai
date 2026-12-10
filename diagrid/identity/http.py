# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Identity-aware HTTP clients for outbound on-behalf-of calls.

The sidecar mints an OBO token for whoever it identifies on the *inbound*
request.  An outbound call to the MCP proxy or a sub-agent is a separate,
stateless request, so the caller's token has to ride on it explicitly::

    from mcp.client.streamable_http import streamable_http_client

    from diagrid.identity.http import AsyncClient

    client = AsyncClient()

    async with streamable_http_client(MCP_URL, http_client=client) as (read, write, _):
        ...

Credentials come from :class:`diagrid.identity.auth.DiagridIdentityAuth`:
the workflow session inside a session activity, else the caller's token. They
are read at *send* time rather than baked in at construction, which is what
makes one long-lived client safe to share: concurrent requests each carry
their own caller's credential.

Credentials only go to the app's own sidecar, and a redirect away from the
origin first called drops them. Note that these header names are not ones log
scrubbers and tracing SDKs redact by default.

On mcp 1.x a type checker rejects ``http_client=``: it is annotated
``httpx.AsyncClient`` there, where 2.x uses ``httpx2``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional

import httpx2

from diagrid.identity.auth import (
    CREDENTIAL_HEADERS,
    DiagridIdentityAuth,
    _set_credentials,
)
from diagrid.identity.workflow import _current_workflow_session

logger = logging.getLogger(__name__)

_REQUEST_EVENT_HOOK = "request"

# httpx2 hands the same ``extensions`` dict to every redirect hop, so an
# origin stamped on the first hop survives to be compared against later ones.
_ORIGIN_EXTENSION = "diagrid_identity_origin"

_HTTP_DEFAULT_PORT = 80
_HTTPS_DEFAULT_PORT = 443

_EventHook = Callable[..., Any]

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
    _attach(request, None)


def _attach(request: httpx2.Request, sidecar_url: Optional[str]) -> None:
    if not _is_original_origin(request):
        _strip_credentials(request)
        logger.debug("identity withheld: %s is not the origin called", request.url)
        return
    _set_credentials(request, _current_workflow_session(), sidecar_url)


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

    def hook(request: httpx2.Request) -> None:
        _attach(request, sidecar_url)

    async def hook_async(request: httpx2.Request) -> None:
        _attach(request, sidecar_url)

    return hook_async if asynchronous else hook


def _strip_off_origin(request: httpx2.Request) -> None:
    """Per-hop hook: httpx2 runs auth once and copies its headers onto every
    redirect hop, so drop the credentials on a hop that leaves the origin."""
    if not _is_original_origin(request):
        _strip_credentials(request)


async def _strip_off_origin_async(request: httpx2.Request) -> None:
    _strip_off_origin(request)


def _strip_credentials(request: httpx2.Request) -> None:
    for name in CREDENTIAL_HEADERS:
        request.headers.pop(name, None)


def _identity_auth(auth: Any) -> DiagridIdentityAuth:
    """Refuse any other ``auth``: it would silently replace the identity."""
    if auth is not None and not isinstance(auth, DiagridIdentityAuth):
        raise TypeError("auth must be a DiagridIdentityAuth")
    return auth or DiagridIdentityAuth()


def AsyncClient(**kwargs: Any) -> httpx2.AsyncClient:
    """An ``httpx2.AsyncClient`` that carries the calling user's identity.

    Takes every ``httpx2.AsyncClient`` keyword argument; ``auth`` may only be
    a :class:`DiagridIdentityAuth`, such as a bound one for a client used from
    another thread.  Caller-supplied ``event_hooks`` are kept.

    A function returning a plain ``httpx2.AsyncClient``, not a subclass.
    """
    return httpx2.AsyncClient(
        auth=_identity_auth(kwargs.pop("auth", None)),
        event_hooks=_with_identity_hook(
            kwargs.pop("event_hooks", None), _strip_off_origin_async
        ),
        **kwargs,
    )


def Client(**kwargs: Any) -> httpx2.Client:
    """A synchronous ``httpx2.Client`` that carries the calling user's identity.

    See :func:`AsyncClient`.
    """
    return httpx2.Client(
        auth=_identity_auth(kwargs.pop("auth", None)),
        event_hooks=_with_identity_hook(
            kwargs.pop("event_hooks", None), _strip_off_origin
        ),
        **kwargs,
    )


def _is_original_origin(request: httpx2.Request) -> bool:
    """Whether *request* still addresses the origin the caller asked for.

    The hook reruns on every redirect hop, and httpx2 strips only
    ``Authorization`` when a hop leaves the origin — so without this a
    redirect from the sidecar would hand the credential to whatever host it
    names.  Mirrors httpx2's own rule, allowing only a same-host upgrade from
    HTTP on port 80 to HTTPS on port 443.
    """
    origin = request.url.origin
    original = request.extensions.get(_ORIGIN_EXTENSION)
    if original is None:
        request.extensions[_ORIGIN_EXTENSION] = origin
        return True
    return origin == original or (
        origin.host == original.host
        and original.scheme == "http"
        and original.port == _HTTP_DEFAULT_PORT
        and origin.scheme == "https"
        and origin.port == _HTTPS_DEFAULT_PORT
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
