# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Keep an SSE server's message endpoint on the sidecar route it was reached by.

An SSE server announces where to post messages in an ``endpoint`` event, as a
path on its own root: a stock FastMCP server says ``/messages/?session_id=…``.
mcp's ``sse_client`` resolves that against the URL it connected to, so behind
the sidecar the posts go to the sidecar's root, which routes nowhere, and
mcp logs and drops the error, leaving every call to time out.

:class:`EndpointGuard` reads that event off the response stream before mcp
does.  Behind service invocation, ``/v1.0/invoke/<app>/method/…``, the app
sees the path after the route, so a path outside the route is put back under
it.  Behind the sidecar's MCP route, ``/v1.0/diagrid/mcp/<name>/…``, the
server's base path is not known here, so such an endpoint cannot be reached:
the stream ends and :meth:`EndpointGuard.raise_for_error` raises
:class:`UnroutableEndpointError` instead of a timeout.  An endpoint on
another origin or already under the route, and any endpoint of a URL on
neither route, such as one sent with a ``dapr-app-id`` header, is left as
the server named it.
"""

from __future__ import annotations

import re
from typing import AsyncIterator, Optional
from urllib.parse import urljoin, urlsplit

import httpx2

__all__ = ["EndpointGuard", "UnroutableEndpointError"]

_INVOKE_ROUTE = re.compile(r"^/v1\.0/invoke/[^/]+/method(?=/)")
_MCP_ROUTE = re.compile(r"^/v1\.0/diagrid/mcp/[^/]+(?=/|$)")
_EVENT_STREAM = "text/event-stream"
_ENDPOINT_EVENT = "endpoint"
# A line ends in CRLF, CR or LF; a blank line ends an event.
_EOL = rb"(?:\r\n|\r(?!\n)|\n)"
_EVENT_END = re.compile(_EOL + _EOL)
_LINE_END = re.compile(_EOL.decode())
# How much of the stream is held back looking for the endpoint event.
MAX_ENDPOINT_SEARCH_BYTES = 64 * 1024


class UnroutableEndpointError(ValueError):
    """The server announced a message endpoint the sidecar cannot route."""


def routed_endpoint(url: str, announced: str) -> str:
    """*announced*, moved under the sidecar route *url* was reached by.

    Raises :class:`UnroutableEndpointError` when *url* is on the sidecar's
    MCP route and *announced* falls outside it.
    """
    target = urlsplit(urljoin(url, announced))
    source = urlsplit(url)
    if (target.scheme, target.netloc) != (source.scheme, source.netloc):
        return announced
    invoke = _INVOKE_ROUTE.match(source.path)
    if invoke:
        prefix = invoke.group(0)
        if target.path.startswith(prefix + "/"):
            return announced
        query = f"?{target.query}" if target.query else ""
        return f"{prefix}{target.path}{query}"
    mcp_route = _MCP_ROUTE.match(source.path)
    if mcp_route and not target.path.startswith(mcp_route.group(0) + "/"):
        raise UnroutableEndpointError(
            f"the SSE server behind {mcp_route.group(0)} names its message "
            f"endpoint {target.path}, outside that route, so the sidecar cannot "
            "route its messages; reach it with service invocation, "
            "/v1.0/invoke/<app-id>/method/<path>, instead"
        )
    return announced


def _endpoint_data(event: bytes) -> Optional[str]:
    """The data of *event* if it is an ``endpoint`` event, else ``None``."""
    name = ""
    data: list[str] = []
    for line in _LINE_END.split(event.decode("utf-8", "replace")):
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    return "\n".join(data) if name == _ENDPOINT_EVENT else None


def _endpoint_event(data: str) -> bytes:
    return f"event: {_ENDPOINT_EVENT}\r\ndata: {data}\r\n\r\n".encode()


class _EndpointStream(httpx2.AsyncByteStream):
    """Passes an SSE stream through, with its first endpoint event routed."""

    def __init__(
        self, inner: httpx2.AsyncByteStream, url: str, guard: EndpointGuard
    ) -> None:
        self._inner = inner
        self._url = url
        self._guard = guard

    async def __aiter__(self) -> AsyncIterator[bytes]:
        held = b""
        searching = True
        async for chunk in self._inner:
            if not searching:
                yield chunk
                continue
            held += chunk
            while searching:
                # A trailing CR may be the first half of a CRLF.
                end = _EVENT_END.search(held, 0, len(held) - held.endswith(b"\r"))
                if end is None:
                    break
                event, held = held[: end.end()], held[end.end() :]
                announced = _endpoint_data(event)
                if announced is None:
                    yield event
                    continue
                searching = False
                try:
                    routed = routed_endpoint(self._url, announced)
                except UnroutableEndpointError as e:
                    self._guard.error = e
                    return
                yield event if routed == announced else _endpoint_event(routed)
            if searching and len(held) > MAX_ENDPOINT_SEARCH_BYTES:
                searching = False
            if not searching and held:
                yield held
                held = b""
        if held:
            yield held

    async def aclose(self) -> None:
        await self._inner.aclose()


class EndpointGuard:
    """Routes the endpoint event of each SSE stream a client receives.

    Install :meth:`hook` as the client's response hook, for a client that
    connects to *url*.  When the endpoint cannot be routed, mcp sees the
    stream end before any endpoint, and :meth:`raise_for_error` raises why.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        self.error: Optional[UnroutableEndpointError] = None

    async def hook(self, response: httpx2.Response) -> None:
        """An httpx2 response hook wrapping an SSE response's stream."""
        content_type = response.headers.get("content-type", "")
        if response.request.method != "GET" or not content_type.startswith(
            _EVENT_STREAM
        ):
            return
        if isinstance(response.stream, httpx2.AsyncByteStream):
            response.stream = _EndpointStream(response.stream, self._url, self)

    def raise_for_error(self, cause: BaseException) -> None:
        """Raise the endpoint error behind *cause*, if there was one."""
        if self.error is not None:
            raise self.error from cause
