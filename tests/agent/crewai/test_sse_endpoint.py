# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for keeping an SSE message endpoint on the sidecar route."""

import asyncio

import httpx2
import pytest

from diagrid.agent.crewai.sse_endpoint import (
    MAX_ENDPOINT_SEARCH_BYTES,
    EndpointGuard,
    UnroutableEndpointError,
    routed_endpoint,
)

SIDECAR = "http://127.0.0.1:3500"
INVOKE_URL = f"{SIDECAR}/v1.0/invoke/mcp/method/sse"
MCP_ROUTE_URL = f"{SIDECAR}/v1.0/diagrid/mcp/srv"
ANNOUNCED = "/messages/?session_id=abc"
ROUTED = "/v1.0/invoke/mcp/method/messages/?session_id=abc"
ENDPOINT_EVENT = f"event: endpoint\r\ndata: {ANNOUNCED}\r\n\r\n".encode()
ROUTED_EVENT = f"event: endpoint\r\ndata: {ROUTED}\r\n\r\n".encode()
MESSAGE_EVENT = b'event: message\r\ndata: {"jsonrpc": "2.0"}\r\n\r\n'


@pytest.mark.parametrize(
    ("url", "announced", "expected"),
    [
        (INVOKE_URL, ANNOUNCED, ROUTED),
        (INVOKE_URL, "/messages/", "/v1.0/invoke/mcp/method/messages/"),
        (
            f"{SIDECAR}/v1.0/invoke/mcp/method/a/sse",
            "/a/m/",
            "/v1.0/invoke/mcp/method/a/m/",
        ),
        # Already under the route, relative to it, or elsewhere: left alone.
        (INVOKE_URL, ROUTED, ROUTED),
        (INVOKE_URL, "messages/?session_id=abc", "messages/?session_id=abc"),
        (f"{SIDECAR}/sse", ANNOUNCED, ANNOUNCED),
        (MCP_ROUTE_URL, "/v1.0/diagrid/mcp/srv/m/", "/v1.0/diagrid/mcp/srv/m/"),
        # Dot segments are resolved before the route is checked.
        (INVOKE_URL, "/a/../messages/", "/v1.0/invoke/mcp/method/messages/"),
        (
            INVOKE_URL,
            "/v1.0/invoke/mcp/method/../x",
            "/v1.0/invoke/mcp/method/v1.0/invoke/mcp/x",
        ),
        # A query-only endpoint resolves to the URL itself, under the route.
        (INVOKE_URL, "?session_id=abc", "?session_id=abc"),
        (MCP_ROUTE_URL + "/sse", "?session_id=abc", "?session_id=abc"),
        # An absolute URL on the same origin is moved like a path.
        (INVOKE_URL, f"{SIDECAR}{ANNOUNCED}", ROUTED),
    ],
)
def test_routed_endpoint(url, announced, expected):
    assert routed_endpoint(url, announced) == expected


@pytest.mark.parametrize("url", [MCP_ROUTE_URL, f"{MCP_ROUTE_URL}/sse"])
def test_an_endpoint_outside_the_mcp_route_is_unroutable(url):
    with pytest.raises(UnroutableEndpointError, match="service invocation"):
        routed_endpoint(url, ANNOUNCED)


@pytest.mark.parametrize("url", [INVOKE_URL, MCP_ROUTE_URL, f"{SIDECAR}/sse"])
@pytest.mark.parametrize(
    "announced",
    [
        "http://other:80/messages/",
        "//other/messages/",
        "http://user@127.0.0.1:3500/messages/",
    ],
)
def test_an_endpoint_on_another_origin_is_unroutable(url, announced):
    with pytest.raises(UnroutableEndpointError, match="another origin"):
        routed_endpoint(url, announced)


@pytest.mark.parametrize("url", [INVOKE_URL, MCP_ROUTE_URL])
@pytest.mark.parametrize(
    "path",
    [
        "/v1.0/invoke/mcp/method/%2e%2e/%2E%2E/other/method/m",
        "/v1.0/diagrid/mcp/srv/..%2f..%2fother",
        "/messages%5c..",
        "/messages\\..",
    ],
)
def test_an_encoded_separator_on_a_route_is_unroutable(url, path):
    with pytest.raises(UnroutableEndpointError, match="encoded"):
        routed_endpoint(url, path)


def test_dot_segments_stay_under_the_invoked_app():
    announced = "/v1.0/invoke/mcp/method/../../other/method/m"
    routed = routed_endpoint(INVOKE_URL, announced)
    assert routed == "/v1.0/invoke/mcp/method/v1.0/invoke/other/method/m"


class _Chunks(httpx2.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def _received(
    url, chunks, content_type="text/event-stream; charset=utf-8", headers=None
):
    guard = EndpointGuard(url)
    inner = _Chunks(chunks)
    response = httpx2.Response(
        200,
        headers={"content-type": content_type, **(headers or {})},
        stream=inner,
        request=httpx2.Request("GET", url),
    )

    async def read():
        await guard.hook(response)
        body = b"".join([chunk async for chunk in response.aiter_raw()])
        await response.aclose()
        return body

    return asyncio.run(read()), guard, inner


def _split_everywhere(data):
    return [data[i : i + 1] for i in range(len(data))]


@pytest.mark.parametrize(
    "split", [lambda d: [d], _split_everywhere], ids=["whole", "bytewise"]
)
def test_the_endpoint_event_is_routed_and_the_rest_passes(split):
    data = b": ping\r\n\r\n" + ENDPOINT_EVENT + MESSAGE_EVENT
    body, guard, inner = _received(INVOKE_URL, split(data))
    assert body == b": ping\r\n\r\n" + ROUTED_EVENT + MESSAGE_EVENT
    assert guard.error is None
    assert inner.closed


@pytest.mark.parametrize("eol", [b"\n", b"\r"])
def test_any_line_ending_ends_the_event(eol):
    endpoint = eol.join([b"event: endpoint", f"data: {ANNOUNCED}".encode(), b"", b""])
    body, _, _ = _received(INVOKE_URL, _split_everywhere(endpoint + MESSAGE_EVENT))
    assert body == ROUTED_EVENT + MESSAGE_EVENT


def test_a_sibling_of_the_mcp_route_is_outside_it():
    with pytest.raises(UnroutableEndpointError):
        routed_endpoint(MCP_ROUTE_URL, "/v1.0/diagrid/mcp/srv2/m/")


def test_an_unroutable_endpoint_mid_stream_stops_after_earlier_events():
    data = b": ping\r\n\r\n" + ENDPOINT_EVENT + MESSAGE_EVENT
    body, guard, inner = _received(MCP_ROUTE_URL, _split_everywhere(data))
    assert body == b": ping\r\n\r\n"
    assert isinstance(guard.error, UnroutableEndpointError)
    assert inner.closed


def test_an_unroutable_endpoint_ends_the_stream_and_raises():
    body, guard, _ = _received(MCP_ROUTE_URL, [ENDPOINT_EVENT + MESSAGE_EVENT])
    assert body == b""
    cause = RuntimeError("no endpoint")
    with pytest.raises(UnroutableEndpointError) as raised:
        guard.raise_for_error(cause)
    assert raised.value.__cause__ is cause


def test_raise_for_error_is_quiet_without_an_error():
    EndpointGuard(INVOKE_URL).raise_for_error(RuntimeError("other"))


_PAST_THE_LIMIT = [
    b": " + b"x" * MAX_ENDPOINT_SEARCH_BYTES,
    b"\r\n\r\n" + ENDPOINT_EVENT,
]


def test_a_stream_off_the_routes_past_the_search_limit_passes_unchanged():
    body, guard, _ = _received(f"{SIDECAR}/sse", _PAST_THE_LIMIT)
    assert body == b"".join(_PAST_THE_LIMIT) and guard.error is None


@pytest.mark.parametrize("url", [INVOKE_URL, MCP_ROUTE_URL])
def test_a_stream_on_a_route_past_the_search_limit_ends_and_raises(url):
    body, guard, _ = _received(url, _PAST_THE_LIMIT)
    assert body == b""
    assert guard.error is not None and "no message endpoint" in str(guard.error)


def test_a_compressed_stream_on_a_route_ends_and_raises():
    body, guard, inner = _received(
        INVOKE_URL, [ENDPOINT_EVENT], headers={"content-encoding": "gzip"}
    )
    assert body == b"" and inner.closed
    assert guard.error is not None and "content-encoding gzip" in str(guard.error)


def test_a_compressed_stream_off_the_routes_is_untouched():
    url = f"{SIDECAR}/sse"
    body, guard, _ = _received(url, [b"\x1f\x8b"], headers={"content-encoding": "gzip"})
    assert body == b"\x1f\x8b" and guard.error is None


def test_a_response_that_is_not_an_event_stream_is_untouched():
    body, _, _ = _received(INVOKE_URL, [ENDPOINT_EVENT], content_type="text/plain")
    assert body == ENDPOINT_EVENT
