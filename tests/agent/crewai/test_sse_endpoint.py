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
        (INVOKE_URL, "http://other:80/messages/", "http://other:80/messages/"),
        (f"{SIDECAR}/sse", ANNOUNCED, ANNOUNCED),
        (MCP_ROUTE_URL, "/v1.0/diagrid/mcp/srv/m/", "/v1.0/diagrid/mcp/srv/m/"),
    ],
)
def test_routed_endpoint(url, announced, expected):
    assert routed_endpoint(url, announced) == expected


@pytest.mark.parametrize("url", [MCP_ROUTE_URL, f"{MCP_ROUTE_URL}/sse"])
def test_an_endpoint_outside_the_mcp_route_is_unroutable(url):
    with pytest.raises(UnroutableEndpointError, match="service invocation"):
        routed_endpoint(url, ANNOUNCED)


class _Chunks(httpx2.AsyncByteStream):
    def __init__(self, chunks):
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def _received(url, chunks, content_type="text/event-stream; charset=utf-8"):
    guard = EndpointGuard(url)
    inner = _Chunks(chunks)
    response = httpx2.Response(
        200,
        headers={"content-type": content_type},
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


def test_an_unroutable_endpoint_ends_the_stream_and_raises():
    body, guard, _ = _received(MCP_ROUTE_URL, [ENDPOINT_EVENT + MESSAGE_EVENT])
    assert body == b""
    cause = RuntimeError("no endpoint")
    with pytest.raises(UnroutableEndpointError) as raised:
        guard.raise_for_error(cause)
    assert raised.value.__cause__ is cause


def test_raise_for_error_is_quiet_without_an_error():
    EndpointGuard(INVOKE_URL).raise_for_error(RuntimeError("other"))


def test_a_stream_past_the_search_limit_passes_unchanged():
    chunks = [b": " + b"x" * MAX_ENDPOINT_SEARCH_BYTES, b"\r\n\r\n" + ENDPOINT_EVENT]
    body, guard, _ = _received(INVOKE_URL, chunks)
    assert body == b"".join(chunks) and guard.error is None


def test_a_response_that_is_not_an_event_stream_is_untouched():
    body, _, _ = _received(INVOKE_URL, [ENDPOINT_EVENT], content_type="text/plain")
    assert body == ENDPOINT_EVENT
