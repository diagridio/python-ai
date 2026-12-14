import asyncio
from unittest.mock import MagicMock

import httpx2
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from diagrid.identity import OAuthConfig
from diagrid.identity.asgi import OAuthMiddleware

from diagrid.identity.auth import SESSION_HEADER, DiagridIdentityAuth
from diagrid.identity.http import (
    AsyncClient,
    Client,
    _IdentityTransport,
    attach_identity_headers,
    attach_identity_headers_async,
    identity_hook,
)
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    clear_current_token,
    set_current_token,
)
from diagrid.identity.workflow import WorkflowSession, _current_session

BASE_URL = "http://mcp.invalid"
BARRIER_TIMEOUT = 10


@pytest.fixture(autouse=True)
def clear_token():
    clear_current_token()
    yield
    clear_current_token()


@pytest.fixture(autouse=True)
def sidecar_at_base_url(monkeypatch):
    """Credentials only go to the sidecar, so name the test origin as it."""
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", BASE_URL)


def _recording_transport(seen):
    """MockTransport recording the identity header of every request by path."""

    def handler(request):
        seen[request.url.path] = request.headers.get(USER_TOKEN_HEADER)
        return httpx2.Response(200)

    return httpx2.MockTransport(handler)


class TestSyncClient:
    def test_attaches_current_token(self):
        seen = {}
        set_current_token("tok-sync")
        with Client(transport=_recording_transport(seen), base_url=BASE_URL) as client:
            client.get("/call")

        assert seen == {"/call": "Bearer tok-sync"}

    def test_omits_header_without_user_context(self):
        seen = {}
        with Client(transport=_recording_transport(seen), base_url=BASE_URL) as client:
            client.get("/call")

        assert seen == {"/call": None}

    def test_client_kwargs_are_forwarded(self):
        with Client(base_url=BASE_URL, timeout=1.5, follow_redirects=True) as client:
            assert str(client.base_url) == BASE_URL
            assert client.timeout.read == 1.5
            assert client.follow_redirects is True

    def test_is_a_plain_httpx2_client_not_a_subclass(self):
        """A factory, so the client passes anywhere ``httpx2.Client`` is expected."""
        with Client(base_url=BASE_URL) as client:
            assert type(client) is httpx2.Client


class TestAsyncClient:
    def test_attaches_current_token(self):
        seen = {}

        async def body():
            async with AsyncClient(
                transport=_recording_transport(seen), base_url=BASE_URL
            ) as client:
                await client.get("/call")

        set_current_token("tok-async")
        asyncio.run(body())

        assert seen == {"/call": "Bearer tok-async"}

    def test_token_is_read_at_send_time_not_at_construction(self):
        seen = {}
        client = AsyncClient(transport=_recording_transport(seen), base_url=BASE_URL)

        async def body():
            async with client:
                await client.get("/call")

        set_current_token("set-after-construction")
        asyncio.run(body())

        assert seen == {"/call": "Bearer set-after-construction"}

    def test_omits_header_without_user_context(self):
        seen = {}

        async def body():
            async with AsyncClient(
                transport=_recording_transport(seen), base_url=BASE_URL
            ) as client:
                await client.get("/call")

        asyncio.run(body())

        assert seen == {"/call": None}

    def test_client_kwargs_are_forwarded(self):
        async def body():
            async with AsyncClient(
                base_url=BASE_URL, timeout=1.5, follow_redirects=True
            ) as client:
                assert str(client.base_url) == BASE_URL
                assert client.timeout.read == 1.5
                assert client.follow_redirects is True

        asyncio.run(body())

    def test_is_a_plain_httpx2_client_not_a_subclass(self):
        """A factory, so the client passes anywhere ``httpx2.AsyncClient`` is
        expected."""

        async def body():
            async with AsyncClient(base_url=BASE_URL) as client:
                assert type(client) is httpx2.AsyncClient

        asyncio.run(body())


class TestMcpCallPatterns:
    """The MCP SDK drives a supplied client through send() and stream()."""

    def test_build_request_then_send(self):
        seen = {}
        set_current_token("tok-send")
        with Client(transport=_recording_transport(seen), base_url=BASE_URL) as client:
            client.send(client.build_request("POST", "/call"))

        assert seen == {"/call": "Bearer tok-send"}

    def test_stream(self):
        seen = {}
        set_current_token("tok-stream")
        with Client(transport=_recording_transport(seen), base_url=BASE_URL) as client:
            with client.stream("GET", "/call") as response:
                response.read()

        assert seen == {"/call": "Bearer tok-stream"}

    def test_async_stream(self):
        seen = {}

        async def body():
            async with AsyncClient(
                transport=_recording_transport(seen), base_url=BASE_URL
            ) as client:
                async with client.stream("GET", "/call") as response:
                    await response.aread()

        set_current_token("tok-astream")
        asyncio.run(body())

        assert seen == {"/call": "Bearer tok-astream"}


def test_one_client_carries_each_callers_own_token_concurrently():
    """Two in-flight requests through one client must not cross identities.

    The barrier is what makes this meaningful: without it the requests could
    serialise and the test would pass against a constructor-headers client
    that sends one token to every caller.
    """
    seen = {}
    both_in_flight = asyncio.Barrier(2)

    async def handler(request):
        seen[request.url.path] = request.headers.get(USER_TOKEN_HEADER)
        await both_in_flight.wait()
        return httpx2.Response(200)

    client = AsyncClient(transport=httpx2.MockTransport(handler), base_url=BASE_URL)

    async def call_as(user):
        set_current_token(f"tok-{user}")
        await client.get(f"/{user}")

    async def body():
        async with client:
            await asyncio.gather(call_as("alice"), call_as("bob"))

    # Bounded so a regression stops the run rather than hanging on the barrier.
    asyncio.run(asyncio.wait_for(body(), timeout=BARRIER_TIMEOUT))

    assert seen == {"/alice": "Bearer tok-alice", "/bob": "Bearer tok-bob"}


def test_stale_header_is_stripped_when_context_has_no_token():
    seen = {}

    async def body():
        async with AsyncClient(
            transport=_recording_transport(seen),
            base_url=BASE_URL,
            headers={USER_TOKEN_HEADER: "Bearer leftover"},
        ) as client:
            await client.get("/call")

    asyncio.run(body())

    assert seen == {"/call": None}


def test_identity_header_overrides_a_per_request_header():
    seen = {}

    async def body():
        async with AsyncClient(
            transport=_recording_transport(seen), base_url=BASE_URL
        ) as client:
            await client.get("/call", headers={USER_TOKEN_HEADER: "Bearer spoofed"})

    set_current_token("real")
    asyncio.run(body())

    assert seen == {"/call": "Bearer real"}


class TestRedirects:
    """Credentials are chosen on every hop, so a redirect cannot carry them off."""

    @staticmethod
    def _redirecting_transport(seen, location):
        def handler(request):
            seen.append((request.url.origin, request.headers.get(USER_TOKEN_HEADER)))
            if len(seen) == 1:
                return httpx2.Response(307, headers={"Location": location})
            return httpx2.Response(200)

        return httpx2.MockTransport(handler)

    @pytest.mark.parametrize(
        ("called", "location", "forwarded"),
        [
            ("https://mcp.invalid/call", "https://mcp.invalid/call/", True),
            ("http://mcp.invalid/call", "https://mcp.invalid/call", False),
            ("https://mcp.invalid/call", "https://evil.example/steal", False),
            ("https://mcp.invalid/call", "https://mcp.invalid:9999/steal", False),
            ("http://mcp.invalid:8080/call", "https://mcp.invalid:9999/steal", False),
            ("https://mcp.invalid/call", "http://mcp.invalid/call", False),
            ("https://mcp.invalid/call", "https://sub.mcp.invalid/call", False),
        ],
        ids=[
            "same-origin",
            "https-upgrade",
            "different-host",
            "different-port",
            "upgrade-to-different-port",
            "downgrade-to-http",
            "subdomain",
        ],
    )
    def test_token_travels_only_to_the_origin_called(
        self, called, location, forwarded, monkeypatch
    ):
        monkeypatch.setenv("DAPR_HTTP_ENDPOINT", called)
        seen = []
        set_current_token("secret-obo")
        with Client(
            transport=self._redirecting_transport(seen, location),
            follow_redirects=True,
        ) as client:
            client.get(called)

        assert [origin for origin, _ in seen] == [
            httpx2.URL(called).origin,
            httpx2.URL(location).origin,
        ]
        assert [header for _, header in seen] == [
            "Bearer secret-obo",
            "Bearer secret-obo" if forwarded else None,
        ]

    def test_a_redirect_into_the_sidecar_carries_nothing(self):
        seen = []
        set_current_token("secret-obo")
        with Client(
            transport=self._redirecting_transport(seen, BASE_URL + "/call"),
            follow_redirects=True,
        ) as client:
            client.get("http://other.invalid/start")

        assert [header for _, header in seen] == [None, None]

    def test_async_client_drops_the_token_on_a_redirect_off_origin(self, monkeypatch):
        monkeypatch.setenv("DAPR_HTTP_ENDPOINT", "https://mcp.invalid")
        seen = []

        async def body():
            async with AsyncClient(
                transport=self._redirecting_transport(
                    seen, "https://evil.example/steal"
                ),
                follow_redirects=True,
            ) as client:
                await client.get("https://mcp.invalid/call")

        set_current_token("secret-obo")
        asyncio.run(body())

        assert [origin for origin, _ in seen] == [
            httpx2.URL("https://mcp.invalid/call").origin,
            httpx2.URL("https://evil.example/steal").origin,
        ]
        assert [header for _, header in seen] == ["Bearer secret-obo", None]


class TestEventHookMerging:
    def test_caller_request_hooks_are_preserved_and_not_mutated(self):
        seen = {}
        called = []

        async def caller_hook(request):
            called.append(request.url.path)

        hooks = {"request": [caller_hook]}

        async def body():
            async with AsyncClient(
                transport=_recording_transport(seen),
                base_url=BASE_URL,
                event_hooks=hooks,
            ) as client:
                await client.get("/call")

        set_current_token("tok")
        asyncio.run(body())

        assert called == ["/call"]
        assert seen == {"/call": "Bearer tok"}
        assert hooks == {"request": [caller_hook]}

    def test_the_factories_add_no_hooks_of_their_own(self):
        hooks = {"request": []}

        first = Client(event_hooks=hooks, base_url=BASE_URL)
        second = Client(event_hooks=hooks, base_url=BASE_URL)

        assert first.event_hooks["request"] == []
        assert second.event_hooks["request"] == []
        assert hooks == {"request": []}

    def test_caller_response_hooks_are_preserved(self):
        statuses = []

        async def on_response(response):
            statuses.append(response.status_code)

        async def body():
            async with AsyncClient(
                transport=_recording_transport({}),
                base_url=BASE_URL,
                event_hooks={"response": [on_response]},
            ) as client:
                await client.get("/call")

        asyncio.run(body())

        assert statuses == [200]


class TestCredentialsChosenAfterCallerHooks:
    """A hook passed at construction cannot steer the credentials."""

    @staticmethod
    def _send(asynchronous, hook, auth=None):
        seen = []

        def handler(request):
            headers = request.headers
            seen.append(
                (
                    request.url.host,
                    headers.get(USER_TOKEN_HEADER),
                    headers.get(SESSION_HEADER),
                )
            )
            return httpx2.Response(200)

        kwargs = dict(transport=httpx2.MockTransport(handler), base_url=BASE_URL)
        if not asynchronous:
            with Client(auth=auth, event_hooks={"request": [hook]}, **kwargs) as c:
                c.get("/call")
            return seen

        async def hook_async(request):
            hook(request)

        async def body():
            hooks = {"request": [hook_async]}
            async with AsyncClient(auth=auth, event_hooks=hooks, **kwargs) as c:
                await c.get("/call")

        asyncio.run(body())
        return seen

    @pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
    def test_a_hook_routing_away_from_the_sidecar_drops_them(self, asynchronous):
        def reroute(request):
            request.url = httpx2.URL("http://other.invalid/call")

        set_current_token("tok")
        assert self._send(asynchronous, reroute) == [("other.invalid", None, None)]

    @pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize("bound", [False, True], ids=["context", "bound"])
    def test_a_hook_adding_a_token_beside_a_session_is_overridden(
        self, asynchronous, bound
    ):
        session = WorkflowSession("grant", "exec")

        def add_token(request):
            request.headers[USER_TOKEN_HEADER] = "Bearer injected"

        set_current_token("tok")
        reset = _current_session.set(None if bound else session)
        try:
            auth = DiagridIdentityAuth(session) if bound else None
            seen = self._send(asynchronous, add_token, auth)
        finally:
            _current_session.reset(reset)
        assert seen == [("mcp.invalid", None, "grant")]


def _reroute(request):
    request.url = httpx2.URL("http://other.invalid/call")


async def _reroute_async(request):
    _reroute(request)


def _host_and_token_transport(seen):
    def handler(request):
        seen.append((request.url.host, request.headers.get(USER_TOKEN_HEADER)))
        return httpx2.Response(200)

    return httpx2.MockTransport(handler)


class TestCredentialsChosenAtSend:
    """The credentials are chosen as the request leaves, after every hook."""

    @pytest.mark.parametrize("replace", [False, True], ids=["appended", "replaced"])
    def test_a_hook_added_after_construction_cannot_reroute_them_sync(self, replace):
        seen = []
        set_current_token("tok")
        with Client(
            transport=_host_and_token_transport(seen), base_url=BASE_URL
        ) as client:
            if replace:
                client.event_hooks = {"request": [_reroute]}
            else:
                client.event_hooks["request"].append(_reroute)
            client.get("/call")

        assert seen == [("other.invalid", None)]

    @pytest.mark.parametrize("replace", [False, True], ids=["appended", "replaced"])
    def test_a_hook_added_after_construction_cannot_reroute_them_async(self, replace):
        seen = []

        async def body():
            async with AsyncClient(
                transport=_host_and_token_transport(seen), base_url=BASE_URL
            ) as client:
                if replace:
                    client.event_hooks = {"request": [_reroute_async]}
                else:
                    client.event_hooks["request"].append(_reroute_async)
                await client.get("/call")

        set_current_token("tok")
        asyncio.run(body())

        assert seen == [("other.invalid", None)]

    def test_a_hook_added_after_construction_cannot_add_a_token(self):
        seen = []

        def add_token(request):
            request.headers[USER_TOKEN_HEADER] = "Bearer injected"

        reset = _current_session.set(WorkflowSession("grant", "exec"))
        try:
            with Client(
                transport=_host_and_token_transport(seen), base_url=BASE_URL
            ) as client:
                client.event_hooks["request"].append(add_token)
                client.get("/call")
        finally:
            _current_session.reset(reset)

        assert seen == [("mcp.invalid", None)]

    def test_a_mounted_transport_is_guarded_too(self):
        sidecar, other = [], []
        set_current_token("tok")
        with Client(
            transport=_host_and_token_transport([]),
            mounts={
                "http://other.invalid": _host_and_token_transport(other),
                BASE_URL: _host_and_token_transport(sidecar),
            },
            base_url=BASE_URL,
        ) as client:
            client.get("/call")
            client.event_hooks["request"].append(_reroute)
            client.get("/call")

        assert sidecar == [("mcp.invalid", "Bearer tok")]
        assert other == [("other.invalid", None)]

    def test_an_async_mounted_transport_is_guarded_too(self):
        other = []

        async def body():
            async with AsyncClient(
                mounts={"http://other.invalid": _host_and_token_transport(other)},
                base_url=BASE_URL,
            ) as client:
                client.event_hooks["request"].append(_reroute_async)
                await client.get("/call")

        set_current_token("tok")
        asyncio.run(body())

        assert other == [("other.invalid", None)]

    def test_a_proxy_transport_is_wrapped_too(self):
        with Client(proxy="http://proxy.invalid:8080") as client:
            proxies = [t for t in client._mounts.values() if t is not None]
            assert proxies
            assert all(isinstance(t, _IdentityTransport) for t in proxies)
            assert isinstance(client._transport, _IdentityTransport)

    def test_a_client_without_the_private_transports_fails_loudly(self, monkeypatch):
        class Renamed:
            def __init__(self, **kwargs):
                pass

        monkeypatch.setattr(httpx2, "Client", Renamed)
        with pytest.raises(RuntimeError, match="_transport, _mounts"):
            Client()

    def test_the_callers_transport_is_wrapped_and_closed_not_replaced(self):
        closed = []

        class Recording(httpx2.MockTransport):
            def close(self):
                closed.append(True)

        seen = []
        set_current_token("tok")
        transport = Recording(_host_and_token_transport(seen).handler)
        with Client(transport=transport, base_url=BASE_URL) as client:
            client.get("/call")

        assert seen == [("mcp.invalid", "Bearer tok")]
        assert closed == [True]

    def test_the_callers_async_transport_is_wrapped_and_closed_not_replaced(self):
        closed = []

        class Recording(httpx2.MockTransport):
            async def aclose(self):
                closed.append(True)

        seen = []
        transport = Recording(_host_and_token_transport(seen).handler)

        async def body():
            async with AsyncClient(transport=transport, base_url=BASE_URL) as client:
                await client.get("/call")

        set_current_token("tok")
        asyncio.run(body())

        assert seen == [("mcp.invalid", "Bearer tok")]
        assert closed == [True]


class TestHooksOnCallerOwnedClients:
    def test_sync_hook(self):
        seen = {}
        set_current_token("byo")
        with httpx2.Client(
            transport=_recording_transport(seen),
            base_url=BASE_URL,
            event_hooks={"request": [attach_identity_headers]},
        ) as client:
            client.get("/call")

        assert seen == {"/call": "Bearer byo"}

    def test_async_hook(self):
        seen = {}

        async def body():
            async with httpx2.AsyncClient(
                transport=_recording_transport(seen),
                base_url=BASE_URL,
                event_hooks={"request": [attach_identity_headers_async]},
            ) as client:
                await client.get("/call")

        set_current_token("byo-async")
        asyncio.run(body())

        assert seen == {"/call": "Bearer byo-async"}

    def test_identity_hook_names_the_sidecar(self):
        other = "http://other.invalid"
        seen = {}

        async def body():
            hook = identity_hook(other, asynchronous=True)
            async with httpx2.AsyncClient(
                transport=_recording_transport(seen), event_hooks={"request": [hook]}
            ) as client:
                await client.get(other + "/named")
                await client.get(BASE_URL + "/default")

        set_current_token("named")
        asyncio.run(body())
        with httpx2.Client(
            transport=_recording_transport(seen),
            event_hooks={"request": [identity_hook(other)]},
        ) as client:
            client.get(other + "/sync")

        assert seen == {
            "/named": "Bearer named",
            "/default": None,
            "/sync": "Bearer named",
        }


def test_middleware_verified_token_reaches_concurrent_outbound_calls():
    """End-to-end: inbound middleware -> contextvar -> outbound client.

    Pins the contextvar propagation through Starlette's BaseHTTPMiddleware
    that the whole design rests on, which the unit tests fake by setting the
    contextvar themselves.
    """
    seen = {}
    both_in_flight = asyncio.Barrier(2)

    async def outbound_handler(request):
        seen[request.url.path] = request.headers.get(USER_TOKEN_HEADER)
        await both_in_flight.wait()
        return httpx2.Response(200)

    outbound = AsyncClient(
        transport=httpx2.MockTransport(outbound_handler), base_url=BASE_URL
    )

    async def endpoint(request):
        user = request.state.diagrid_user
        await outbound.get(f"/{user.subject}")
        return JSONResponse({"subject": user.subject})

    verifier = MagicMock()
    verifier.verify.side_effect = lambda token: {"sub": token.split(".")[0]}

    app = Starlette(routes=[Route("/invoke", endpoint)])
    app.add_middleware(OAuthMiddleware, config=OAuthConfig(), verifier=verifier)

    async def body():
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://agent.invalid"
        ) as inbound:
            await asyncio.wait_for(
                asyncio.gather(
                    *(
                        inbound.get(
                            "/invoke",
                            headers={USER_TOKEN_HEADER: f"Bearer {user}.raw.token"},
                        )
                        for user in ("alice", "bob")
                    )
                ),
                timeout=BARRIER_TIMEOUT,
            )

    asyncio.run(body())

    assert seen == {
        "/alice": "Bearer alice.raw.token",
        "/bob": "Bearer bob.raw.token",
    }


@pytest.mark.parametrize("hooked", [False, True], ids=["client", "hook"])
def test_nothing_goes_to_an_origin_other_than_the_sidecar(hooked):
    seen = {}
    kwargs = dict(transport=_recording_transport(seen), base_url="http://other.invalid")
    set_current_token("tok")
    hooks = {"request": [attach_identity_headers]}
    client = httpx2.Client(event_hooks=hooks, **kwargs) if hooked else Client(**kwargs)
    with client:
        client.get("/call")

    assert seen == {"/call": None}
