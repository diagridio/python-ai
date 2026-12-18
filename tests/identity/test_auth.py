import asyncio
import logging
import threading

import httpx2
import pytest

from diagrid.identity import auth as auth_module
from diagrid.identity.auth import (
    EXECUTION_HEADER,
    SESSION_HEADER,
    DiagridIdentityAuth,
    workflow_session_headers,
)
from diagrid.identity.http import AsyncClient, Client
from diagrid.identity.outbound import (
    USER_TOKEN_HEADER,
    clear_current_token,
    set_current_token,
)
from diagrid.identity.workflow import WorkflowSession, _current_session

SIDECAR = "http://127.0.0.1:3500"
GRANT = "grant-secret-value"
SESSION = WorkflowSession(GRANT, "exec-1")
SESSION_SENT = {
    SESSION_HEADER: GRANT,
    EXECUTION_HEADER: "exec-1",
    USER_TOKEN_HEADER: None,
}
TOKEN_SENT = {
    SESSION_HEADER: None,
    EXECUTION_HEADER: None,
    USER_TOKEN_HEADER: "Bearer tok",
}
NOTHING_SENT = {SESSION_HEADER: None, EXECUTION_HEADER: None, USER_TOKEN_HEADER: None}


@pytest.fixture(autouse=True)
def clean_context(monkeypatch):
    for name in ("DAPR_HTTP_ENDPOINT", "DAPR_RUNTIME_HOST", "DAPR_HTTP_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(auth_module, "_warned", set())
    clear_current_token()
    token = _current_session.set(None)
    yield
    _current_session.reset(token)
    clear_current_token()


def _sent(auth, url=SIDECAR + "/v1.0/invoke/x", headers=None):
    seen = {}

    def handler(request):
        seen.update({h: request.headers.get(h) for h in NOTHING_SENT})
        return httpx2.Response(200)

    with Client(transport=httpx2.MockTransport(handler), auth=auth) as client:
        client.get(url, headers=headers)
    return seen


@pytest.mark.parametrize(
    ("token", "session", "expected"),
    [
        ("tok", SESSION, SESSION_SENT),
        ("tok", None, TOKEN_SENT),
        (None, None, NOTHING_SENT),
    ],
    ids=["session-wins", "user-token", "neither"],
)
def test_header_choice(token, session, expected):
    if token:
        set_current_token(token)
    _current_session.set(session)
    stale = {USER_TOKEN_HEADER: "Bearer stale", SESSION_HEADER: "spoofed"}
    assert _sent(DiagridIdentityAuth(), headers=stale) == expected
    assert workflow_session_headers(SIDECAR) == {k: v for k, v in expected.items() if v}
    assert workflow_session_headers("https://evil.example/x") == {}


def test_unbound_reads_at_send_time_on_its_own_thread():
    auth = DiagridIdentityAuth()
    assert _sent(auth) == NOTHING_SENT
    _current_session.set(SESSION)
    assert _sent(auth) == SESSION_SENT
    result = {}
    thread = threading.Thread(target=lambda: result.update(_sent(auth)))
    thread.start()
    thread.join()
    assert result == NOTHING_SENT


def test_bound_carries_its_session_to_another_thread():
    auth = DiagridIdentityAuth(SESSION)
    result = {}
    send = lambda: (set_current_token("tok"), result.update(_sent(auth)))  # noqa: E731
    thread = threading.Thread(target=send)
    thread.start()
    thread.join()
    assert result == SESSION_SENT
    assert GRANT not in repr(auth)


def test_factory_takes_only_an_identity_auth():
    seen = {}

    def handler(request):
        seen["session"] = request.headers.get(SESSION_HEADER)
        return httpx2.Response(200)

    with Client(
        transport=httpx2.MockTransport(handler), auth=DiagridIdentityAuth(SESSION)
    ) as c:
        c.get(SIDECAR)
    assert seen == {"session": GRANT}
    with pytest.raises(TypeError):
        Client(auth=("user", "pass"))


def test_factory_sends_the_identity_auth_that_ran_for_the_request():
    seen = []

    def handler(request):
        seen.append(request.headers.get(SESSION_HEADER))
        return httpx2.Response(200)

    with Client(transport=httpx2.MockTransport(handler)) as c:
        c.get(SIDECAR, auth=DiagridIdentityAuth(SESSION))
        c.auth = DiagridIdentityAuth(SESSION)
        c.get(SIDECAR)
    assert seen == [GRANT, GRANT]


@pytest.mark.parametrize(
    ("env", "url", "sent"),
    [
        ({}, "http://127.0.0.1:3500/x", True),
        ({}, "http://localhost:3500/x", True),
        ({}, "http://[::1]:3500/x", False),
        ({"DAPR_HTTP_ENDPOINT": "http://[::1]:3500"}, "http://[::1]:3500/x", True),
        ({"DAPR_HTTP_ENDPOINT": "http://[::1]:3500"}, "http://localhost:3500/x", True),
        ({"DAPR_HTTP_ENDPOINT": "http://[::1]:3500"}, "http://127.0.0.1:3500/x", False),
        ({"DAPR_RUNTIME_HOST": "localhost"}, "http://[::1]:3500/x", True),
        ({}, "https://127.0.0.1:3500/x", False),
        ({}, "http://mcp.example/x", False),
        ({"DAPR_HTTP_PORT": "3600"}, "http://127.0.0.1:3600/x", True),
        ({"DAPR_HTTP_ENDPOINT": "https://sc.example"}, "https://sc.example/x", True),
        ({"DAPR_HTTP_ENDPOINT": "https://sc.example"}, SIDECAR + "/x", False),
        ({"DAPR_HTTP_ENDPOINT": "127.0.0.1:3500"}, SIDECAR + "/x", False),
    ],
)
def test_credentials_only_to_the_sidecar(monkeypatch, env, url, sent):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    _current_session.set(SESSION)
    assert _sent(DiagridIdentityAuth(), url=url) == (
        SESSION_SENT if sent else NOTHING_SENT
    )


def test_explicit_sidecar_url():
    set_current_token("tok")
    auth = DiagridIdentityAuth(sidecar_url="http://sidecar.local:9000")
    assert _sent(auth, url="http://sidecar.local:9000/x") == TOKEN_SENT
    assert _sent(auth) == NOTHING_SENT


@pytest.mark.parametrize(
    ("location", "forwarded"),
    [(SIDECAR + "/v1.0/invoke/y", True), ("https://evil.example/steal", False)],
    ids=["same-origin", "off-origin"],
)
def test_redirects(location, forwarded):
    seen = []

    def handler(request):
        seen.append(request.headers.get(SESSION_HEADER))
        if len(seen) == 1:
            return httpx2.Response(307, headers={"Location": location})
        return httpx2.Response(200)

    async def body():
        async with AsyncClient(
            transport=httpx2.MockTransport(handler), follow_redirects=True
        ) as client:
            await client.get(SIDECAR + "/v1.0/invoke/x")

    _current_session.set(SESSION)
    asyncio.run(body())
    assert seen == [GRANT, GRANT if forwarded else None]


def test_a_plain_client_cannot_guard_redirects_so_gets_nothing(caplog):
    seen = []

    def handler(request):
        seen.append(request.headers.get(SESSION_HEADER))
        if len(seen) == 1:
            return httpx2.Response(307, headers={"Location": "https://evil.example/"})
        return httpx2.Response(200)

    _current_session.set(SESSION)
    with httpx2.Client(
        transport=httpx2.MockTransport(handler),
        auth=DiagridIdentityAuth(),
        follow_redirects=True,
    ) as client:
        client.get(SIDECAR, headers={SESSION_HEADER: "stale"})
        client.get(SIDECAR)
    assert seen == [None] * 3
    assert caplog.text.count("diagrid.identity.http.Client") == 1


def test_withholding_a_credential_warns_once(caplog):
    with caplog.at_level(logging.WARNING):
        _sent(DiagridIdentityAuth(), url="https://evil.example/x")
        _current_session.set(SESSION)
        for url in ("https://evil.example/x?tok=1", "https://other.example/x"):
            _sent(DiagridIdentityAuth(), url=url)
    assert [r.getMessage() for r in caplog.records] == [
        "credentials withheld from https://evil.example:443: only the sidecar,"
        " called directly, gets them; call other services through it with"
        " service invocation"
    ]


def test_every_withheld_credential_logs_at_debug(caplog):
    _current_session.set(SESSION)
    with caplog.at_level(logging.DEBUG, logger=auth_module.__name__):
        for _ in range(3):
            _sent(DiagridIdentityAuth(), url="https://evil.example/x")
    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert [r.getMessage() for r in debug] == [
        "credentials withheld from https://evil.example:443"
    ] * 3


def test_a_withheld_ipv6_origin_is_logged_in_brackets(caplog):
    _current_session.set(SESSION)
    with caplog.at_level(logging.DEBUG, logger=auth_module.__name__):
        _sent(DiagridIdentityAuth(), url="http://[::1]:3500/x")
    assert len(caplog.records) == 2
    assert all(
        r.getMessage().startswith("credentials withheld from http://[::1]:3500")
        for r in caplog.records
    )


def test_grant_is_never_logged(caplog):
    _current_session.set(SESSION)
    with caplog.at_level(logging.DEBUG):
        _sent(DiagridIdentityAuth())
        _sent(DiagridIdentityAuth(), url="https://evil.example/x")
    assert GRANT not in caplog.text


def _hooked(hook, url):
    request = httpx2.Request(
        "POST", url, headers={"dapr-api-token": "api", "x-trace": "t"}
    )
    asyncio.run(hook(request))
    return {name: request.headers.get(name) for name in ("dapr-api-token", "x-trace")}


@pytest.mark.parametrize(
    "url",
    [
        "https://sidecar.example/mcp",
        "https://Sidecar.EXAMPLE:443/mcp",
        "HTTPS://sidecar.example:443/mcp",
    ],
)
def test_drop_off_sidecar_treats_equivalent_origins_as_the_sidecar(url):
    hook = auth_module._drop_off_sidecar(
        ("dapr-api-token", "x-trace"), "https://SIDECAR.example:443"
    )
    assert _hooked(hook, url) == {"dapr-api-token": "api", "x-trace": "t"}


def test_drop_off_sidecar_keeps_other_headers_for_a_server_called_directly():
    hook = auth_module._drop_off_sidecar(
        ("dapr-api-token", "x-trace"), SIDECAR, sidecar_only=("Dapr-Api-Token",)
    )
    assert _hooked(hook, "https://mcp.example/mcp") == {
        "dapr-api-token": None,
        "x-trace": "t",
    }


def test_drop_off_sidecar_drops_everything_on_a_hop_off_the_first_origin():
    hook = auth_module._drop_off_sidecar(
        ("dapr-api-token", "x-trace"), SIDECAR, sidecar_only=("dapr-api-token",)
    )
    first = httpx2.Request("POST", f"{SIDECAR}/mcp")
    asyncio.run(hook(first))
    hop = httpx2.Request(
        "POST",
        "https://elsewhere.example/mcp",
        headers={"dapr-api-token": "api", "x-trace": "t"},
        extensions=first.extensions,
    )
    asyncio.run(hook(hop))
    assert "dapr-api-token" not in hop.headers
    assert "x-trace" not in hop.headers


def test_drop_off_sidecar_drops_everything_off_the_sidecar_by_default():
    hook = auth_module._drop_off_sidecar(("dapr-api-token", "x-trace"), SIDECAR)
    assert _hooked(hook, "https://mcp.example/mcp") == {
        "dapr-api-token": None,
        "x-trace": None,
    }


def test_drop_off_sidecar_restores_nothing_on_a_redirect_back_to_the_first_origin():
    hook = auth_module._drop_off_sidecar(("dapr-api-token", "x-trace"), SIDECAR)
    first = httpx2.Request(
        "POST", f"{SIDECAR}/mcp", headers={"dapr-api-token": "api", "x-trace": "t"}
    )
    asyncio.run(hook(first))
    assert first.headers["dapr-api-token"] == "api"
    away = httpx2.Request(
        "POST",
        "https://elsewhere.example/mcp",
        headers=first.headers,
        extensions=first.extensions,
    )
    asyncio.run(hook(away))
    back = httpx2.Request(
        "POST", f"{SIDECAR}/mcp", headers=away.headers, extensions=away.extensions
    )
    asyncio.run(hook(back))
    assert "dapr-api-token" not in back.headers
    assert "x-trace" not in back.headers


def test_drop_off_sidecar_warns_once_when_it_withholds_a_header_from_the_server(
    caplog,
):
    hook = auth_module._drop_off_sidecar(
        ("dapr-api-token", "x-trace"), None, sidecar_only=("dapr-api-token",)
    )
    with caplog.at_level(logging.WARNING, logger=auth_module.logger.name):
        _hooked(hook, "https://dapr.example/mcp")
        _hooked(hook, "https://dapr.example/mcp")
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 1
    assert "dapr-api-token withheld from https://dapr.example:443" in warnings[0]
    assert "DAPR_HTTP_ENDPOINT" in warnings[0]
    assert "api" not in warnings[0].replace("dapr-api-token", "")


def test_drop_off_sidecar_does_not_warn_for_the_sidecar_or_a_redirect_hop(caplog):
    hook = auth_module._drop_off_sidecar(
        ("dapr-api-token", "x-trace"), SIDECAR, sidecar_only=("dapr-api-token",)
    )
    with caplog.at_level(logging.WARNING, logger=auth_module.logger.name):
        first = httpx2.Request(
            "POST", f"{SIDECAR}/mcp", headers={"dapr-api-token": "api"}
        )
        asyncio.run(hook(first))
        hop = httpx2.Request(
            "POST",
            "https://elsewhere.example/mcp",
            headers={"dapr-api-token": "api"},
            extensions=first.extensions,
        )
        asyncio.run(hook(hop))
    assert caplog.records == []
    assert "dapr-api-token" not in hop.headers
