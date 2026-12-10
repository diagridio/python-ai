import asyncio
import json
import logging
import threading

import httpx2
import pytest

from diagrid.identity import errors
from diagrid.identity.auth import (
    EXECUTION_HEADER,
    SESSION_HEADER,
    DiagridIdentityAuth,
    raise_for_session_error,
    session_error_from_response,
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

    with httpx2.Client(transport=httpx2.MockTransport(handler), auth=auth) as client:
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
    assert workflow_session_headers() == {k: v for k, v in expected.items() if v}
    assert workflow_session_headers(SIDECAR) == workflow_session_headers()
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
    set_current_token("tok")
    result = {}
    thread = threading.Thread(target=lambda: result.update(_sent(auth)))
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


@pytest.mark.parametrize(
    ("env", "url", "sent"),
    [
        ({}, "http://127.0.0.1:3500/x", True),
        ({}, "http://localhost:3500/x", True),
        ({}, "https://127.0.0.1:3500/x", False),
        ({}, "http://mcp.example/x", False),
        ({"DAPR_HTTP_PORT": "3600"}, "http://127.0.0.1:3600/x", True),
        ({"DAPR_HTTP_ENDPOINT": "https://sc.example"}, "https://sc.example/x", True),
        ({"DAPR_HTTP_ENDPOINT": "https://sc.example"}, SIDECAR + "/x", False),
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


def test_grant_is_never_logged(caplog):
    _current_session.set(SESSION)
    with caplog.at_level(logging.DEBUG):
        _sent(DiagridIdentityAuth())
        _sent(DiagridIdentityAuth(), url="https://evil.example/x")
    assert GRANT not in caplog.text


def _response(status, body=None, headers=None, session=True):
    request = httpx2.Request(
        "GET", SIDECAR, headers={SESSION_HEADER: GRANT} if session else {}
    )
    content = json.dumps(body).encode() if body is not None else b""
    return httpx2.Response(status, content=content, headers=headers, request=request)


SCOPE = {"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="mcp.call"'}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (_response(401), errors.SessionExpiredError),
        (_response(403, {"error": "workflow.no_session"}), errors.SessionInvalidError),
        (
            _response(403, {"error": "workflow.forward_unsupported"}),
            errors.SessionForwardUnsupportedError,
        ),
        (_response(403, headers=SCOPE), errors.SessionInsufficientScopeError),
        (_response(500), None),
        (_response(403), None),
        (_response(403, {"error": "oauth.missing_scope"}), None),
        (_response(403, headers={"WWW-Authenticate": 'Bearer error="invalid"'}), None),
        (_response(401, session=False), None),
    ],
)
def test_session_errors(response, expected):
    error = session_error_from_response(response)
    if expected is None:
        assert error is None
        raise_for_session_error(response)
        return
    assert type(error) is expected and error.status_code == response.status_code
    with pytest.raises(expected) as raised:
        raise_for_session_error(response)
    assert GRANT not in str(raised.value)
