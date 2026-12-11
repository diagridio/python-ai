import asyncio
import gzip
import json
from datetime import timedelta

import httpx2
import pytest
from dapr.ext.workflow._durabletask import task
from dapr.ext.workflow._durabletask.internal import helpers

from diagrid.identity import (
    SessionExpiredError,
    SessionForwardUnsupportedError,
    SessionInsufficientScopeError,
    SessionInvalidError,
    WorkflowSessionError,
)
from diagrid.identity.auth import (
    EXECUTION_HEADER,
    SESSION_HEADER,
    DiagridIdentityAuth,
    session_error_from_response,
)
from diagrid.identity.http import AsyncClient, Client
from diagrid.identity.outbound import clear_current_token, set_current_token
from diagrid.identity.workflow import WorkflowSession, map_session_error

SIDECAR = "http://127.0.0.1:3500/v1.0/invoke/tool/method/run"
GRANT = "grant-secret-value"
SESSION = WorkflowSession(GRANT, "exec-1")
SCOPE_CHALLENGE = 'Bearer realm="sidecar", error="insufficient_scope", scope="a"'

ALL_ERRORS = [
    SessionExpiredError,
    SessionInvalidError,
    SessionForwardUnsupportedError,
    SessionInsufficientScopeError,
]

# (status, WWW-Authenticate, body error code) -> the error it maps to.
MAPPED = [
    (401, None, None, SessionExpiredError),
    (401, None, "workflow.no_session", SessionExpiredError),
    (403, None, "workflow.no_session", SessionInvalidError),
    (403, None, "workflow.forward_unsupported", SessionForwardUnsupportedError),
    (403, SCOPE_CHALLENGE, None, SessionInsufficientScopeError),
    (403, 'Bearer error="insufficient_scope"', "x", SessionInsufficientScopeError),
    (403, "Bearer error=insufficient_scope", None, SessionInsufficientScopeError),
    (
        403,
        'Basic realm="a", Bearer error_description="x, y", error="insufficient_scope"',
        None,
        SessionInsufficientScopeError,
    ),
]
MAPPED_IDS = [
    "401",
    "401-any-body",
    "no-session",
    "forward",
    "scope",
    "scope-wins",
    "scope-token",
    "scope-after-quoted",
]

PASS_THROUGH = [
    (200, None, None),
    (404, None, "workflow.no_session"),
    (500, None, "workflow.no_session"),
    (403, None, None),
    (403, None, "oauth.missing_scope"),
    (403, 'Bearer error="invalid_token"', None),
    (403, "Bearer error=insufficient_scope_x", None),
    (403, 'Bearer error="insufficient_scope_x"', None),
    (403, 'Bearer error_description="error=insufficient_scope"', None),
    (403, 'Bearer realm="error=\\"insufficient_scope\\""', None),
]


@pytest.fixture(autouse=True)
def clean_context(monkeypatch):
    for name in ("DAPR_HTTP_ENDPOINT", "DAPR_RUNTIME_HOST", "DAPR_HTTP_PORT"):
        monkeypatch.delenv(name, raising=False)
    clear_current_token()
    yield
    clear_current_token()


def _response(status, challenge, code, request=None):
    headers = {"www-authenticate": challenge} if challenge else {}
    body = {"error": code} if code else {}
    return httpx2.Response(status, headers=headers, json=body, request=request)


def _handler(status, challenge, code):
    return lambda request: _response(status, challenge, code)


def _get(handler, session=SESSION):
    transport = httpx2.MockTransport(handler)
    with Client(transport=transport, auth=DiagridIdentityAuth(session)) as client:
        return client.get(SIDECAR)


def test_every_session_error_is_a_workflow_session_error():
    for error in ALL_ERRORS:
        assert issubclass(error, WorkflowSessionError)
    assert [e.status for e in ALL_ERRORS] == [401, 403, 403, 403]
    assert SessionInvalidError.code == "workflow.no_session"
    assert SessionForwardUnsupportedError.code == "workflow.forward_unsupported"


@pytest.mark.parametrize(
    ("status", "challenge", "code", "error"), MAPPED, ids=MAPPED_IDS
)
def test_session_response_raises_the_matching_error(status, challenge, code, error):
    with pytest.raises(WorkflowSessionError) as caught:
        _get(_handler(status, challenge, code))
    assert type(caught.value) is error
    assert caught.value.status == status


@pytest.mark.parametrize(
    ("status", "challenge", "code", "error"), MAPPED, ids=MAPPED_IDS
)
def test_async_session_response_raises_the_matching_error(
    status, challenge, code, error
):
    async def body():
        transport = httpx2.MockTransport(_handler(status, challenge, code))
        async with AsyncClient(
            transport=transport, auth=DiagridIdentityAuth(SESSION)
        ) as client:
            await client.get(SIDECAR)

    with pytest.raises(error):
        asyncio.run(body())


@pytest.mark.parametrize(("status", "challenge", "code"), PASS_THROUGH)
def test_other_session_responses_pass_through(status, challenge, code):
    response = _get(_handler(status, challenge, code))
    assert response.status_code == status
    assert response.json() == ({"error": code} if code else {})


def test_pass_through_keeps_an_encoded_body():
    payload = gzip.compress(json.dumps({"error": "other"}).encode())

    def handler(request):
        return httpx2.Response(
            403, headers={"content-encoding": "gzip"}, content=payload
        )

    response = _get(handler)
    assert response.status_code == 403
    assert response.json() == {"error": "other"}


def test_encoded_session_error_body_still_maps():
    payload = gzip.compress(json.dumps({"error": "workflow.no_session"}).encode())

    def handler(request):
        return httpx2.Response(
            403, headers={"content-encoding": "gzip"}, content=payload
        )

    with pytest.raises(SessionInvalidError):
        _get(handler)


@pytest.mark.parametrize("status", [401, 403])
def test_user_token_and_anonymous_requests_pass_through(status):
    handler = _handler(status, SCOPE_CHALLENGE, "workflow.no_session")
    assert _get(handler, session=None).status_code == status
    set_current_token("tok")
    assert _get(handler, session=None).status_code == status


def test_off_sidecar_responses_pass_through():
    transport = httpx2.MockTransport(_handler(401, None, None))
    with Client(transport=transport, auth=DiagridIdentityAuth(SESSION)) as client:
        assert client.get("https://other.example/x").status_code == 401


def test_session_error_from_response_maps_a_read_response():
    headers = {SESSION_HEADER: GRANT, EXECUTION_HEADER: "exec-1"}
    request = httpx2.Request("GET", SIDECAR, headers=headers)
    for status, challenge, code, error in MAPPED:
        response = _response(status, challenge, code, request=request)
        assert type(session_error_from_response(response)) is error
    for status, challenge, code in PASS_THROUGH:
        response = _response(status, challenge, code, request=request)
        assert session_error_from_response(response) is None
    plain = httpx2.Request("GET", SIDECAR)
    assert session_error_from_response(_response(401, None, None, plain)) is None
    assert session_error_from_response(httpx2.Response(401)) is None


@pytest.mark.parametrize("error", ALL_ERRORS)
def test_map_session_error_is_model_visible_and_non_retryable(error):
    mapped = map_session_error(error())
    assert error.code in mapped.tool_error
    assert error.description in mapped.tool_error
    failure = mapped.activity_failure
    assert isinstance(failure, task.NonRetryableError)
    assert str(failure) == mapped.tool_error
    details = helpers.new_failure_details(failure)
    policy = task.RetryPolicy(
        first_retry_interval=timedelta(seconds=1),
        max_number_of_attempts=5,
    )
    assert task.is_error_non_retryable(details.errorType, policy)


def test_no_grant_in_messages_or_reprs():
    with pytest.raises(WorkflowSessionError) as caught:
        _get(_handler(403, None, "workflow.no_session"))
    raised = caught.value
    assert raised.__cause__ is None and raised.__context__ is None
    errors = [raised] + [error() for error in ALL_ERRORS]
    for error in errors:
        mapped = map_session_error(error)
        texts = [str(error), repr(error), repr(vars(error)), repr(mapped)]
        texts += [mapped.tool_error, str(mapped.activity_failure)]
        for text in texts:
            assert GRANT not in text
            assert "exec-1" not in text
