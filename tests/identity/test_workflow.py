import enum
import logging
from concurrent.futures import ThreadPoolExecutor

import httpx2
import pytest
from dapr.ext.workflow import PropagatedHistory, PropagationScope
from dapr.ext.workflow._durabletask.internal import protos as pb
from dapr.ext.workflow._durabletask.task import NonRetryableError

import diagrid.identity.workflow as wf
from diagrid.identity.auth import EXECUTION_HEADER, SESSION_HEADER
from diagrid.identity.errors import SessionExpiredError
from diagrid.identity.http import Client
from diagrid.identity.workflow import WorkflowSession, _current_workflow_session

GRANT = "grant-secret-value"
SESSION = WorkflowSession(GRANT, "exec-1")


def _started(instance="run-1", execution="exec-1", grant=GRANT):
    event = pb.HistoryEvent(eventId=-1)
    event.executionStarted.workflowInstance.instanceId = instance
    event.executionStarted.workflowInstance.executionId.value = execution
    if grant is not None:
        event.executionStarted.tags[wf.SESSION_GRANT_TAG] = grant
    return event


def _scheduled():
    event = pb.HistoryEvent(eventId=0)
    event.taskScheduled.name = "call_tool"
    return event


class _Ctx:
    def __init__(self, *chunks, workflow_id="run-1", propagated=True):
        self.workflow_id = workflow_id
        proto = pb.PropagatedHistory(scope=PropagationScope.OWN_HISTORY.value)
        for instance, events in chunks:
            raw = [e.SerializeToString() for e in events]
            proto.chunks.add(appId="app", instanceId=instance, rawEvents=raw)
        self._history = PropagatedHistory.from_proto(proto) if propagated else None

    def get_propagated_history(self):
        return self._history


@pytest.fixture(autouse=True)
def reset_warning(monkeypatch):
    monkeypatch.setattr(wf, "_missing_start_warned", False)


@pytest.mark.parametrize(
    ("ctx", "expected"),
    [
        (_Ctx(("run-1", [_started()])), SESSION),
        (_Ctx(("run-1", [_started(), _scheduled()])), SESSION),
        (_Ctx(propagated=False), None),
        (_Ctx(("run-1", [_started(grant=None)])), None),
        (
            _Ctx(("parent", [_started("parent")]), ("run-1", [_started(grant=None)])),
            None,
        ),
    ],
    ids=[
        "start-event-only",
        "own-history",
        "no-history",
        "no-grant",
        "no-ancestor-grant",
    ],
)
def test_session_from_activity(ctx, expected, caplog):
    with caplog.at_level(logging.WARNING):
        assert wf.session_from_activity(ctx) == expected
    assert caplog.records == []


@pytest.mark.parametrize(
    "ctx",
    [
        _Ctx(),
        _Ctx(("run-1", [_scheduled()])),
        _Ctx(("other-run", [_started("other-run")])),
        _Ctx(("run-1", [_started(execution="")])),
    ],
    ids=["empty", "no-start-event", "only-another-run", "no-execution-id"],
)
def test_missing_own_start_event_warns_once(ctx, caplog):
    with caplog.at_level(logging.WARNING, logger=wf.__name__):
        assert wf.session_from_activity(ctx) is None
        assert wf.session_from_activity(ctx) is None
    assert len(caplog.records) == 1
    assert "DIAGRID_SESSION_PROPAGATION=own_history" in caplog.text
    assert GRANT not in caplog.text


class _New(enum.Enum):
    OWN_HISTORY = 1
    START_EVENT_ONLY = 3


class _Old(enum.Enum):
    OWN_HISTORY = 1


@pytest.mark.parametrize(
    ("scopes", "setting", "expected"),
    [
        (_New, "", _New.START_EVENT_ONLY),
        (_Old, "", _Old.OWN_HISTORY),
        (_New, " OWN_History ", _New.OWN_HISTORY),
    ],
    ids=["has-start-event-only", "without", "forced"],
)
def test_select_propagation(scopes, setting, expected, monkeypatch):
    assert wf._select_propagation(scopes, setting) is expected
    monkeypatch.setenv("DIAGRID_SESSION_PROPAGATION", setting)
    assert wf._select_propagation(scopes) is expected
    expected_default = getattr(PropagationScope, "START_EVENT_ONLY", None)
    assert wf.SESSION_PROPAGATION in (expected_default, PropagationScope.OWN_HISTORY)


def test_workflow_session_resets_even_when_the_body_raises():
    with wf.workflow_session(_Ctx(("run-1", [_started()]))) as session:
        assert session == _current_workflow_session() == SESSION
    assert _current_workflow_session() is None
    with pytest.raises(RuntimeError):
        with wf.workflow_session(_Ctx(("run-1", [_started()]))):
            raise RuntimeError("boom")
    assert _current_workflow_session() is None


def test_decorator():
    @wf.with_workflow_session
    def activity(ctx, value):
        return value, _current_workflow_session()

    assert activity(_Ctx(("run-1", [_started()])), 7) == (7, SESSION)
    assert activity.__name__ == "activity"
    assert _current_workflow_session() is None


def test_repr_redacts_the_grant_and_session_is_frozen():
    assert GRANT not in repr(SESSION) and GRANT not in str(SESSION)
    with pytest.raises(AttributeError):
        SESSION.grant = "other"  # type: ignore[misc]


def test_map_session_error():
    exc = SessionExpiredError()
    mapping = wf.map_session_error(exc)
    assert mapping.tool_error == exc.tool_message
    assert isinstance(mapping.activity_failure, NonRetryableError)
    assert mapping.activity_failure.__cause__ is exc


def test_one_thread_never_hands_a_session_to_the_next_activity(monkeypatch):
    """User A then user B on one pooled thread, whose context persists.

    A raises, which must not skip the reset.
    """
    monkeypatch.setenv("DAPR_HTTP_ENDPOINT", "http://127.0.0.1:3500")
    seen = []

    def handler(request):
        seen.append(
            tuple(request.headers.get(h) for h in (SESSION_HEADER, EXECUTION_HEADER))
        )
        return httpx2.Response(200)

    client = Client(
        transport=httpx2.MockTransport(handler), base_url="http://127.0.0.1:3500"
    )

    @wf.with_workflow_session
    def activity(ctx, fail):
        client.get("/v1.0/invoke/tool")
        if fail:
            raise RuntimeError("tool failed")
        return _current_workflow_session()

    user_a = _Ctx(("a", [_started("a", "exec-a", "grant-a")]), workflow_id="a")
    user_b = _Ctx(("b", [_started("b", "exec-b", None)]), workflow_id="b")
    user_c = _Ctx(("c", [_started("c", "exec-c", "grant-c")]), workflow_id="c")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError):
            pool.submit(activity, user_a, True).result()
        assert pool.submit(activity, user_b, False).result() is None
        assert pool.submit(activity, user_c, False).result() == WorkflowSession(
            "grant-c", "exec-c"
        )
        assert pool.submit(_current_workflow_session).result() is None

    assert seen == [("grant-a", "exec-a"), (None, None), ("grant-c", "exec-c")]
