# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Tests for :func:`diagrid.identity.acting_as` and its token checks."""

from __future__ import annotations

import base64
import json
import time
from typing import Any, Dict, List, Optional

import pytest

from diagrid.identity import (
    SignInRequired,
    UserTokenErrorCodes,
    UserTokenRejectedError,
    acting_as,
)
from diagrid.identity.acting import (
    STALE_AFTER_SECONDS,
    _open_acting_as,
    _start_token,
)

NOW = 1_800_000_000.0
FRESH_IAT = NOW - 60
STALE_IAT = NOW - STALE_AFTER_SECONDS - 1
API_AUDIENCE = "api://agent"
GRAPH_AUDIENCE = "https://graph.microsoft.com"


def jwt_with(**claims: Any) -> str:
    """An unsigned JWT-shaped token carrying *claims*."""

    def segment(data: Dict[str, Any]) -> str:
        raw = json.dumps(data).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{segment({'alg': 'RS256'})}.{segment(claims)}.signature"


FRESH = jwt_with(aud=API_AUDIENCE, iat=FRESH_IAT)
STALE = jwt_with(aud=API_AUDIENCE, iat=STALE_IAT)


def resolve() -> str:
    state = _open_acting_as()
    assert state is not None
    return _start_token(state, now=NOW)


def rejected_code(excinfo: pytest.ExceptionInfo[UserTokenRejectedError]) -> str:
    return excinfo.value.code


class TestBlock:
    def test_no_block_is_none(self) -> None:
        assert _open_acting_as() is None

    def test_block_is_reset_on_exit_and_on_error(self) -> None:
        with acting_as(FRESH):
            assert _open_acting_as() is not None
        assert _open_acting_as() is None

        with pytest.raises(RuntimeError):
            with acting_as(FRESH):
                raise RuntimeError("boom")
        assert _open_acting_as() is None

    def test_nested_block_restores_the_outer_one(self) -> None:
        other = jwt_with(aud=API_AUDIENCE, iat=FRESH_IAT, sub="other")
        with acting_as(FRESH):
            with acting_as(other):
                assert resolve() == other
            assert resolve() == FRESH

    def test_required_is_recorded(self) -> None:
        with acting_as(FRESH, required=True):
            state = _open_acting_as()
            assert state is not None and state.required

    def test_repr_never_shows_the_token(self) -> None:
        with acting_as(FRESH):
            assert FRESH not in repr(_open_acting_as())

    def test_async_def_provider_is_refused(self) -> None:
        async def provider() -> str:
            return FRESH

        with pytest.raises(TypeError):
            with acting_as(provider):
                pass

    def test_non_callable_is_refused(self) -> None:
        with pytest.raises(TypeError):
            with acting_as(42):  # type: ignore[arg-type]
                pass


class TestString:
    def test_fresh_string_is_sent(self) -> None:
        with acting_as(FRESH):
            assert resolve() == FRESH

    def test_non_jwt_string_skips_the_checks(self) -> None:
        with acting_as("opaque-token"):
            assert resolve() == "opaque-token"

    def test_jwt_without_iat_or_aud_skips_the_checks(self) -> None:
        token = jwt_with(sub="user")
        with acting_as(token):
            assert resolve() == token

    def test_deeply_nested_payload_skips_the_checks(self) -> None:
        payload = base64.urlsafe_b64encode(b"[" * 100_000).rstrip(b"=").decode()
        token = f"header.{payload}.signature"
        with acting_as(token):
            assert resolve() == token

    def test_stale_string_is_refused(self) -> None:
        with acting_as(STALE):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.STALE
        assert "force_refresh" in str(excinfo.value)

    def test_empty_string_needs_sign_in(self) -> None:
        with acting_as(""):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.SIGN_IN_REQUIRED

    @pytest.mark.parametrize(
        "audience",
        [
            GRAPH_AUDIENCE,
            GRAPH_AUDIENCE + "/",
            "00000003-0000-0000-c000-000000000000",
            [API_AUDIENCE, GRAPH_AUDIENCE],
        ],
    )
    def test_graph_audience_is_refused(self, audience: Any) -> None:
        with acting_as(jwt_with(aud=audience, iat=FRESH_IAT)):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.WRONG_AUDIENCE
        assert ".default" in str(excinfo.value)

    def test_error_never_holds_the_token(self) -> None:
        with acting_as(STALE):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert STALE not in str(excinfo.value)
        assert STALE not in repr(excinfo.value)


class RecordingProvider:
    """Returns its tokens in order and records each call's keyword arguments."""

    def __init__(self, *tokens: Any) -> None:
        self._tokens = list(tokens)
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, force_refresh: bool = False) -> Any:
        self.calls.append({"force_refresh": force_refresh})
        return self._tokens.pop(0)


class TestProvider:
    def test_called_once_per_start_and_never_cached(self) -> None:
        provider = RecordingProvider(FRESH, FRESH)
        with acting_as(provider):
            resolve()
            resolve()
        assert provider.calls == [{"force_refresh": False}, {"force_refresh": False}]

    def test_stale_token_is_refreshed_once(self) -> None:
        provider = RecordingProvider(STALE, FRESH)
        with acting_as(provider):
            assert resolve() == FRESH
        assert provider.calls == [{"force_refresh": False}, {"force_refresh": True}]

    def test_refresh_that_returns_an_old_token_again_is_stale(self) -> None:
        provider = RecordingProvider(STALE, STALE)
        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.STALE
        assert "even after a forced refresh" in str(excinfo.value)
        assert len(provider.calls) == 2

    def test_refresh_returning_a_graph_token_is_refused(self) -> None:
        provider = RecordingProvider(STALE, jwt_with(aud=GRAPH_AUDIENCE, iat=FRESH_IAT))
        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.WRONG_AUDIENCE

    def test_provider_without_force_refresh_cannot_refresh(self) -> None:
        calls: List[int] = []

        def provider() -> str:
            calls.append(1)
            return STALE

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.STALE
        assert "accepts force_refresh" in str(excinfo.value)
        assert calls == [1]

    def test_kwargs_provider_accepts_force_refresh(self) -> None:
        seen: List[Dict[str, Any]] = []
        tokens = [STALE, FRESH]

        def provider(**kwargs: Any) -> str:
            seen.append(kwargs)
            return tokens.pop(0)

        with acting_as(provider):
            assert resolve() == FRESH
        assert seen == [{}, {"force_refresh": True}]

    def test_positional_only_force_refresh_does_not_count(self) -> None:
        def provider(force_refresh: bool = False, /) -> str:
            return STALE

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.STALE

    def test_uninspectable_signature_is_treated_as_not_accepting(self) -> None:
        class Opaque:
            # ``inspect.signature`` raises ValueError for this __signature__.
            __signature__ = "not a signature"

            def __call__(self, *args: Any, **kwargs: Any) -> str:
                return STALE

        with acting_as(Opaque()):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.STALE

    def test_sign_in_required_is_chained(self) -> None:
        def provider() -> str:
            raise SignInRequired("interaction_required")

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.SIGN_IN_REQUIRED
        assert isinstance(excinfo.value.__cause__, SignInRequired)
        assert "Sign in again" in str(excinfo.value)

    def test_sign_in_required_on_the_forced_refresh(self) -> None:
        def provider(force_refresh: bool = False) -> str:
            if force_refresh:
                raise SignInRequired("interaction_required")
            return STALE

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.SIGN_IN_REQUIRED

    def test_sign_in_required_subclass_counts(self) -> None:
        class NeedsLogin(SignInRequired):
            pass

        def provider() -> str:
            raise NeedsLogin()

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.SIGN_IN_REQUIRED

    def test_other_failure_is_provider_failed_and_retryable(self) -> None:
        def provider() -> str:
            raise ConnectionError("entra unreachable")

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.PROVIDER_FAILED
        assert excinfo.value.retryable
        assert isinstance(excinfo.value.__cause__, ConnectionError)
        assert "ConnectionError" in str(excinfo.value)
        assert "retried" in str(excinfo.value)

    def test_provider_failure_text_stays_out_of_the_message(self) -> None:
        def provider() -> str:
            raise RuntimeError(f"refresh failed for {FRESH}")

        with acting_as(provider):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert FRESH not in str(excinfo.value)
        assert FRESH not in repr(excinfo.value)

    @pytest.mark.parametrize("value", [None, ""])
    def test_no_token_needs_sign_in(self, value: Optional[str]) -> None:
        with acting_as(lambda: value):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.SIGN_IN_REQUIRED

    @pytest.mark.parametrize(
        "result",
        [
            {"error": "temporarily_unavailable"},
            {"access_token": "x"},
            b"bytes-token",
        ],
    )
    def test_non_string_result_is_provider_invalid(self, result: Any) -> None:
        with acting_as(lambda: result):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.PROVIDER_INVALID
        assert type(result).__name__ in str(excinfo.value)
        assert not excinfo.value.retryable

    def test_awaitable_result_is_closed_and_provider_invalid(self) -> None:
        class AsyncProvider:
            async def __call__(self) -> str:
                return FRESH

        provider = AsyncProvider()
        captured: List[Any] = []

        def capturing() -> Any:
            coroutine = provider()
            captured.append(coroutine)
            return coroutine

        with acting_as(capturing):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.PROVIDER_INVALID
        assert "synchronous" in str(excinfo.value)
        assert captured[0].cr_frame is None  # closed, so no "never awaited" warning

    def test_object_with_async_call_is_accepted_then_refused_at_start(self) -> None:
        class AsyncProvider:
            async def __call__(self) -> str:
                return FRESH

        with acting_as(AsyncProvider()):
            with pytest.raises(UserTokenRejectedError) as excinfo:
                resolve()
        assert rejected_code(excinfo) == UserTokenErrorCodes.PROVIDER_INVALID


def test_default_clock_is_wall_time() -> None:
    token = jwt_with(aud=API_AUDIENCE, iat=time.time())
    with acting_as(token):
        state = _open_acting_as()
        assert state is not None
        assert _start_token(state) == token
