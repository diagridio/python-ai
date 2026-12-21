# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Keep the locked OpenTelemetry stack on one release line.

Nothing in ``pyproject.toml`` pins OpenTelemetry, so uv is free to lock
packages from different releases, or fork and lock two lines at once. It
has mixed them before: a 1.39.1 sdk next to 1.42.1 api and OTLP exporters,
where the gRPC exporter imported a symbol that sdk did not have. This test
reads ``uv.lock`` and fails when the locked packages drift apart or split.

OpenTelemetry Python releases two trains together: the stable packages as
``1.N.P`` and the rest (semantic conventions, instrumentation, ...) as
``0.{N+21}bP``. So sdk 1.45.2 goes with semconv 0.66b2.
"""

from __future__ import annotations

import re
import tomllib
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# Released as 1.N.P, in step with opentelemetry-sdk.
STABLE = {
    "opentelemetry-api",
    "opentelemetry-sdk",
    "opentelemetry-proto",
    "opentelemetry-exporter-otlp",
    "opentelemetry-exporter-otlp-proto-common",
    "opentelemetry-exporter-otlp-proto-grpc",
    "opentelemetry-exporter-otlp-proto-http",
    "opentelemetry-exporter-zipkin",
    "opentelemetry-exporter-zipkin-json",
    "opentelemetry-exporter-zipkin-proto-http",
}

# Released as 0.{N+21}bP alongside sdk 1.N.P.
BETA = {
    "opentelemetry-semantic-conventions",
    "opentelemetry-util-http",
    "opentelemetry-exporter-http-transport",
    "opentelemetry-exporter-otlp-common",
    "opentelemetry-instrumentation",
    "opentelemetry-instrumentation-grpc",
    "opentelemetry-instrumentation-httpx",
    "opentelemetry-instrumentation-threading",
}

# opentelemetry-* packages versioned on their own schedule. None are locked
# today; list one here when it is, so the test knows not to compare it.
INDEPENDENT: set[str] = set()


def _locked_otel_versions() -> dict[str, set[str]]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions: dict[str, set[str]] = defaultdict(set)
    for package in lock["package"]:
        if package["name"].startswith("opentelemetry-"):
            versions[package["name"]].add(package["version"])
    return versions


def _beta_for(stable: str) -> str:
    match = re.fullmatch(r"1\.(\d+)\.(\d+)", stable)
    assert match, f"unexpected opentelemetry-sdk version {stable}"
    return f"0.{int(match.group(1)) + 21}b{match.group(2)}"


def _otel_problems(versions: dict[str, set[str]]) -> list[str]:
    """Say what is wrong with a set of locked OTel versions; empty when fine."""
    problems = []
    unknown = set(versions) - STABLE - BETA - INDEPENDENT
    if unknown:
        problems.append(
            f"unclassified OpenTelemetry packages {sorted(unknown)}: "
            f"add each to STABLE, BETA or INDEPENDENT"
        )
    # The lock forks (holmesgpt has its own), and the versions are collected
    # across forks. Two versions of a package could pair up wrongly inside a
    # fork while the sets still match, so require one version of each.
    forked = {
        name: sorted(found)
        for name, found in versions.items()
        if name not in INDEPENDENT and len(found) > 1
    }
    if forked:
        problems.append(
            f"OpenTelemetry packages locked at more than one version, so the "
            f"lock forked on them: {forked}. Re-lock to a single release"
        )
        return problems
    sdk = versions.get("opentelemetry-sdk")
    if not sdk:
        return problems
    (sdk_version,) = sdk
    beta = _beta_for(sdk_version)
    mismatched = {
        name: sorted(found)
        for name, found in versions.items()
        if (name in STABLE and found != {sdk_version})
        or (name in BETA and found != {beta})
    }
    if mismatched:
        problems.append(
            f"mixed OpenTelemetry releases: opentelemetry-sdk is {sdk_version} "
            f"(beta line {beta}), but {mismatched}. Re-lock the stragglers, "
            f"e.g. `uv lock --upgrade-package <name>==<version>`"
        )
    return problems


def test_locked_otel_packages_share_one_release() -> None:
    problems = _otel_problems(_locked_otel_versions())
    assert not problems, "uv.lock: " + "; ".join(problems)


@pytest.mark.parametrize(
    ("stable", "beta"),
    [("1.39.1", "0.60b1"), ("1.45.2", "0.66b2"), ("1.40.0", "0.61b0")],
)
def test_beta_for_maps_the_stable_release_to_its_beta_line(
    stable: str, beta: str
) -> None:
    assert _beta_for(stable) == beta


_MATCHED = {
    "opentelemetry-api": {"1.45.2"},
    "opentelemetry-sdk": {"1.45.2"},
    "opentelemetry-exporter-otlp-proto-grpc": {"1.45.2"},
    "opentelemetry-semantic-conventions": {"0.66b2"},
    "opentelemetry-instrumentation": {"0.66b2"},
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, None),
        ({"opentelemetry-api": {"1.42.1"}}, "mixed OpenTelemetry releases"),
        (
            {"opentelemetry-semantic-conventions": {"0.60b1"}},
            "mixed OpenTelemetry releases",
        ),
        ({"opentelemetry-exporter-foo": {"1.45.2"}}, "unclassified"),
        (
            {
                "opentelemetry-sdk": {"1.44.0", "1.45.2"},
                "opentelemetry-api": {"1.44.0", "1.45.2"},
            },
            "more than one version",
        ),
    ],
    ids=["matched", "stable-straggler", "wrong-beta", "unclassified", "forked"],
)
def test_otel_problems_on_synthetic_locks(
    change: dict[str, set[str]], expected: str | None
) -> None:
    problems = _otel_problems({**_MATCHED, **change})
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems
