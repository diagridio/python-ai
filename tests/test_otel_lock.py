# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Keep the locked OpenTelemetry stack on one release line.

Nothing in ``pyproject.toml`` pins OpenTelemetry, so uv is free to lock
packages from different releases. It has done so before: a 1.39.1 sdk next
to 1.42.1 api and OTLP exporters, where the gRPC exporter imported a symbol
that sdk did not have. This test reads ``uv.lock`` and fails when the locked
packages drift apart.

OpenTelemetry Python releases two trains together: the stable packages as
``1.N.P`` and the rest (semantic conventions, instrumentation, ...) as
``0.{N+21}bP``. So sdk 1.45.2 goes with semconv 0.66b2.
"""

from __future__ import annotations

import re
import tomllib
from collections import defaultdict
from pathlib import Path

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


def test_every_locked_otel_package_is_classified() -> None:
    unknown = set(_locked_otel_versions()) - STABLE - BETA - INDEPENDENT
    assert not unknown, (
        f"uv.lock has OpenTelemetry packages this test does not know: "
        f"{sorted(unknown)}. Add each to STABLE, BETA or INDEPENDENT."
    )


def test_locked_otel_packages_share_one_release() -> None:
    versions = _locked_otel_versions()
    sdk = versions["opentelemetry-sdk"]
    beta = {_beta_for(v) for v in sdk}
    mismatched = {
        name: sorted(found)
        for name, found in versions.items()
        if (name in STABLE and found != sdk) or (name in BETA and found != beta)
    }
    assert not mismatched, (
        f"uv.lock mixes OpenTelemetry releases: opentelemetry-sdk is "
        f"{sorted(sdk)} (beta line {sorted(beta)}), but {mismatched}. "
        f"Re-lock the stragglers, e.g. "
        f"`uv lock --upgrade-package <name>==<version>`."
    )
