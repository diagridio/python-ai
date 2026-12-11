# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""The development lock pins dapr to an unreleased python-sdk commit.

Delete this file together with the dapr git source in ``pyproject.toml`` once
the python-sdk release that ships these APIs is on PyPI.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SDK_REPO = "https://github.com/dapr/python-sdk"
SDK_COMMIT = "9c1db35b8a9a68a742edfa368528f5a6e90c81ee"


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_propagation_scope_start_event_only() -> None:
    from dapr.ext.workflow import PropagationScope

    assert PropagationScope.START_EVENT_ONLY


def test_workflow_client_accepts_interceptors() -> None:
    from dapr.ext.workflow import DaprWorkflowClient

    DaprWorkflowClient(interceptors=[])


def test_dapr_source_is_pinned_commit() -> None:
    source = _pyproject()["tool"]["uv"]["sources"]["dapr"]
    assert source == {"git": SDK_REPO, "rev": SDK_COMMIT}


def test_published_dapr_requirements_keep_release_floor() -> None:
    project = _pyproject()["project"]
    requirements = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        requirements.extend(extra)
    dapr = [r for r in requirements if r.startswith("dapr[") or r == "dapr"]
    assert dapr, "no dapr requirement found"
    for requirement in dapr:
        assert requirement.endswith(">=1.19.0"), requirement
        assert "@" not in requirement and "git+" not in requirement


def test_lock_has_single_dapr_from_pinned_commit() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    dapr = [p for p in lock["package"] if p["name"] == "dapr"]
    assert len(dapr) == 1
    assert dapr[0]["source"] == {"git": f"{SDK_REPO}?rev={SDK_COMMIT}#{SDK_COMMIT}"}
    legacy = [p["name"] for p in lock["package"] if p["name"].startswith("dapr-ext-")]
    assert legacy == []
