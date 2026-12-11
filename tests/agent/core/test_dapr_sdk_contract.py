# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Pin the python-sdk workflow APIs the development lock must provide.

The lock points ``dapr`` at a python-sdk main commit (see
``[tool.uv.sources]`` in ``pyproject.toml``) because these APIs are not in
a release yet. Both tests fail if the lock falls back to a ``dapr`` without
them.
"""

from __future__ import annotations

from dapr.ext.workflow import DaprWorkflowClient, PropagationScope


def test_propagation_scope_has_start_event_only() -> None:
    assert PropagationScope.START_EVENT_ONLY in PropagationScope


def test_workflow_client_accepts_interceptors() -> None:
    # The gRPC channel connects lazily, so no sidecar is needed here.
    client = DaprWorkflowClient(interceptors=[])
    try:
        assert client is not None
    finally:
        client.close()
