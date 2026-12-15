# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Pin the python-sdk workflow APIs that the ``dapr>=1.19.1`` floor provides.

The rest of the suite exercises these APIs through mocks and stand-ins,
so only these tests check them against the installed ``dapr``.
They fail if the floor drops below the release that ships them.
"""

from __future__ import annotations

import inspect

from dapr.ext.workflow import DaprWorkflowClient, PropagationScope


def test_propagation_scope_has_start_event_only() -> None:
    assert PropagationScope.START_EVENT_ONLY in PropagationScope


def test_workflow_client_accepts_interceptors() -> None:
    params = inspect.signature(DaprWorkflowClient.__init__).parameters
    assert "interceptors" in params
