# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A bound ``DiagridIdentityAuth`` that notes when the sidecar refuses it.

Kept apart from :mod:`diagrid.agent.strands.session` because it needs
``httpx2``, which only the ``identity`` extra installs.
"""

from __future__ import annotations

from typing import Generator, Optional

import httpx2

from diagrid.identity.auth import SESSION_HEADER, DiagridIdentityAuth
from diagrid.identity.workflow import WorkflowSession

_REJECTED = (401, 403)


class SessionAuth(DiagridIdentityAuth):
    """Sends *session*, and records a 401 or 403 answered to a request carrying it."""

    def __init__(self, session: Optional[WorkflowSession]) -> None:
        super().__init__(session)
        self.rejected_status: Optional[int] = None

    def auth_flow(
        self, request: httpx2.Request
    ) -> Generator[httpx2.Request, httpx2.Response, None]:
        flow = super().auth_flow(request)
        response = yield next(flow)
        if (
            response.status_code in _REJECTED
            and SESSION_HEADER in response.request.headers
        ):
            self.rejected_status = response.status_code
        try:
            flow.send(response)
        except StopIteration:
            pass
