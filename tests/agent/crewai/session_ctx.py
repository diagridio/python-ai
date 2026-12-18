# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""An activity context whose propagated history carries a session grant."""

from dapr.ext.workflow import PropagatedHistory, PropagationScope
from dapr.ext.workflow._durabletask.internal import protos as pb

from diagrid.identity.workflow import SESSION_GRANT_TAG


class SessionCtx:
    def __init__(self, grant=None, execution="exec-1", instance="run-1"):
        self.workflow_id = instance
        started = pb.HistoryEvent(eventId=-1)
        started.executionStarted.workflowInstance.instanceId = instance
        started.executionStarted.workflowInstance.executionId.value = execution
        if grant is not None:
            started.executionStarted.tags[SESSION_GRANT_TAG] = grant
        proto = pb.PropagatedHistory(scope=PropagationScope.OWN_HISTORY.value)
        proto.chunks.add(
            appId="app", instanceId=instance, rawEvents=[started.SerializeToString()]
        )
        self._history = PropagatedHistory.from_proto(proto)

    def get_propagated_history(self):
        return self._history
