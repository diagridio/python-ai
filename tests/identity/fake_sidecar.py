# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""A fake sidecar task hub that records the metadata of every call."""

from __future__ import annotations

import threading
from concurrent import futures
from typing import Dict, Iterator, List, Optional, Tuple

import grpc
import pytest

# Test-only: the SDK's generated task hub stubs, to serve the calls a real
# DaprWorkflowClient makes.
from dapr.ext.workflow._durabletask.internal import (
    orchestration_pb2 as orchestration,
    orchestrator_service_pb2 as pb,
    orchestrator_service_pb2_grpc as stubs,
    protos,
)
from google.protobuf import wrappers_pb2

START = "StartInstance"
GET = "GetInstance"
TERMINATE = "TerminateInstance"
RAISE_EVENT = "RaiseEvent"
PURGE = "PurgeInstances"
WAIT = "WaitForInstanceCompletion"
COMPLETED_OUTPUT = '"done"'


class FakeSidecar(stubs.TaskHubSidecarServiceServicer):
    """Answers the workflow client's calls and keeps each call's metadata."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, Dict[str, str]]] = []
        self.start_inputs: List[str] = []
        self.refuse_start: Optional[Tuple[grpc.StatusCode, str]] = None
        # When set, every run reads back as completed with this JSON output.
        self.completed_output: Optional[str] = None
        self._lock = threading.Lock()

    def _record(self, method: str, context: grpc.ServicerContext) -> None:
        with self._lock:
            self.calls.append((method, dict(context.invocation_metadata())))

    def metadata_of(self, method: str) -> List[Dict[str, str]]:
        with self._lock:
            return [md for name, md in self.calls if name == method]

    def StartInstance(self, request, context):  # noqa: N802
        self._record(START, context)
        with self._lock:
            self.start_inputs.append(request.input.value)
        if self.refuse_start is not None:
            context.abort(*self.refuse_start)
        return pb.CreateInstanceResponse(instanceId=request.instanceId)

    def GetInstance(self, request, context):  # noqa: N802
        self._record(GET, context)
        if self.completed_output is None:
            return pb.GetInstanceResponse(exists=False)
        state = orchestration.WorkflowState(
            instanceId=request.instanceId,
            workflowStatus=orchestration.ORCHESTRATION_STATUS_COMPLETED,
            output=wrappers_pb2.StringValue(value=self.completed_output),
        )
        return pb.GetInstanceResponse(exists=True, workflowState=state)

    def WaitForInstanceCompletion(self, request, context):  # noqa: N802
        self._record(WAIT, context)
        response = pb.GetInstanceResponse(exists=True)
        state = response.workflowState
        state.instanceId = request.instanceId
        state.name = "workflow"
        state.workflowStatus = protos.ORCHESTRATION_STATUS_COMPLETED
        state.output.value = COMPLETED_OUTPUT
        state.createdTimestamp.GetCurrentTime()
        state.lastUpdatedTimestamp.GetCurrentTime()
        return response

    def TerminateInstance(self, request, context):  # noqa: N802
        self._record(TERMINATE, context)
        return pb.TerminateResponse()

    def RaiseEvent(self, request, context):  # noqa: N802
        self._record(RAISE_EVENT, context)
        return pb.RaiseEventResponse()

    def PurgeInstances(self, request, context):  # noqa: N802
        self._record(PURGE, context)
        return pb.PurgeInstancesResponse(deletedInstanceCount=1)


@pytest.fixture
def fake_sidecar() -> Iterator[Tuple[FakeSidecar, str]]:
    """A running :class:`FakeSidecar` and its ``host:port``."""
    sidecar = FakeSidecar()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    stubs.add_TaskHubSidecarServiceServicer_to_server(sidecar, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield sidecar, str(port)
    finally:
        server.stop(grace=None)
