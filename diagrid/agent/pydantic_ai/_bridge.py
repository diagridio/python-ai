# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1
#
# Adapted from the Azure Durable Task integration in pydantic-ai-harness
# (https://github.com/pydantic/pydantic-ai/tree/v2.78.0/src/pydantic_ai_harness/pydantic_ai_harness/azure_durable_task),
# Copyright (c) 2026 Pydantic Services Inc., used under the MIT License:
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

"""Drive async Pydantic AI code from a Dapr Workflow's generator function."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import sys
import threading
import weakref
from asyncio.tasks import _enter_task, _leave_task
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Callable,
    Coroutine,
    Generator,
    Iterator,
)
from concurrent.futures import Executor, Future
from contextlib import contextmanager
from contextvars import Context, ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, TypeVar, cast

from dapr.ext.workflow import DaprWorkflowContext, when_any
from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError

if TYPE_CHECKING:
    # The SDK's public methods return this type; it has no public import path.
    from dapr.ext.workflow._durabletask.task import Task as DurableTask

T = TypeVar("T")

__all__ = ("run_durable", "current_loop", "next_run_key")

logger = logging.getLogger(__name__)


class _InlineExecutor(Executor):
    """Runs each callable in the calling thread.

    Workflow code runs on one thread and must not start threads of its own. Pydantic AI hands sync
    callbacks to the executor set with `Agent.using_thread_executor`, so this one runs them inline.
    """

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        future: Future[T] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


# It keeps no state, so the workflows the worker runs on its other threads can all use this one.
_INLINE_EXECUTOR = _InlineExecutor()

_CURRENT_LOOP: ContextVar[_WorkflowLoop | None] = ContextVar(
    "diagrid_pydantic_ai_workflow_loop", default=None
)


@dataclass
class _ExecutionRuns:
    started: str
    numbers: Iterator[int]


# One record per workflow execution. The runtime builds a new context each time it replays a
# workflow from its history, so the record starts again with it and replays key runs identically.
_EXECUTION_RUNS: weakref.WeakKeyDictionary[DaprWorkflowContext, _ExecutionRuns] = (
    weakref.WeakKeyDictionary()
)
# The worker runs workflow executions at the same time on a pool of threads. Each one reads and
# adds only its own record, but they all do it in this one dictionary, so the lock guards that.
# It's reentrant because an allocation made while it's held can run the garbage collector, which
# closes a workflow generator the runtime dropped on whichever thread it runs on, and the agent
# cleanup that follows may start an agent run, which asks for a run key.
_EXECUTION_RUNS_LOCK = threading.RLock()


def current_loop() -> _WorkflowLoop | None:
    """The loop driving agent code in the current workflow, or `None` outside one."""
    return _CURRENT_LOOP.get()


def next_run_key(context: DaprWorkflowContext) -> str:
    """A replay-stable key for the next agent run in a workflow execution.

    It's the time the execution started its first agent run, on the workflow's replay-safe clock,
    and the run's number in the order the execution's code starts them. `continue_as_new` keeps the
    instance ID but starts a new execution later in time, so its runs don't reuse the earlier keys.
    """
    with _EXECUTION_RUNS_LOCK:
        runs = _EXECUTION_RUNS.get(context)
        if runs is None:
            started = context.current_utc_datetime.strftime("%Y%m%dT%H%M%S.%fZ")
            runs = _EXECUTION_RUNS[context] = _ExecutionRuns(started, itertools.count())
    # The record is this execution's own, and so is the thread, so numbering needs no lock.
    return f"{runs.started}:{next(runs.numbers)}"


class _WorkflowLoop(asyncio.BaseEventLoop):
    """Drive async agent code on the workflow's thread for one execution of the workflow.

    Awaiting an activity or a timer yields the matching Dapr task, so only durable tasks cross a
    yield. Activities run on the worker's own event loop, not on this one.

    The worker runs workflow executions at the same time on a pool of threads, each on one thread
    from start to finish, so many of these loops are active at once, each on its own thread. A
    generator the runtime drops while its workflow waits can also be closed by the garbage
    collector, on whichever thread it runs on. Either way one thread at a time uses a loop, and
    everything `activated()` sets is local to that thread or to its context, so the loops don't
    see each other's.
    """

    def __init__(self, context: DaprWorkflowContext) -> None:
        super().__init__()
        self._ready: deque[asyncio.Handle]
        self._scheduled: list[asyncio.TimerHandle]
        self._asyncgens: weakref.WeakSet[AsyncGenerator[object, object]]
        self.context = context
        self.pending: list[tuple[DurableTask[Any], asyncio.Future[object]]] = []
        self.timers: dict[float, DurableTask[Any]] = {}
        self.abandoned = False

    def time(self) -> float:
        # The workflow's clock is the replay-safe one. The SDK reports it as naive UTC, which must
        # not be read in the worker's local timezone.
        return self.context.current_utc_datetime.replace(tzinfo=UTC).timestamp()

    async def wait(self, durable_task: DurableTask[T]) -> T:
        future: asyncio.Future[object] = self.create_future()
        self.pending.append((durable_task, future))
        return cast(T, await future)

    def call_soon_threadsafe(  # type: ignore[override]
        self,
        callback: Callable[..., object],
        *args: object,
        context: Context | None = None,
    ) -> asyncio.Handle:
        raise UserError(
            "Threads and external I/O are not supported inside a Dapr workflow."
        )

    def run_in_executor(  # type: ignore[override]
        self, executor: Executor | None, func: Callable[..., T], *args: Any
    ) -> asyncio.Future[T]:
        # Pydantic AI passes the executor set by `activated()`, or a `ThreadExecutor` capability's:
        # run its sync callbacks inline, since the workflow's code must stay on this thread.
        if executor is None:
            raise UserError(
                "Threads are not supported inside a Dapr workflow. "
                "Move blocking work into a tool or a `@durable_operation` capability method."
            )
        future: asyncio.Future[T] = self.create_future()
        try:
            future.set_result(func(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    @contextmanager
    def activated(self) -> Iterator[None]:
        previous = asyncio._get_running_loop()
        previous_task = asyncio.current_task(previous) if previous is not None else None
        previous_hooks = sys.get_asyncgen_hooks()
        token = _CURRENT_LOOP.set(self)
        # Python 3.14 tracks the active task per thread, even when switching loops.
        # No public API exposes the same-thread task handoff needed during cleanup.
        if previous_task is not None:
            _leave_task(previous_task.get_loop(), previous_task)
        asyncio._set_running_loop(self)
        sys.set_asyncgen_hooks(
            firstiter=self._asyncgen_firstiter_hook,
            finalizer=self._asyncgen_finalizer_hook,
        )
        try:
            # Pydantic AI keeps this executor in a context variable, as `_CURRENT_LOOP` is, so it's
            # set for this thread alone, and for the tasks this loop creates while it's set.
            with Agent.using_thread_executor(_INLINE_EXECUTOR):
                yield
        finally:
            sys.set_asyncgen_hooks(*previous_hooks)
            asyncio._set_running_loop(previous)
            _CURRENT_LOOP.reset(token)
            if previous_task is not None:
                _enter_task(previous_task.get_loop(), previous_task)

    def _asyncgen_finalizer_hook(
        self, generator: AsyncGenerator[object, object]
    ) -> None:
        self._asyncgens.discard(generator)
        # Workflows run on the worker's thread, so no selector or thread-safe wakeup is needed.
        self.call_soon(self.create_task, generator.aclose())

    def _asyncgen_firstiter_hook(
        self, generator: AsyncGenerator[object, object]
    ) -> None:
        self._asyncgens.add(generator)

    def drain(self) -> None:
        with self.activated():
            while self._scheduled and self._scheduled[0].when() <= self.time():
                self._ready.append(heapq.heappop(self._scheduled))
            # Defer newly scheduled callbacks so `drive()` can recheck root completion.
            for _ in range(len(self._ready)):
                handle = self._ready.popleft()
                if not handle.cancelled():
                    handle._run()

    def drain_cleanup(self) -> None:
        self.drain()
        # Callback-only loops must not keep an otherwise completed cleanup alive.
        while self._ready and asyncio.all_tasks(self):
            self.drain()

    def next_task(self) -> DurableTask[Any]:
        self.pending = [
            (durable, future) for durable, future in self.pending if not future.done()
        ]
        durable_tasks = [durable for durable, _ in self.pending]
        self.timers = {
            when: timer for when, timer in self.timers.items() if not timer.is_complete
        }
        while self._scheduled and self._scheduled[0].cancelled():
            heapq.heappop(self._scheduled)
        timer: DurableTask[Any] | None = None
        if self._scheduled:
            when = self._scheduled[0].when()
            timer = self.timers.get(when)
            if timer is None:
                deadline = datetime.fromtimestamp(when, UTC)
                # A timer that fires before the asyncio deadline would be yielded again and again.
                if deadline.timestamp() < when:
                    deadline += timedelta(microseconds=1)
                timer = self.context.create_timer(deadline.replace(tzinfo=None))
                self.timers[when] = timer
        if timer is not None:
            durable_tasks.append(timer)
        if not durable_tasks:
            raise UserError(
                "Agent code awaited non-durable work inside a Dapr workflow. "
                "Move I/O into a tool or a `@durable_operation` capability method."
            )
        # Asyncio, not the SDK's join, owns gather and race semantics and sibling cancellation.
        return when_any(durable_tasks) if len(durable_tasks) > 1 else durable_tasks[0]

    def deliver(self) -> None:
        for durable, future in self.pending:
            if not future.done() and durable.is_complete:
                if durable.is_failed:
                    future.set_exception(durable.get_exception())
                else:
                    future.set_result(durable.get_result())

    def drive(self, coroutine: Coroutine[Any, Any, T]) -> Generator[Any, Any, T]:
        with self.activated():
            root = self.create_task(coroutine, name="dapr-workflow-agent")
        error: BaseException | None = None
        try:
            while True:
                self.deliver()
                self.drain()
                if root.done():
                    return root.result()
                if self._ready:
                    continue
                waiting = self.next_task()
                try:
                    yield waiting
                except Exception:
                    # Feed the SDK task's failure to the async task that owns the operation.
                    # Unrelated pending activities are left alone, not failed with the same error.
                    if not waiting.is_failed:
                        raise
                    self.deliver()
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                self._teardown()
            except UserError:
                # The agent's own error, or the `GeneratorExit` of a workflow the runtime closes,
                # says more about what went wrong than a cleanup that couldn't finish.
                if error is None:
                    raise
                logger.warning(
                    "Agent cleanup didn't finish after the workflow's agent code raised %r",
                    error,
                    exc_info=True,
                )

    def _teardown(self) -> None:
        # Cancel and drain local async scopes without scheduling new durable work.
        self.abandoned = True
        with self.activated():
            tasks = asyncio.all_tasks(self)
            for pending in tasks:
                pending.cancel()
        self.drain_cleanup()
        with self.activated():
            shutdown = self.create_task(
                self.shutdown_asyncgens(), name="dapr-workflow-asyncgen-shutdown"
            )
        self.drain_cleanup()
        tasks.update(asyncio.all_tasks(self))
        tasks.add(shutdown)
        unfinished = [pending for pending in tasks if not pending.done()]
        if unfinished:
            with self.activated():
                for pending in unfinished:
                    pending.cancel()
            self.drain_cleanup()
        for pending in tasks:
            if pending.done() and not pending.cancelled():
                pending.exception()
        self.close()
        if unfinished:
            raise UserError(
                "Agent cleanup awaited durable work after its workflow was abandoned."
            )


def run_durable(
    context: DaprWorkflowContext,
    body: Callable[[], Coroutine[Any, Any, T]],
) -> Generator[Any, Any, T]:
    """Run async agent code from a Dapr workflow function.

    Use it with `yield from`, as in `result = yield from run_durable(ctx, lambda: agent.run(prompt))`.
    Give the agents the body runs a `DaprWorkflowDurability` capability, and register their
    activities with `DaprWorkflowDurability.register_agent(agent, runtime)` before starting
    the runtime. Model requests and tool calls then run as activities, and parallel tool calls
    resume as each activity completes. Asyncio timers, such as `asyncio.sleep`, become durable
    timers on the workflow's clock.

    The agent's code that runs in the workflow itself, such as hooks, instruction functions, output
    validators and tools with `durable=False`, is replayed, so it must be deterministic and perform
    no I/O. Dependencies must be JSON serializable: activities rebuild them from the agent's
    `deps_type`.

    Args:
        context: The workflow's context, as the Dapr Workflow runtime passes it to the workflow function.
        body: A callable returning the coroutine to run, such as `lambda: agent.run(prompt)`.

    Returns:
        A generator to delegate to with `yield from`, which returns the coroutine's result.
    """
    if asyncio._get_running_loop() is not None:
        raise UserError(
            "`run_durable` must be called from a Dapr workflow function, "
            "which the workflow runtime calls on a thread with no running event loop."
        )
    loop = _WorkflowLoop(context)
    return (yield from loop.drive(body()))
