# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Serve a diagrid workflow agent runner on Amazon Bedrock AgentCore Runtime.

Import this module before anything that imports the Dapr SDK: importing it loads
the secrets the SDK reads from the environment when it is first imported.
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager


def load_secrets() -> None:
    """Copy the keys of the JSON secret named by AGENT_SECRET_ARN into the environment.

    On AgentCore, secrets such as the Dapr API token and the model provider's key
    live in AWS Secrets Manager, and the runtime's execution role is allowed to read
    that one secret. Values already in the environment win, so a process started
    with those variables set needs no secret.
    """
    secret_arn = os.environ.get("AGENT_SECRET_ARN")
    if not secret_arn:
        return

    import boto3

    # The region is the ARN's fourth field. For a secret name, boto3 uses
    # AWS_REGION, which AgentCore sets.
    parts = secret_arn.split(":")
    region = parts[3] if secret_arn.startswith("arn:") and len(parts) > 3 else None
    client = boto3.client("secretsmanager", region_name=region)
    secret = json.loads(client.get_secret_value(SecretId=secret_arn)["SecretString"])
    for key, value in secret.items():
        if isinstance(value, (dict, list)):
            raise ValueError(f"secret key {key} must be a string, number or boolean")
        os.environ.setdefault(
            key, value if isinstance(value, str) else json.dumps(value)
        )


# The Dapr SDK reads DAPR_GRPC_ENDPOINT and DAPR_API_TOKEN when it is first
# imported, so the secrets must be in the environment before the imports below.
load_secrets()

import grpc  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from diagrid.agent.core.workflow.runner import BaseWorkflowRunner  # noqa: E402

# AgentCore sends its runtime session ID in this header.
SESSION_HEADER = "x-amzn-bedrock-agentcore-runtime-session-id"

# The workflow states of a run that has not ended.
UNFINISHED = ("RUNNING", "PENDING")

# Set to any value but false or 0, /ping answers HealthyBusy while the worker runs,
# which keeps the AgentCore session alive. See AgentcoreRunner.ping.
KEEPALIVE_ENV = "AGENT_WORKER_KEEPALIVE"

# How long /invocations waits for a run: under the 15 minutes AgentCore allows a
# synchronous request, so the container answers before AgentCore drops the request.
WAIT_SECONDS = 840

# The transcript passed to the model keeps its most recent characters up to this size.
MAX_HISTORY_CHARS = 20000

# Tells the model how to read the task with_history builds: the whole conversation
# in one message, of which only the last request is to be answered. The workflow
# reads the agent's system prompt in the worker, so the agent definition adds this
# to it, in every process.
TRANSCRIPT_INSTRUCTION = (
    "The user message is the conversation so far, as lines starting with 'User:' "
    "and 'Assistant:'. Answer the last 'User:' request."
)


class StrandsAdapter:
    """What AgentcoreRunner needs to know about diagrid's runner for Strands agents.

    A run takes the task as text and stores the agent's answer as {"result": ...}
    in its output. The runner keeps the session's messages itself and gives them
    to the model on the next run with the same session ID, so the task is only
    the new request.
    """

    def build_task(self, runner, previous, payload: str) -> str:
        return payload

    def start(self, runner, task: str, session_id: str):
        return runner.run_async(task, session_id, workflow_id=session_id)

    def answer(self, state):
        return json.loads(state.serialized_output).get("result")

    def error(self, state):
        # The runner reports a failed model call only as an answer with this prefix.
        answer = self.answer(state)
        if answer and answer.startswith("Error: "):
            return answer
        return None


class TranscriptAdapter:
    """An adapter for a runner that starts every run with only its task, so the
    task must carry the conversation. Subclasses read the task back with task().

    Every adapter's error() returns why a completed run failed, or None. The
    runners but Strands report it in the output's "error" field, set when a
    model call or a graph node fails and when the run stops at its iteration
    or step limit.
    """

    def build_task(self, runner, previous, payload: str) -> str:
        return with_history(self, previous, payload)


class MessagesAdapter(TranscriptAdapter):
    """What AgentcoreRunner needs to know about diagrid's runners that keep the run's
    messages in the workflow input: OpenAI Agents, Pydantic AI, Google ADK, Claude
    Agent SDK, LangChain and smolagents.

    A run takes the task as text and stores it as the first user message, which
    comes after the system prompt when the runner adds one, prefixed with
    task_prefix. It stores the agent's answer under answer_key in its output.
    """

    def __init__(
        self, answer_key: str = "final_response", task_prefix: str = ""
    ) -> None:
        self._answer_key = answer_key
        self._task_prefix = task_prefix

    def start(self, runner, task: str, session_id: str):
        return runner.run_async(task, session_id, workflow_id=session_id)

    def task(self, state) -> str:
        messages = json.loads(state.serialized_input)["messages"]
        content = next(m["content"] for m in messages if m["role"] == "user")
        return content.removeprefix(self._task_prefix)

    def answer(self, state):
        return json.loads(state.serialized_output).get(self._answer_key)

    def error(self, state):
        return json.loads(state.serialized_output).get("error")


class CrewAIAdapter(TranscriptAdapter):
    """What AgentcoreRunner needs to know about diagrid's runner for CrewAI agents.

    A run takes a crewai Task, built here from the task text, and stores the
    task's description in {"task_config": {"description": ...}} in the workflow
    input. It stores the agent's answer as {"final_response": ...} in its output.
    """

    # The expected output the runner's own HTTP server gives a task sent as text.
    EXPECTED_OUTPUT = "A helpful response"

    def start(self, runner, task: str, session_id: str):
        from crewai import Task

        crew_task = Task(description=task, expected_output=self.EXPECTED_OUTPUT)
        return runner.run_async(crew_task, session_id, workflow_id=session_id)

    def task(self, state) -> str:
        return json.loads(state.serialized_input)["task_config"]["description"]

    def answer(self, state):
        return json.loads(state.serialized_output).get("final_response")

    def error(self, state):
        return json.loads(state.serialized_output).get("error")


class LangGraphAdapter(TranscriptAdapter):
    """What AgentcoreRunner needs to know about diagrid's runner for LangGraph graphs,
    which Deep Agents' runner extends.

    The graph's state must have a "messages" channel, as MessagesState and the
    agents LangGraph and Deep Agents build do. A run takes the task as the
    graph's input {"messages": [<user message>]}, stored in the channel state of
    the workflow input. Its output holds the final "messages" channel, whose last
    message is the agent's answer.

    When the runner keeps the thread's state, a run on the session's thread starts
    from the earlier turns, so the task is only the new request.

    A graph that calls interrupt() would pause its run for a resume, which the
    AgentCore HTTP contract has no request for. So the run is started with
    end_on_interrupt: an interrupt ends it with an error, and the session's next
    task starts a new run.
    """

    def build_task(self, runner, previous, payload: str) -> str:
        if runner._continue_threads and runner._thread_store is not None:
            return payload
        return with_history(self, previous, payload)

    def start(self, runner, task: str, session_id: str):
        graph_input = {"messages": [{"role": "user", "content": task}]}
        return runner.run_async(
            graph_input,
            thread_id=session_id,
            workflow_id=session_id,
            end_on_interrupt=True,
        )

    def task(self, state) -> str:
        values = json.loads(state.serialized_input)["channel_state"]["values"]
        return values["messages"][0]["content"]

    def answer(self, state):
        messages = json.loads(state.serialized_output)["output"].get("messages")
        if not messages:
            return None
        content = messages[-1].get("content")
        # A model can answer with a list of content blocks instead of a string.
        if isinstance(content, list):
            return "".join(
                b if isinstance(b, str) else b.get("text", "") for b in content
            )
        return content

    def error(self, state):
        return json.loads(state.serialized_output).get("error")


# The adapter for each runner class, by its module and name, so this module
# imports no agent framework. A runner whose class, or one of its base classes,
# is listed here can be served. HolmesGPT's runner is not: its runs can wait for
# a tool approval, which the AgentCore HTTP contract has no request for.
ADAPTERS = {
    "diagrid.agent.strands.runner.DaprWorkflowAgentRunner": StrandsAdapter(),
    "diagrid.agent.openai_agents.runner.DaprWorkflowAgentRunner": MessagesAdapter(),
    "diagrid.agent.pydantic_ai.runner.DaprWorkflowAgentRunner": MessagesAdapter(),
    "diagrid.agent.adk.runner.DaprWorkflowAgentRunner": MessagesAdapter(),
    "diagrid.agent.claude_agents.runner.DaprWorkflowAgentRunner": MessagesAdapter(),
    "diagrid.agent.langchain.runner.DaprWorkflowAgentRunner": MessagesAdapter(),
    "diagrid.agent.smolagents.runner.DaprWorkflowAgentRunner": MessagesAdapter(
        answer_key="final_answer", task_prefix="New task:\n"
    ),
    "diagrid.agent.crewai.runner.DaprWorkflowAgentRunner": CrewAIAdapter(),
    "diagrid.agent.langgraph.runner.DaprWorkflowGraphRunner": LangGraphAdapter(),
}


def adapter_for(runner):
    """The adapter for the runner's class or its nearest listed base class, or None."""
    for cls in type(runner).__mro__:
        adapter = ADAPTERS.get(f"{cls.__module__}.{cls.__qualname__}")
        if adapter is not None:
            return adapter
    return None


def with_history(adapter, previous, payload: str) -> str:
    """Build the task for a new run as the session's transcript plus the new request.

    WORKAROUND: the diagrid runners but Strands, and LangGraph's when it keeps no
    thread state, start every run with only the task as its message list, so the
    agent remembers nothing between runs. This
    carries the conversation in the task text instead: the previous run's task
    is already the transcript up to that run, so adding its answer and the new
    request gives the whole conversation, stored in Dapr with the run.
    TODO: remove once the other runners in the diagrid SDK load and save the
    session's messages themselves, as the Strands runner does.
    """
    request = f"User: {payload}"
    if previous is None:
        return request
    transcript = adapter.task(previous)
    if previous.runtime_status.name == "COMPLETED" and adapter.error(previous) is None:
        answer = adapter.answer(previous)
        if answer:
            transcript += f"\nAssistant: {answer}"
    # The earlier conversation gets what the request leaves of MAX_HISTORY_CHARS,
    # from its newest whole line. The request is always sent whole.
    room = MAX_HISTORY_CHARS - len(request) - 1
    if len(transcript) > room:
        tail = transcript[-room:] if room > 0 else ""
        transcript = tail[tail.find("\n") + 1 :] if "\n" in tail else ""
    if not transcript:
        return request
    return f"{transcript}\n{request}"


def has_task(payload: str) -> bool:
    """Whether the payload carries a task: it is not blank, and not JSON with no data.

    A caller sends {} in a new session to start the worker without a task, and
    in an existing session to collect the result of the session's run.
    AgentCore refuses a request with no body, but a local client can send one.
    """
    if not payload:
        return False
    try:
        return json.loads(payload) not in (None, {}, [], "")
    except ValueError:
        return True


def reply(session_id, status_code: int = 200, **fields) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"instance_id": session_id, **fields}
    )


class AgentcoreRunner:
    """Serves a diagrid workflow agent runner on the AgentCore Runtime HTTP contract.

    Each session runs one task at a time, as the workflow instance named after the
    session ID. A request that arrives while the session's run is unfinished
    waits for that run and answers with its result, so a request after a restart
    resumes the interrupted run. Dapr keeps a finished instance until the next
    task with that ID replaces it. The adapter builds the next task: the request
    alone for a runner that keeps the session's messages in the state store, or
    with_history's transcript, built from that stored run. Either way the
    conversation survives a restart of this process.
    """

    def __init__(self, runner: BaseWorkflowRunner) -> None:
        adapter = adapter_for(runner)
        if adapter is None:
            raise TypeError(
                f"AgentcoreRunner has no adapter for {type(runner).__module__}.{type(runner).__name__}"
            )
        self._runner = runner
        self._adapter = adapter
        # Serializes the first /invocations requests, so the runner starts once.
        self._start_lock = asyncio.Lock()
        self._keepalive = os.environ.get(KEEPALIVE_ENV, "").strip().lower() not in (
            "",
            "false",
            "0",
        )

    def serve(self, port: int = 8080) -> None:
        """Serve POST /invocations and GET /ping on 0.0.0.0, as AgentCore Runtime calls them.

        AgentCore Runtime calls the container on port 8080 only. Pass another
        port only to run the agent outside AgentCore, for example in a local test.
        """
        uvicorn.run(self.app(), host="0.0.0.0", port=port)

    def app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            # The runner connects to Dapr on the first /invocations request
            # (see _ensure_started) and disconnects when the server stops.
            # shutdown() does nothing if the runner never started.
            try:
                yield
            finally:
                self._runner.shutdown()

        app = FastAPI(lifespan=lifespan)
        app.get("/ping")(self.ping)
        app.post("/invocations")(self.invocations)
        return app

    @property
    def _client(self):
        # The workflow client the runner creates in start(). None until then.
        return self._runner._workflow_client

    async def _ensure_started(self) -> None:
        """Connect the runner to Dapr, once: the workflow client always, and the
        workflow runtime unless AGENT_WORKER=false, when workers in other processes
        execute the workflows.

        start() blocks until the worker's stream is ready, so it runs in a thread.
        If it fails, the next request tries again.
        """
        if self._client is not None:
            return
        async with self._start_lock:
            if self._client is None:
                await asyncio.to_thread(self._runner.start)

    async def ping(self) -> dict:
        # With AGENT_WORKER_KEEPALIVE set, HealthyBusy keeps the AgentCore session
        # alive for as long as its worker runs, so the idle timeout cannot stop the
        # worker while it executes runs of any session of the app. The session
        # ends when it is stopped or reaches its maximum lifetime. Without it, the
        # idle timeout stops the session. Before the first /invocations request the
        # worker is not started, and a container with AGENT_WORKER=false executes no
        # runs, so both answer Healthy.
        if self._keepalive and self._client is not None and self._runner.is_worker:
            return {"status": "HealthyBusy"}
        return {"status": "Healthy"}

    async def invocations(self, request: Request):
        """Run the payload as the agent's task and wait for the run to end.

        If the session's run is unfinished, the payload is not run: the request
        waits for that run and answers with its result. The first request with a
        session ID connects the runner to Dapr, which starts the worker. A
        payload with no task (see has_task) starts no run: it answers with the
        result of the session's run, finished or not, or, when the session has
        no run, with {"status": "running"} once the worker is connected.
        """
        payload = (await request.body()).decode().strip()
        session_id = request.headers.get(SESSION_HEADER)
        if not session_id:
            return reply(session_id, 400, message="a session ID is required")
        await self._ensure_started()

        previous = await asyncio.to_thread(self._client.get_workflow_state, session_id)
        if not has_task(payload):
            if previous is None:
                return reply(session_id, status="running")
        elif previous is None or previous.runtime_status.name not in UNFINISHED:
            task = self._adapter.build_task(self._runner, previous, payload)
            try:
                # The run is scheduled on the stream's first step. The wait below
                # follows it to the end.
                stream = self._adapter.start(self._runner, task, session_id)
                await anext(stream)
                await stream.aclose()
            except grpc.RpcError as e:
                # Another request started a run in this session after the read
                # above. The wait below follows that run instead.
                if e.code() != grpc.StatusCode.ALREADY_EXISTS:
                    raise

        try:
            state = await asyncio.to_thread(
                self._client.wait_for_workflow_completion,
                session_id,
                timeout_in_seconds=WAIT_SECONDS,
            )
        except TimeoutError:
            message = "the run is still running: send {} in this session to collect its result"
            return reply(session_id, 202, status="RUNNING", message=message)
        if state is None:
            # The instance was removed while the wait was in progress.
            return reply(session_id, 500, message="the run no longer exists")

        status = state.runtime_status.name
        if status != "COMPLETED":
            return reply(
                session_id, 500, status=status, message=f"the run ended as {status}"
            )
        error = self._adapter.error(state)
        if error is not None:
            return reply(session_id, 500, status=status, message=error)
        answer = self._adapter.answer(state)
        if not answer:
            return reply(
                session_id, 500, status=status, message="the agent gave no answer"
            )
        return reply(session_id, status=status, result=answer)
