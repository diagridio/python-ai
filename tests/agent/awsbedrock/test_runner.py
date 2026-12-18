# Copyright (c) 2026-Present Diagrid Inc.
# SPDX-License-Identifier: BUSL-1.1

"""Unit tests for AgentcoreRunner and its adapters.

Each adapter test calls the real run_async of a diagrid runner, created without
__init__ and given a fake workflow client, so run_async builds and schedules
its real workflow input without Dapr. The adapter must read the task back from
that input, and the answer from the output the framework's workflow returns,
built with the framework's own output model.
"""

import asyncio
import importlib
import json
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

# Importing diagrid.agent.awsbedrock reads AWS Secrets Manager when this is set.
os.environ.pop("AGENT_SECRET_ARN", None)

from diagrid.agent.awsbedrock import runner as awsbedrock_runner  # noqa: E402
import grpc  # noqa: E402

TASK = "User: hi\nAssistant: hello\nUser: plan a trip to Rome"
ANSWER = "Day 1: the Colosseum"
SESSION_ID = "session-1"


class FakeWorkflowClient:
    def schedule_new_workflow(self, workflow, input, instance_id):
        self.input = input
        self.instance_id = instance_id


class EmptyConfig:
    def to_dict(self):
        return {}


def make_runner(module: str, class_name: str = "DaprWorkflowAgentRunner", **attrs):
    """A started runner of the class, holding only what run_async reads."""
    cls = getattr(importlib.import_module(f"diagrid.agent.{module}.runner"), class_name)
    runner = object.__new__(cls)
    runner._started = True
    runner._workflow_client = FakeWorkflowClient()
    runner._max_iterations = 5
    runner._get_agent_config = lambda: EmptyConfig()
    for name, value in attrs.items():
        setattr(runner, name, value)
    return runner


def agent_output(module: str, answer_key: str = "final_response") -> dict:
    if module == "pydantic_ai":
        from diagrid.agent.pydantic_ai.runner import _workflow_output

        return _workflow_output(ANSWER)
    models = importlib.import_module(f"diagrid.agent.{module}.models")
    output = models.AgentWorkflowOutput(
        **{answer_key: ANSWER}, messages=[], iterations=1, status="completed"
    )
    return output.to_dict()


def langgraph_output(content) -> dict:
    from langchain_core.messages import AIMessage

    from diagrid.agent.langgraph.workflow import _serialize_value

    messages = [
        {"role": "user", "content": TASK},
        _serialize_value(AIMessage(content=content)),
    ]
    return {"output": {"messages": messages}}


# crewai is not installed here. run_async reads only these two fields of a Task.
fake_crewai = types.ModuleType("crewai")
fake_crewai.Task = lambda description, expected_output: SimpleNamespace(
    description=description, expected_output=expected_output
)


class AdapterTest(unittest.TestCase):
    def assert_round_trip(self, runner, output: dict, adapter_type: type) -> None:
        adapter = awsbedrock_runner.adapter_for(runner)
        self.assertIsInstance(adapter, adapter_type)

        async def schedule():
            stream = adapter.start(runner, TASK, SESSION_ID)
            await anext(stream)
            await stream.aclose()

        with mock.patch.dict(sys.modules, {"crewai": fake_crewai}):
            asyncio.run(schedule())

        client = runner._workflow_client
        self.assertEqual(client.instance_id, SESSION_ID)
        state = SimpleNamespace(
            serialized_input=json.dumps(client.input),
            serialized_output=json.dumps(output),
        )
        if isinstance(adapter, awsbedrock_runner.TranscriptAdapter):
            self.assertEqual(adapter.task(state), TASK)
        self.assertEqual(adapter.answer(state), ANSWER)

    def test_strands(self):
        runner = make_runner("strands", _workflow_func=None)
        self.assert_round_trip(
            runner, {"result": ANSWER}, awsbedrock_runner.StrandsAdapter
        )

    def test_message_runners(self):
        # The Pydantic AI runner schedules its workflow by the name it registered it under.
        attrs = {"pydantic_ai": {"_framework": "PydanticAI", "_name": "agent"}}
        for module in ("openai_agents", "pydantic_ai", "adk", "claude_agents"):
            with self.subTest(module):
                runner = make_runner(module, **attrs.get(module, {}))
                self.assert_round_trip(
                    runner, agent_output(module), awsbedrock_runner.MessagesAdapter
                )

    def test_langchain(self):
        # The runner puts the system prompt, when there is one, before the task.
        for system_prompt in ("Be brief.", ""):
            with self.subTest(system_prompt=system_prompt):
                runner = make_runner("langchain", _system_prompt=system_prompt)
                self.assert_round_trip(
                    runner, agent_output("langchain"), awsbedrock_runner.MessagesAdapter
                )

    def test_smolagents(self):
        runner = make_runner("smolagents", _system_prompt="Be brief.")
        output = agent_output("smolagents", answer_key="final_answer")
        self.assert_round_trip(runner, output, awsbedrock_runner.MessagesAdapter)

    def test_crewai(self):
        runner = make_runner("crewai", _agent=SimpleNamespace(role="analyst", tools=[]))
        self.assert_round_trip(
            runner, agent_output("crewai"), awsbedrock_runner.CrewAIAdapter
        )

    def test_langgraph_and_deepagents(self):
        graph = dict(
            _graph=SimpleNamespace(config=None),
            _graph_config=EmptyConfig(),
            _max_steps=10,
            _max_steps_given=False,
            _continue_threads=False,
            _thread_store=None,
            _name="graph",
        )
        contents = {
            "text": ANSWER,
            "content blocks": [{"type": "text", "text": "Day 1: "}, "the Colosseum"],
        }
        for module, class_name in (
            ("langgraph", "DaprWorkflowGraphRunner"),
            ("deepagents", "DaprWorkflowDeepAgentRunner"),
        ):
            for kind, content in contents.items():
                with self.subTest(module=module, content=kind):
                    runner = make_runner(module, class_name, **graph)
                    self.assert_round_trip(
                        runner,
                        langgraph_output(content),
                        awsbedrock_runner.LangGraphAdapter,
                    )
                    # No request can resume a run paused by interrupt().
                    self.assertTrue(runner._workflow_client.input["end_on_interrupt"])

    def test_unknown_runner_is_refused(self):
        with self.assertRaises(TypeError):
            awsbedrock_runner.AgentcoreRunner(object())


class BuildTaskTest(unittest.TestCase):
    def test_strands_sends_only_the_request(self):
        # The Strands runner keeps the session's messages itself.
        previous = SimpleNamespace(runtime_status=SimpleNamespace(name="COMPLETED"))
        adapter = awsbedrock_runner.StrandsAdapter()
        self.assertEqual(
            adapter.build_task(None, previous, "and hotels?"), "and hotels?"
        )
        self.assertEqual(
            adapter.build_task(None, None, "plan a trip to Rome"), "plan a trip to Rome"
        )

    def test_transcript_adapters_add_the_history(self):
        adapter = awsbedrock_runner.MessagesAdapter()
        previous = SimpleNamespace(
            runtime_status=SimpleNamespace(name="COMPLETED"),
            serialized_input=json.dumps(
                {"messages": [{"role": "user", "content": "User: plan a trip to Rome"}]}
            ),
            serialized_output=json.dumps({"final_response": ANSWER}),
        )
        self.assertEqual(
            adapter.build_task(None, previous, "and hotels?"),
            f"User: plan a trip to Rome\nAssistant: {ANSWER}\nUser: and hotels?",
        )
        self.assertEqual(
            adapter.build_task(None, None, "plan a trip to Rome"),
            "User: plan a trip to Rome",
        )

    def test_langgraph_sends_only_the_request_when_it_keeps_the_thread(self):
        # The thread's messages already hold the earlier turns.
        runner = SimpleNamespace(_continue_threads=True, _thread_store=object())
        previous = completed(
            langgraph_output(ANSWER),
            {"channel_state": {"values": {"messages": [{"content": TASK}]}}},
        )
        adapter = awsbedrock_runner.LangGraphAdapter()
        self.assertEqual(
            adapter.build_task(runner, previous, "and hotels?"), "and hotels?"
        )

    def test_langgraph_adds_the_history_without_thread_state(self):
        previous = completed(
            langgraph_output(ANSWER),
            {"channel_state": {"values": {"messages": [{"content": TASK}]}}},
        )
        adapter = awsbedrock_runner.LangGraphAdapter()
        for name, runner in (
            ("no store", SimpleNamespace(_continue_threads=True, _thread_store=None)),
            (
                "threads off",
                SimpleNamespace(_continue_threads=False, _thread_store=object()),
            ),
        ):
            with self.subTest(name):
                self.assertEqual(
                    adapter.build_task(runner, previous, "and hotels?"),
                    f"{TASK}\nAssistant: {ANSWER}\nUser: and hotels?",
                )


def completed(output: dict, task_input=None):
    """The state of a completed run with the output, and the workflow input given."""
    return SimpleNamespace(
        runtime_status=SimpleNamespace(name="COMPLETED"),
        serialized_input=json.dumps(task_input or {}),
        serialized_output=json.dumps(output),
    )


class ErrorTest(unittest.TestCase):
    def agent_output(self, module, answer_key="final_response", **fields):
        models = importlib.import_module(f"diagrid.agent.{module}.models")
        output = models.AgentWorkflowOutput(
            **{answer_key: fields.pop("answer", None)},
            messages=[],
            iterations=1,
            **fields,
        )
        return output.to_dict()

    def test_error(self):
        from diagrid.agent.langgraph.models import GraphWorkflowOutput

        limit = "Max iterations (5) reached"
        # (adapter, output) -> the error the adapter reports, or None.
        cases = [
            ("strands", awsbedrock_runner.StrandsAdapter(), {"result": ANSWER}, None),
            (
                "strands failed",
                awsbedrock_runner.StrandsAdapter(),
                {"result": "Error: boom"},
                "Error: boom",
            ),
            (
                "strands no answer",
                awsbedrock_runner.StrandsAdapter(),
                {"result": None},
                None,
            ),
            (
                "langgraph",
                awsbedrock_runner.LangGraphAdapter(),
                GraphWorkflowOutput(output={"messages": []}).to_dict(),
                None,
            ),
            (
                "langgraph failed",
                awsbedrock_runner.LangGraphAdapter(),
                GraphWorkflowOutput(
                    status="error", error="Node 'agent' failed: boom"
                ).to_dict(),
                "Node 'agent' failed: boom",
            ),
            (
                "langgraph limit",
                awsbedrock_runner.LangGraphAdapter(),
                GraphWorkflowOutput(
                    status="max_steps_reached", error="Max steps (100) reached"
                ).to_dict(),
                "Max steps (100) reached",
            ),
        ]
        # A Pydantic AI run that fails fails its workflow, so its completed output never has an error.
        cases.append(
            (
                "pydantic_ai",
                awsbedrock_runner.ADAPTERS[
                    "diagrid.agent.pydantic_ai.runner.DaprWorkflowAgentRunner"
                ],
                agent_output("pydantic_ai"),
                None,
            )
        )
        for module in (
            "openai_agents",
            "adk",
            "claude_agents",
            "langchain",
            "smolagents",
            "crewai",
        ):
            adapter = awsbedrock_runner.ADAPTERS[
                f"diagrid.agent.{module}.runner.DaprWorkflowAgentRunner"
            ]
            key = "final_answer" if module == "smolagents" else "final_response"
            cases += [
                (
                    module,
                    adapter,
                    self.agent_output(module, key, answer=ANSWER, status="completed"),
                    None,
                ),
                (
                    f"{module} failed",
                    adapter,
                    self.agent_output(module, key, status="error", error="boom"),
                    "boom",
                ),
                (
                    f"{module} limit",
                    adapter,
                    self.agent_output(
                        module, key, status="max_iterations_reached", error=limit
                    ),
                    limit,
                ),
            ]
        for name, adapter, output, want in cases:
            with self.subTest(name):
                self.assertEqual(adapter.error(completed(output)), want)

    def test_failed_answer_is_left_out_of_the_history(self):
        adapter = awsbedrock_runner.MessagesAdapter()
        task_input = {
            "messages": [{"role": "user", "content": "User: plan a trip to Rome"}]
        }
        previous = completed(
            {"final_response": None, "status": "error", "error": "boom"}, task_input
        )
        self.assertEqual(
            awsbedrock_runner.with_history(adapter, previous, "try again"),
            "User: plan a trip to Rome\nUser: try again",
        )


class WithHistoryTest(unittest.TestCase):
    def previous(self, transcript: str, answer: str, status: str = "COMPLETED"):
        state = completed(
            {"final_response": answer},
            {"messages": [{"role": "user", "content": transcript}]},
        )
        state.runtime_status.name = status
        return state

    def test_with_history(self):
        adapter = awsbedrock_runner.MessagesAdapter()
        cases = [
            ("no previous run", None, "User: and hotels?"),
            (
                "completed run",
                self.previous("User: trip", ANSWER),
                f"User: trip\nAssistant: {ANSWER}\nUser: and hotels?",
            ),
            (
                "failed run adds no answer",
                self.previous("User: trip", ANSWER, "FAILED"),
                "User: trip\nUser: and hotels?",
            ),
        ]
        for name, previous, want in cases:
            with self.subTest(name):
                self.assertEqual(
                    awsbedrock_runner.with_history(adapter, previous, "and hotels?"),
                    want,
                )

    def test_long_history_keeps_the_newest_whole_lines(self):
        adapter = awsbedrock_runner.MessagesAdapter()
        lines = [f"User: request {i:05d}" for i in range(2000)]
        task = awsbedrock_runner.with_history(
            adapter, self.previous("\n".join(lines), ANSWER), "and hotels?"
        )
        self.assertLessEqual(len(task), awsbedrock_runner.MAX_HISTORY_CHARS)
        self.assertTrue(task.endswith(f"Assistant: {ANSWER}\nUser: and hotels?"))
        self.assertIn(task.split("\n")[0], lines)

    def test_long_request_is_kept_whole(self):
        adapter = awsbedrock_runner.MessagesAdapter()
        request = "x" * awsbedrock_runner.MAX_HISTORY_CHARS
        task = awsbedrock_runner.with_history(
            adapter, self.previous("User: trip", ANSWER), request
        )
        self.assertEqual(task, f"User: {request}")


class LoadSecretsTest(unittest.TestCase):
    def load(self, secret_id: str, secret: dict, env=None):
        """Run load_secrets with a fake boto3. Returns the region the client was
        created for and the environment it left."""
        calls = {}

        def client(service, region_name=None):
            calls["region"] = region_name
            return SimpleNamespace(
                get_secret_value=lambda SecretId: {"SecretString": json.dumps(secret)}
            )

        with mock.patch.dict(sys.modules, {"boto3": SimpleNamespace(client=client)}):
            with mock.patch.dict(
                os.environ, {"AGENT_SECRET_ARN": secret_id, **(env or {})}
            ):
                awsbedrock_runner.load_secrets()
                return calls["region"], dict(os.environ)

    def test_region_comes_from_the_arn(self):
        arn = "arn:aws:secretsmanager:eu-west-1:123456789012:secret:my-agent/agentcore-AbCdEf"
        region, _ = self.load(arn, {})
        self.assertEqual(region, "eu-west-1")

    def test_secret_name_uses_the_default_region(self):
        region, _ = self.load("my-agent/agentcore", {})
        self.assertIsNone(region)

    def test_values_become_strings_and_the_environment_wins(self):
        secret = {
            "DAPR_API_TOKEN": "token",
            "OPENAI_MAX_TOKENS": 1024,
            "DO_NOT_TRACK": True,
            "OPENAI_API_KEY": "secret",
        }
        _, env = self.load(
            "my-agent/agentcore", secret, env={"OPENAI_API_KEY": "from-shell"}
        )
        self.assertEqual(env["DAPR_API_TOKEN"], "token")
        self.assertEqual(env["OPENAI_MAX_TOKENS"], "1024")
        self.assertEqual(env["DO_NOT_TRACK"], "true")
        self.assertEqual(env["OPENAI_API_KEY"], "from-shell")

    def test_object_value_is_refused(self):
        with self.assertRaisesRegex(ValueError, "OPENAI"):
            self.load("my-agent/agentcore", {"OPENAI": {"key": "secret"}})


class HasTaskTest(unittest.TestCase):
    def test_has_task(self):
        cases = {
            "": False,
            "{}": False,
            "[]": False,
            '""': False,
            "null": False,
            '{"task": "plan"}': True,
            "plan a trip to Rome": True,
            "0": True,
        }
        for payload, want in cases.items():
            with self.subTest(payload=payload):
                self.assertEqual(awsbedrock_runner.has_task(payload), want)


class FakeServeClient:
    """A workflow client whose session's run has the status previous, or no run
    for None, and whose runs end with final_status and the Strands output given,
    {"result": ANSWER} by default. A final_status of None means the run was
    removed before it ended."""

    def __init__(
        self, output=None, previous=None, final_status="COMPLETED", times_out=False
    ):
        self.output = output if output is not None else {"result": ANSWER}
        self.previous = previous
        self.final_status = final_status
        self.times_out = times_out
        self.timeouts = []

    def get_workflow_state(self, instance_id):
        if self.previous is None:
            return None
        return SimpleNamespace(
            runtime_status=SimpleNamespace(name=self.previous),
            serialized_output=json.dumps(self.output),
        )

    def wait_for_workflow_completion(self, instance_id, timeout_in_seconds=0):
        self.timeouts.append(timeout_in_seconds)
        if self.times_out:
            raise TimeoutError("Timed-out waiting for the orchestration to complete")
        if self.final_status is None:
            return None
        return SimpleNamespace(
            runtime_status=SimpleNamespace(name=self.final_status),
            serialized_output=json.dumps(self.output),
        )


class AlreadyExists(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.ALREADY_EXISTS


class Unavailable(grpc.RpcError):
    def code(self):
        return grpc.StatusCode.UNAVAILABLE


def make_served_runner(
    worker: bool = True, fail_starts: int = 0, client=None, run_error=None
):
    """A Strands runner whose start() connects nothing: it counts the calls and
    sets client, or a FakeServeClient. The first fail_starts calls raise.
    Starting a run records its task, then raises run_error if one is given."""
    from diagrid.agent.strands.runner import DaprWorkflowAgentRunner

    class ServedRunner(DaprWorkflowAgentRunner):
        def start(self):
            self.starts += 1
            if self.starts <= fail_starts:
                raise RuntimeError("Dapr is unreachable")
            self._workflow_client = client or FakeServeClient()

        def shutdown(self):
            self.shutdowns += 1

        async def run_async(self, task, session_id, workflow_id=None):
            self.tasks.append((task, workflow_id))
            if run_error is not None:
                raise run_error
            yield {}

    runner = object.__new__(ServedRunner)
    runner._worker = worker
    runner._workflow_client = None
    runner.starts = 0
    runner.shutdowns = 0
    runner.tasks = []
    return runner


SESSION_HEADERS = {awsbedrock_runner.SESSION_HEADER: SESSION_ID}


def serve(runner, requests, keepalive=None):
    """Serve the runner with AGENT_WORKER_KEEPALIVE set to keepalive, or unset for
    None, and send the requests in order. Each request is a function that takes an
    httpx.AsyncClient and returns a coroutine. Returns their responses."""
    import httpx

    with mock.patch.dict(os.environ):
        os.environ.pop(awsbedrock_runner.KEEPALIVE_ENV, None)
        if keepalive is not None:
            os.environ[awsbedrock_runner.KEEPALIVE_ENV] = keepalive
        app = awsbedrock_runner.AgentcoreRunner(runner).app()

    async def send():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://agent"
            ) as client:
                return [await request(client) for request in requests]

    return asyncio.run(send())


def ping(client):
    return client.get("/ping")


def invoke(payload: str = "", headers=SESSION_HEADERS):
    return lambda client: client.post("/invocations", content=payload, headers=headers)


class LazyStartTest(unittest.TestCase):
    def test_server_start_and_ping_do_not_start_the_runner(self):
        runner = make_served_runner()
        (response,) = serve(runner, [ping])
        self.assertEqual(response.json(), {"status": "Healthy"})
        self.assertEqual(runner.starts, 0)
        self.assertEqual(runner.shutdowns, 1)

    def test_request_without_session_id_does_not_start_the_runner(self):
        runner = make_served_runner()
        (response,) = serve(runner, [invoke(headers={})])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(runner.starts, 0)

    def test_empty_payload_starts_the_runner_once(self):
        runner = make_served_runner()

        def concurrent(client):
            async def five():
                return await asyncio.gather(*(invoke()(client) for _ in range(5)))

            return five()

        (responses,) = serve(runner, [concurrent])
        for response in responses:
            self.assertEqual(
                response.json(), {"instance_id": SESSION_ID, "status": "running"}
            )
        self.assertEqual(runner.starts, 1)
        self.assertEqual(runner.tasks, [])

    def test_failed_start_is_retried_by_the_next_request(self):
        runner = make_served_runner(fail_starts=1)
        first, second = serve(runner, [invoke(), invoke()])
        self.assertEqual(first.status_code, 500)
        self.assertEqual(second.json()["status"], "running")
        self.assertEqual(runner.starts, 2)

    def test_task_starts_the_runner_and_runs(self):
        runner = make_served_runner()
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(
            response.json(),
            {"instance_id": SESSION_ID, "status": "COMPLETED", "result": ANSWER},
        )
        self.assertEqual(runner.starts, 1)
        self.assertEqual(runner.tasks, [("plan a trip to Rome", SESSION_ID)])


class SessionRunTest(unittest.TestCase):
    def test_no_task_answers_with_the_sessions_run(self):
        for previous in ("COMPLETED", "RUNNING", "PENDING", "FAILED"):
            for payload in ("{}", ""):
                with self.subTest(previous=previous, payload=payload):
                    runner = make_served_runner(
                        client=FakeServeClient(previous=previous)
                    )
                    (response,) = serve(runner, [invoke(payload)])
                    self.assertEqual(
                        response.json(),
                        {
                            "instance_id": SESSION_ID,
                            "status": "COMPLETED",
                            "result": ANSWER,
                        },
                    )
                    self.assertEqual(runner.tasks, [])

    def test_task_waits_for_an_unfinished_run(self):
        for previous in ("RUNNING", "PENDING"):
            with self.subTest(previous=previous):
                runner = make_served_runner(client=FakeServeClient(previous=previous))
                (response,) = serve(runner, [invoke("plan a trip to Rome")])
                self.assertEqual(response.json()["result"], ANSWER)
                self.assertEqual(runner.tasks, [])

    def test_task_after_a_finished_run_starts_a_run(self):
        runner = make_served_runner(client=FakeServeClient(previous="COMPLETED"))
        (response,) = serve(runner, [invoke("and hotels?")])
        self.assertEqual(response.json()["result"], ANSWER)
        self.assertEqual(runner.tasks, [("and hotels?", SESSION_ID)])

    def test_run_started_by_another_request_is_followed(self):
        runner = make_served_runner(run_error=AlreadyExists())
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.json()["result"], ANSWER)

    def test_other_start_error_answers_500(self):
        runner = make_served_runner(run_error=Unavailable())
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.status_code, 500)


class WaitTest(unittest.TestCase):
    def test_wait_ends_before_agentcore_drops_the_request(self):
        client = FakeServeClient()
        runner = make_served_runner(client=client)
        serve(runner, [invoke("plan a trip to Rome")])
        (timeout,) = client.timeouts
        self.assertGreater(timeout, 0)
        self.assertLess(timeout, 15 * 60)

    def test_run_still_running_answers_202(self):
        runner = make_served_runner(client=FakeServeClient(times_out=True))
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["status"], "RUNNING")


class FailedRunTest(unittest.TestCase):
    def test_run_that_did_not_complete_answers_500(self):
        runner = make_served_runner(client=FakeServeClient(final_status="FAILED"))
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["message"], "the run ended as FAILED")

    def test_run_removed_during_the_wait_answers_500(self):
        runner = make_served_runner(client=FakeServeClient(final_status=None))
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["message"], "the run no longer exists")

    def test_failed_model_call_answers_500(self):
        runner = make_served_runner(
            client=FakeServeClient({"result": "Error: rate limited"})
        )
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["message"], "Error: rate limited")

    def test_no_answer_answers_500(self):
        runner = make_served_runner(client=FakeServeClient({"result": ""}))
        (response,) = serve(runner, [invoke("plan a trip to Rome")])
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["message"], "the agent gave no answer")


class PingTest(unittest.TestCase):
    def test_ping(self):
        # (AGENT_WORKER_KEEPALIVE, is a worker) -> /ping before and after the first invocation.
        cases = [
            (None, True, "Healthy"),
            ("", True, "Healthy"),
            ("false", True, "Healthy"),
            ("FALSE", True, "Healthy"),
            ("0", True, "Healthy"),
            ("true", True, "HealthyBusy"),
            ("1", True, "HealthyBusy"),
            ("true", False, "Healthy"),
        ]
        for keepalive, worker, after in cases:
            with self.subTest(keepalive=keepalive, worker=worker):
                runner = make_served_runner(worker=worker)
                before, _, started = serve(
                    runner, [ping, invoke(), ping], keepalive=keepalive
                )
                self.assertEqual(before.json(), {"status": "Healthy"})
                self.assertEqual(started.json(), {"status": after})


if __name__ == "__main__":
    unittest.main()
