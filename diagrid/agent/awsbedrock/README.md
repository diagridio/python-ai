# Diagrid Agent AWS Bedrock Extension

This is the Diagrid Agent extension for serving durable agents on [Amazon Bedrock AgentCore Runtime](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agents-tools-runtime.html).

`AgentcoreRunner` takes the workflow runner of a diagrid agent and serves it on the AgentCore Runtime HTTP contract: `POST /invocations` and `GET /ping` on port 8080. AgentCore hosts the container and its sessions. Dapr Workflows keep each run's state, so a run's progress and result are not lost when an AgentCore session ends.

## Community

Have questions, hit a bug, or want to share what you're building? Join the [Diagrid Community Discord](https://diagrid.ws/diagrid-community) to connect with the team and other users.

## Installation

Install the `awsbedrock` extra together with the extra of your agent framework:

```bash
pip install "diagrid[awsbedrock,strands]"
```

## Prerequisites

1. A Dapr runtime the container can reach: a [Diagrid Catalyst](https://catalyst.diagrid.io/) project, set with `DAPR_GRPC_ENDPOINT`, `DAPR_HTTP_ENDPOINT` and `DAPR_API_TOKEN`
2. An AgentCore Runtime that runs the container image. AgentCore runs only `linux/arm64` images, pulled from Amazon ECR

## Quick Start

```python
# Imported first: it loads the secrets the Dapr SDK reads when it is imported.
from diagrid.agent.awsbedrock import AgentcoreRunner

from strands import Agent, tool
from diagrid.agent.strands import DaprWorkflowAgentRunner

@tool
def search(query: str) -> str:
    """Search the web."""
    return f"Results for {query}"

agent = Agent(model=my_model, tools=[search])
runner = DaprWorkflowAgentRunner(agent=agent, name="search-agent")

AgentcoreRunner(runner).serve()
```

`serve()` listens on port 8080, the only port AgentCore Runtime calls. Pass `serve(port=...)` only to run the agent outside AgentCore, for example in a local test. To add routes of your own, such as a health page or a UI, call `app()` instead and serve the FastAPI app it returns.

## Supported Runners

`AgentcoreRunner` has an adapter for the runners of these extensions: Strands, OpenAI Agents, Pydantic AI, Google ADK, Claude Agent SDK, LangChain, smolagents, CrewAI, LangGraph and Deep Agents. A LangGraph graph must keep its conversation in a `messages` state key.

HolmesGPT's runner is not supported. Its runs can wait for a tool approval, and the AgentCore HTTP contract has no request to send one.

A LangGraph or Deep Agents graph that calls `interrupt()`, for example a Deep Agent with `interrupt_on`, has no way to be resumed either. `AgentcoreRunner` starts its runs with `end_on_interrupt=True`: an interrupt ends the run with an error, `/invocations` answers `500` with that error, and the session's next task starts a new run. The thread keeps the interrupted turn up to the node that called `interrupt()`. For a Deep Agent with `interrupt_on`, that leaves a tool call with no tool result in the thread, and many model providers reject the session's later turns.

## How It Works

- **One run per session.** AgentCore sends its session ID in the `x-amzn-bedrock-agentcore-runtime-session-id` header. Each task runs as the workflow instance named after that ID. A request that arrives while the session's run is unfinished does not start a new run: it waits for that run and answers with its result. So a request after a container restart resumes the interrupted run.
- **`/invocations` waits for the run to finish.** AgentCore allows a synchronous request 15 minutes. `/invocations` waits at most 14 minutes (`WAIT_SECONDS`). A run that takes longer keeps running, and the request answers `202` with `{"status": "RUNNING"}`. Send `{}` in the same session to collect the result.
- **A request with no task starts no run.** A payload of `{}`, or an empty one, answers with the result of the session's run. When the session has no run, it starts the worker and answers `{"status": "running"}`.
- **Conversation across invocations.** The Strands runner keeps the session's messages in the state store itself, and so do the LangGraph and Deep Agents runners when the app has a state store (they continue the thread named by the session ID). The other runners start every run with only its task, so `AgentcoreRunner` passes the conversation in the task text instead, as lines starting with `User:` and `Assistant:`, at most its newest 20,000 characters (`MAX_HISTORY_CHARS`). Add `TRANSCRIPT_INSTRUCTION` to those agents' system prompt, so the model answers only the last request.
- **The worker starts on the first request.** The first `/invocations` request connects the runner to Dapr. With `AGENT_WORKER=false`, the container only starts workflows, and workers in other processes execute them.

## Configuration

| Variable | What it does |
|----------|--------------|
| `AGENT_SECRET_ARN` | The ARN or name of an AWS Secrets Manager secret holding a JSON object. Importing the package copies its keys into the environment. Values already in the environment win |
| `AGENT_WORKER_KEEPALIVE` | Any value but `false` or `0` makes `/ping` answer `HealthyBusy` once the worker has started. That keeps the AgentCore session running, and its worker executing runs, until the session reaches its maximum lifetime. Unset, `/ping` always answers `Healthy`, and the idle timeout ends the session |

Keep the Dapr API token and model provider keys in the secret, and give the runtime's execution role permission to read that one secret. The secret values then never appear in the runtime definition.
