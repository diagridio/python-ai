# Diagrid Examples

Two ways to get started with Diagrid Catalyst — pick whichever fits your goal.

## Which should I use?

- **I want to run a full Catalyst-managed agent end-to-end** → use a **managed quickstart template** below.
- **I want to read the source, run locally, or test fault tolerance** → use an **in-repo code sample** below.

---

## Managed quickstart templates

Bootstrap a complete project (Catalyst project, AppID, local kind cluster, Helm chart, framework template) in one command. Cloned from [`diagrid-labs/diagrid-quickstarts`](https://github.com/diagrid-labs/diagrid-quickstarts).

```bash
diagridpy init my-project --framework <framework>
```

| Framework        | Command                                                                                |
|------------------|----------------------------------------------------------------------------------------|
| `dapr-agents`    | `diagridpy init my-project --framework dapr-agents` (default)                          |
| `langgraph`      | `diagridpy init my-project --framework langgraph`                                      |
| `crewai`         | `diagridpy init my-project --framework crewai`                                         |
| `adk`            | `diagridpy init my-project --framework adk`                                            |
| `strands`        | `diagridpy init my-project --framework strands`                                        |
| `openai-agents`  | `diagridpy init my-project --framework openai-agents`                                  |
| `pydantic-ai`    | `diagridpy init my-project --framework pydantic-ai`                                    |
| `deepagents`     | `diagridpy init my-project --framework deepagents`                                     |
| `orchestrator`   | `diagridpy init my-project --framework orchestrator` — multi-agent template deploying eight agents (crewai-agent, openai-agent, adk-agent, strands-agent, langgraph-agent, dapr-agent, event-orchestrator, pydantic-ai-agent) |

Run `diagridpy init --help` for the full list of options (auth, project creation, cluster provisioning, Helm install).

---

## In-repo code samples

Clone this repo and run any of these directly. Each subdirectory has its own README with prerequisites and `dapr run` commands.

| Framework | Directory | What's inside |
|-----------|-----------|---------------|
| LangGraph | [`langgraph/`](langgraph/) — [README](langgraph/README.md) | Simple graph, conditional routing, ReAct agent, crash recovery, retry |
| CrewAI | [`crewai/`](crewai/) — [README](crewai/README.md) | Simple agent, crash recovery, retry |
| Google ADK | [`adk/`](adk/) — [README](adk/README.md) | Simple agent, crash recovery, retry |
| Strands | [`strands/`](strands/) — [README](strands/README.md) | Simple agent, crash recovery, retry |
| OpenAI Agents | [`openai_agents/`](openai_agents/) — [README](openai_agents/README.md) | Simple agent, crash recovery |
| Claude Agent SDK | [`claude_agents/`](claude_agents/) — [README](claude_agents/README.md) | Simple agent, crash recovery |
| Pydantic AI | [`pydantic_ai/`](pydantic_ai/) | Simple agent, crash recovery, retry |
| Deep Agents | [`deepagents/`](deepagents/) | Simple agent, subagent workflows, incident-response demo, crash recovery, retry |
| LangChain | [`langchain/`](langchain/) — [README](langchain/README.md) | Simple agent, crash recovery, retry |
| Smolagents | [`smolagents/`](smolagents/) — [README](smolagents/README.md) | Simple agent, crash recovery, retry |
| HolmesGPT | [`holmesgpt/`](holmesgpt/) | CLI runner, SSE server, schedule + park + resume phases, ask test |
| Verified identity | [`identity/`](identity/) — [README](identity/README.md) | Inbound token verification, typed caller, outbound identity propagation |
| dapr-agents identity | [`durable_agent_identity/`](durable_agent_identity/) — [README](durable_agent_identity/README.md) | A `DurableAgent` run started as the user, with MCP tool calls made as that user |

## Shared prerequisites

Most examples need:

- **Dapr CLI** initialized: `dapr init` ([install](https://docs.dapr.io/getting-started/install-dapr-cli/))
- **Dapr runtime 1.17 or later.** The SDK uses workflow patching, which arrived in Dapr 1.17. On an older runtime a workflow starts, then fails on replay with a history mismatch. Check the `Runtime version` line:
  ```bash
  dapr --version
  ```
  If it is older than 1.17, reinstall the runtime:
  ```bash
  dapr uninstall
  dapr init
  ```
- **Redis** on `localhost:6379` (handled by `dapr init`, or `docker run -d --name redis -p 6379:6379 redis:latest`)
- **An LLM API key** in your env — `OPENAI_API_KEY`, `GOOGLE_API_KEY` (ADK), or `ANTHROPIC_API_KEY` (HolmesGPT) depending on the example
- **Dependencies** installed from the repo root: `uv sync --all-packages --extra <framework>`
- **The repo's virtual environment active.** `uv sync` installs into `.venv` at the repo root. The `dapr run ... -- python3 ...` commands use whatever `python3` is on your `PATH`, so activate the venv first, in the same shell:
  ```bash
  source .venv/bin/activate
  ```
  Without it, `python3` fails with `ModuleNotFoundError` (for example `No module named 'langgraph'`).

The per-framework READMEs spell out exactly which are required.
