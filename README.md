# Building AI Agents: from first principles to production

A hands-on course in Jupyter notebooks. You build an agent loop from scratch, then add tools, retrieval, memory, evaluation, safety, observability and deployment. Everything runs on **open-weight models** (default: Qwen2.5-7B-Instruct) behind an OpenAI-compatible API, using **public datasets**.

## Who this is for
Python developers who have called an LLM API and want to build, evaluate and operate agents reliably.

## Curriculum

| # | Notebook | Real-world case / dataset | You learn |
|---|---|---|---|
| 00 | [LLM basics](notebooks/00_llm_basics.ipynb) | any prompt | Chat API, statelessness, temperature, streaming, TTFT |
| 01 | [Agent loop from scratch](notebooks/01_agent_loop_from_scratch.ipynb) | calculator, clock | Tools, schemas, the model→tool→model loop, error feedback |
| 02 | [Data-analyst agent](notebooks/02_data_analyst_agent.ipynb) | Palmer Penguins CSV | Tool design, sandboxed code execution, grounding |
| 03 | [RAG agent](notebooks/03_rag_agent.ipynb) | `rag-datasets/rag-mini-wikipedia` | Embeddings, retrieval metrics, retrieval as a tool |
| 04 | [State & checkpointing](notebooks/04_state_memory_checkpointing.ipynb) | multi-user chat | Threads, SQLite checkpoints, time travel, context trimming, LangGraph |
| 05 | [Planning & multi-agent](notebooks/05_planning_and_multi_agent.ipynb) | multi-hop Wikipedia questions | Planner/worker/synthesiser, validated structured output |
| 06 | [Evaluation](notebooks/06_evaluation.ipynb) | GSM8K | Accuracy, cost, latency, failure analysis |
| 07 | [Guardrails & sandboxing](notebooks/07_guardrails_and_sandboxing.ipynb) | refunds, prompt injection | Loop limits, least privilege, injection defence, container sandboxes |
| 08 | [Observability](notebooks/08_observability.ipynb) | your own traces | Spans, latency percentiles, OpenTelemetry/Phoenix, alert signals |
| 09 | [Serving & scaling](notebooks/09_serving_and_scaling.ipynb) | load test | vLLM vs Ollama, concurrency benchmark, autoscaling |
| 10 | [Capstone: support agent](notebooks/10_capstone_support_agent.ipynb) | Bitext customer-support dataset | End-to-end service, evals, API, deployment checklist |

Read the **[decision matrix](docs/decision-matrix.md)** for hosting by model size and the production infrastructure choices.

## Quick start

```bash
git clone https://github.com/Fiyinfoluwa6/building-agent-tutorial.git
cd building-agent-tutorial
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks,dev]"

# Model server (pick one)
ollama pull qwen2.5:7b-instruct        # default; use qwen2.5:3b-instruct on small machines
# or vLLM on a GPU: see notebooks/09 and deploy/docker-compose.yml

jupyter lab notebooks/
```

Point the notebooks at any OpenAI-compatible endpoint:

```bash
export LLM_BASE_URL=http://localhost:8000/v1   # default: http://localhost:11434/v1 (Ollama)
export LLM_MODEL=Qwen/Qwen2.5-7B-Instruct      # default: qwen2.5:7b-instruct
export LLM_API_KEY=...                         # only for hosted APIs
```

Each notebook starts with a setup cell that installs `agentkit` if you open it in Colab.

## Repository layout

```
notebooks/        progressive lessons (00–10)
src/agentkit/     small tested library used by the notebooks
  llm.py          OpenAI-compatible client factory
  tools.py        @tool decorator: type hints -> JSON schema, argument validation
  loop.py         agent loop + Guardrails (steps, tokens, time, repeats, allow-list)
  sandbox.py      subprocess execution with resource limits
  checkpoint.py   SQLite per-thread checkpoints
  tracing.py      JSONL spans (OpenTelemetry-shaped)
app/server.py     FastAPI service for the capstone
deploy/           Dockerfile, docker-compose (vLLM + API + Phoenix), Kubernetes + KEDA
docs/             decision matrix
tests/            unit tests with a fake LLM client (no GPU needed)
```

## Tests

```bash
pip install -e ".[dev]" && pytest
```
Tests cover the tool schema, agent loop, every guardrail, sandbox, and checkpointing using a scripted fake client.

## Status and caveats
- `agentkit` is covered by unit tests. The notebooks need a live model, and their code cells are syntax-checked but should be run once on your setup. Model output varies, so exact text will differ.
- `run_python` limits accidents; it is not a security boundary. Use containers or microVMs for untrusted input (notebook 07).
- Third-party package APIs (LangGraph, Phoenix/OpenInference, vLLM flags and metric names) change between releases. Pin versions for production.
- Check each model's and dataset's license before commercial use.

## License
Add a LICENSE file of your choice (MIT or Apache-2.0 are common for tutorials).
