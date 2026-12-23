# RTL Agent Workbench

A FastAPI backend and lightweight web UI that runs an iterative hardware verification and debug loop on Verilog/SystemVerilog modules. Instead of trusting raw text suggestions from an LLM, every proposed patch is compiled and simulated in Icarus Verilog (`iverilog` + `vvp`) and checked for inferred latches and structural problems in Yosys, with tool traces streamed live over Server-Sent Events (SSE) and stored in SQLite.

It supports three pluggable backends: `azure_openai` (Azure OpenAI Chat Completions with retry/backoff on transient errors), `openai_compat` (any `/v1/chat/completions` server such as vLLM or Ollama), and a default offline `local` diagnostic solver so tests and benchmarks run without paid API keys.

## Components

- `app/main.py` - FastAPI service exposing run creation, history, KB search, metrics, health, and live SSE streaming (`/api/v1/runs/{run_id}/stream`).
- `app/agent.py` - Bounded multi-step loop running simulation, Yosys checks, hybrid RAG lookup, and patch generation with unified diffs (`difflib`) until both tools pass or `max_iters` is hit.
- `app/worker.py` - Async `asyncio.Queue` worker pool persisting run state and fanning out live trace events to connected SSE clients.
- `app/eda_sandbox.py` - Temp-directory execution wrapper for `iverilog`, `vvp`, and `yosys` with static rejection of unsafe system tasks (`$system`, `$fopen`, `$writemem`, `$readmem`, parent/absolute `` `include ``) and strict `top_module` validation.
- `app/rag.py` & `kb/rtl_playbooks.json` - 16 RTL/synthesis debug playbooks indexed using BM25 + L2-normalized TF-IDF cosine similarity combined via Reciprocal Rank Fusion (`RRF`, `k=60`).
- `app/llm_provider.py` - Provider interface (`AzureOpenAIProvider`, `OpenAICompatProvider`, `LocalRuleAgentProvider`) returning structured `AgentPatchProposal` JSON objects.
- `app/db.py` - WAL-mode SQLite store for runs and ordered tool trace steps.
- `static/index.html` - Single-page browser UI for selecting benchmarks, pasting custom RTL, streaming tool steps, inspecting diffs, and searching playbooks.
- `benchmarks/tasks.py` & `eval/run_eval.py` - 10 buggy Verilog/SystemVerilog benchmark tasks with self-checking testbenches and an evaluation harness.
- `deploy/azure-container-app.yaml` - Sample deployment manifest for Azure Container Apps (plus `Dockerfile` and `docker-compose.yml`).

## Measured Evaluation (`eval/run_eval.py`)

Evaluated locally on Windows using OSS CAD Suite (`iverilog` + `vvp` + `yosys`) with the default offline `local` provider (`max_iters=3`). Full per-task output is saved in `eval/eval_results.json`.

| Metric | Value |
| :--- | :---: |
| Benchmark tasks | 10 |
| Baseline pass (sim + Yosys) | 0 / 10 |
| Agent pass@1 | 10 / 10 |
| Agent pass@3 | 10 / 10 |
| Inferred latches eliminated (`mux_latch`) | 1 -> 0 |
| Average iterations | 1.0 |
| Median / p95 run time | 161.71 ms / 177.89 ms |

All 6 unit tests in `tests/test_workbench.py` pass (`python -m unittest discover -s tests -v`), covering hybrid RAG ranking, sandbox security rejection, real Yosys `$dlatch` detection, SQLite persistence, Azure OpenAI 429 retry/JSON parsing via `httpx.MockTransport`, and end-to-end FastAPI + SSE streaming.

Note on scope: the offline `local` provider uses deterministic diagnostic-driven rules aimed at the 10 benchmark bug classes. For open-ended RTL bugs outside those patterns, configure `LLM_PROVIDER=azure_openai` or `LLM_PROVIDER=openai_compat`.

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Check active provider, KB count, and detected EDA binaries |
| `GET` | `/api/v1/metrics` | Run counts, pass count, average latency, and average iterations |
| `GET` | `/api/v1/benchmarks` | List the 10 built-in buggy RTL benchmark tasks |
| `POST` | `/api/v1/search` | Query debug playbooks with BM25 + TF-IDF RRF |
| `POST` | `/api/v1/runs` | Enqueue an async verification/debug run (`202 Accepted`) |
| `GET` | `/api/v1/runs` | List recent runs from SQLite |
| `GET` | `/api/v1/runs/{run_id}` | Fetch run metadata, unified diff, and ordered trace steps |
| `GET` | `/api/v1/runs/{run_id}/stream` | Replay history and stream live steps over SSE |

## Running Locally

Requires Python 3.11+ plus `iverilog`, `vvp`, and `yosys` in `PATH` (or `OSS_CAD_SUITE` pointing to an OSS CAD Suite installation):

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python eval/run_eval.py
uvicorn app.main:app --reload
```

To use Azure OpenAI instead of the offline solver:

```bash
export LLM_PROVIDER=azure_openai
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=<deployment>
export AZURE_OPENAI_API_KEY=<key>
```

Implementation details on Yosys output parsing, Windows subprocess DLL paths, and hybrid retrieval scoring are in [NOTES.md](NOTES.md).
