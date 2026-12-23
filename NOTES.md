# Implementation Notes

Notes from hooking real Icarus Verilog and Yosys binaries into an async Python agent backend.

## 1. Windows OSS CAD Suite DLL Paths

Running `iverilog.exe` or `yosys.exe` directly via `subprocess.run` on Windows failed with exit code `3221225781` (`0xC0000135`, missing DLL) even when the full binary path was passed explicitly. OSS CAD Suite stores shared libraries under `<suite>/lib`, so `Settings.tool_env()` prepends both `bin` and `lib` to the child process `PATH` (matching `environment.ps1`) and sets `YOSYS_LIB`.

## 2. Parsing Yosys `stat` and Latch Messages

Two small bugs showed up during the first real eval run:

- Yosys prints `stat` rows as `<count> <cell_type>` (for example `1   $dlatch`), not `<cell_type> <count>`. The parser also slices strictly after the last `=== <top_module> ===` banner so earlier optimization passes do not double-count cells.
- Yosys logs `"No latch inferred for signal..."` on clean combinational designs, which tripped a naive `"latch inferred"` substring check. Filtering out `"no latch inferred"` fixed the false positives on `priority_enc` and `fsm_seq101`.

## 3. Why Hybrid Retrieval Uses BM25 + TF-IDF RRF

Pure keyword search works well for exact EDA tokens like `$dlatch`, `always_comb`, or `tvalid`, while cosine similarity over log-scaled TF-IDF handles broader phrasing (for example `"shift register drops cycle delay"`). Reciprocal Rank Fusion (`1 / (60 + rank_bm25) + 1 / (60 + rank_vec)`) combines both rankings without needing to calibrate incompatible score scales or pull in an external embedding API or vector database.

## 4. Sandbox Tradeoffs

`eda_sandbox.py` runs each tool call in a fresh `TemporaryDirectory` with `shell=False`, a strict `top_module` identifier regex, a per-call timeout, and static blocking of `$system`, `$fopen`, `$readmem*`, `$writemem*`, `$value$plusargs`, and relative/absolute `` `include `` paths. That is enough for local demos and single-tenant testing. Multi-tenant public hosting would still need container-level isolation (gVisor/Firecracker or disposable job containers with CPU/memory cgroups and disabled egress).

## 5. Offline Solver vs. Azure OpenAI Mode

The benchmark harness defaults to `LocalRuleAgentProvider` so CI and anyone cloning the repo can verify the full pipeline (`iverilog` + `yosys` + RAG + async worker + SSE + SQLite) without API credentials. Its rules are strictly targeted at the 10 common RTL bug classes in `benchmarks/tasks.py`. Setting `LLM_PROVIDER=azure_openai` swaps in `AzureOpenAIProvider`, which sends structured JSON requests over `httpx` and retries HTTP `429` and `5xx` responses with exponential backoff.
