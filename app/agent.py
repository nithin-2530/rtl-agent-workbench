from __future__ import annotations

import asyncio
import difflib
import time
from typing import Any, Awaitable, Callable

from .config import Settings
from .db import WorkbenchDB
from .eda_sandbox import SandboxSecurityError, run_iverilog_sim, run_yosys_check
from .llm_provider import LLMProvider
from .rag import HybridRetriever

EmitCallback = Callable[[dict[str, Any]], Awaitable[None]]


def make_unified_diff(original: str, updated: str, filename: str = "dut.sv") -> str:
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(diff)


async def run_debug_loop(
    run_id: str,
    task_name: str,
    top_module: str,
    rtl_code: str,
    tb_code: str,
    max_iters: int,
    settings: Settings,
    db: WorkbenchDB,
    retriever: HybridRetriever,
    provider: LLMProvider,
    emit: EmitCallback | None = None,
) -> dict[str, Any]:
    """Run bounded diagnose -> retrieve -> patch -> verify iterations against real EDA tools."""
    t_start = time.perf_counter()
    step_idx = 0
    current_rtl = rtl_code
    latches_before: int | None = None
    latches_after: int | None = None
    passed = False
    iters_done = 0

    async def record(phase: str, tool_name: str, summary: str, payload: dict[str, Any], duration_ms: float) -> None:
        nonlocal step_idx
        step = db.add_step(run_id, step_idx, phase, tool_name, summary, payload, duration_ms)
        step_idx += 1
        if emit is not None:
            await emit({"type": "step", "data": step})

    db.update_run(run_id, status="running")
    if emit is not None:
        await emit({"type": "status", "data": {"run_id": run_id, "status": "running"}})

    try:
        for attempt in range(max_iters + 1):
            # 1. Run Icarus Verilog compile & simulation
            sim = await asyncio.to_thread(run_iverilog_sim, current_rtl, tb_code, top_module, settings)
            sim_summary = (
                "Simulation passed"
                if sim.passed
                else ("Compile failed" if not sim.compiled else "Simulation check failed")
            )
            await record(
                phase=f"iter_{attempt}",
                tool_name="iverilog_sim",
                summary=f"{sim_summary} ({len(sim.errors)} error(s))",
                payload={
                    "compiled": sim.compiled,
                    "passed": sim.passed,
                    "errors": sim.errors[:10],
                    "warnings": sim.warnings[:10],
                    "stdout_tail": sim.stdout[-800:],
                },
                duration_ms=sim.duration_ms,
            )

            # 2. Run Yosys elaboration, latch check, and stats (skip only if syntax failed to compile)
            yosys = await asyncio.to_thread(run_yosys_check, current_rtl, top_module, settings)
            if attempt == 0:
                latches_before = yosys.latch_count
            latches_after = yosys.latch_count
            ys_summary = (
                f"Yosys clean ({yosys.cell_count} cells, {yosys.dff_count} DFFs, 0 latches)"
                if yosys.passed
                else f"Yosys flagged latches={yosys.latch_count}, problems={yosys.check_problems}, ok={yosys.ok}"
            )
            await record(
                phase=f"iter_{attempt}",
                tool_name="yosys_check",
                summary=ys_summary,
                payload={
                    "ok": yosys.ok,
                    "passed": yosys.passed,
                    "latch_count": yosys.latch_count,
                    "check_problems": yosys.check_problems,
                    "wire_count": yosys.wire_count,
                    "cell_count": yosys.cell_count,
                    "dff_count": yosys.dff_count,
                    "warnings": yosys.warnings[:10],
                },
                duration_ms=yosys.duration_ms,
            )

            if sim.passed and yosys.passed:
                passed = True
                iters_done = attempt
                break

            if attempt >= max_iters:
                iters_done = attempt
                break

            # 3. Hybrid RAG retrieval using real tool diagnostics + RTL context
            q_parts = sim.errors + yosys.warnings
            if yosys.latch_count > 0:
                q_parts.append("latch dlatch inferred always @* default missing assignment")
            if not sim.compiled:
                q_parts.append("syntax error missing semicolon iverilog")
            q_parts.append(task_name.replace("_", " "))
            # Include key structural tokens from RTL to boost domain-relevant playbooks
            if "posedge clk" in current_rtl and re_has_blocking(current_rtl):
                q_parts.append("blocking non-blocking shift register posedge clk")
            if "m_valid" in current_rtl and "m_ready" in current_rtl:
                q_parts.append("axi axis m_valid m_ready backpressure")
            if "do_wr" in current_rtl and "do_rd" in current_rtl:
                q_parts.append("fifo count simultaneous push pop")
            if "req[" in current_rtl:
                q_parts.append("priority encoder msb lsb req")
            if "prev" in current_rtl:
                q_parts.append("edge detector rising prev")
            if "S10" in current_rtl:
                q_parts.append("fsm sequence detector 101 overlap")
            if "sum" in current_rtl and ("a + b" in current_rtl or "cout" in current_rtl):
                q_parts.append("adder width truncation carry overflow sum")
            if "rst" in current_rtl and not sim.passed:
                q_parts.append("reset rst x propagation counter")

            t_rag = time.perf_counter()
            playbooks = retriever.search(" ".join(q_parts), top_k=3)
            rag_ms = (time.perf_counter() - t_rag) * 1000.0
            await record(
                phase=f"iter_{attempt}",
                tool_name="retrieve_kb",
                summary=f"Retrieved {len(playbooks)} playbook(s): {', '.join(p['id'] for p in playbooks)}",
                payload={"query_preview": " ".join(q_parts)[:240], "playbooks": playbooks},
                duration_ms=rag_ms,
            )

            # 4. Ask configured LLM/rule provider for a minimal patch
            t_patch = time.perf_counter()
            proposal = await provider.propose_patch(
                rtl_code=current_rtl,
                tb_code=tb_code,
                sim=sim,
                yosys=yosys,
                playbooks=playbooks,
                iteration=attempt + 1,
            )
            patch_ms = (time.perf_counter() - t_patch) * 1000.0
            step_diff = make_unified_diff(current_rtl, proposal.patched_rtl)
            changed = proposal.patched_rtl.strip() != current_rtl.strip()
            await record(
                phase=f"iter_{attempt + 1}",
                tool_name="propose_patch",
                summary=f"{proposal.provider}: {proposal.patch_strategy}",
                payload={
                    "diagnosis": proposal.diagnosis,
                    "patch_strategy": proposal.patch_strategy,
                    "changed": changed,
                    "diff": step_diff,
                    "prompt_tokens": proposal.prompt_tokens,
                    "completion_tokens": proposal.completion_tokens,
                },
                duration_ms=patch_ms,
            )
            if not changed:
                iters_done = attempt + 1
                break
            current_rtl = proposal.patched_rtl
            iters_done = attempt + 1

        total_ms = (time.perf_counter() - t_start) * 1000.0
        final_diff = make_unified_diff(rtl_code, current_rtl)
        db.update_run(
            run_id,
            status="completed",
            passed=1 if passed else 0,
            iterations=iters_done,
            final_rtl=current_rtl,
            unified_diff=final_diff,
            latches_before=latches_before,
            latches_after=latches_after,
            completed_at=time.time(),
            total_ms=round(total_ms, 2),
        )
        result = db.get_run(run_id) or {}
        if emit is not None:
            await emit({"type": "done", "data": result})
        return result

    except SandboxSecurityError as exc:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        await record(
            phase="security",
            tool_name="sandbox_guard",
            summary=str(exc),
            payload={"blocked": True, "reason": str(exc)},
            duration_ms=0.0,
        )
        db.update_run(
            run_id,
            status="failed",
            passed=0,
            error_message=str(exc),
            completed_at=time.time(),
            total_ms=round(total_ms, 2),
        )
        result = db.get_run(run_id) or {}
        if emit is not None:
            await emit({"type": "done", "data": result})
        return result

    except Exception as exc:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        db.update_run(
            run_id,
            status="failed",
            passed=0,
            error_message=str(exc),
            completed_at=time.time(),
            total_ms=round(total_ms, 2),
        )
        result = db.get_run(run_id) or {}
        if emit is not None:
            await emit({"type": "done", "data": result})
        return result


def re_has_blocking(rtl: str) -> bool:
    import re

    in_seq = False
    depth = 0
    for line in rtl.splitlines():
        if not in_seq and re.search(r"\balways(?:_ff)?\s*@\s*\(\s*posedge\b", line):
            in_seq = True
            depth = len(re.findall(r"\bbegin\b", line)) - len(re.findall(r"\bend\b", line))
            continue
        if in_seq:
            code_part = line.split("//", 1)[0]
            if not re.search(r"\b(?:if|else\s+if|for|while|localparam|parameter|integer)\b", code_part):
                if re.search(r"(?<![<>=!])=(?!=)", code_part):
                    return True
            depth += len(re.findall(r"\bbegin\b", code_part)) - len(re.findall(r"\bend\b", code_part))
            if depth <= 0:
                in_seq = False
    return False
