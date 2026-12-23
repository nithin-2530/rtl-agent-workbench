from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import run_debug_loop  # noqa: E402
from app.config import Settings  # noqa: E402
from app.db import WorkbenchDB  # noqa: E402
from app.eda_sandbox import run_iverilog_sim, run_yosys_check  # noqa: E402
from app.llm_provider import LocalRuleAgentProvider  # noqa: E402
from app.rag import HybridRetriever  # noqa: E402
from benchmarks.tasks import TASKS  # noqa: E402


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(db_path=str(Path(tmp) / "eval.db"), max_iters=3)
        db = WorkbenchDB(settings.db_path)
        retriever = HybridRetriever(settings.kb_path)
        provider = LocalRuleAgentProvider()

        baseline_pass = 0
        pass_at_1 = 0
        pass_at_3 = 0
        latches_eliminated = 0
        iters_list: list[int] = []
        latencies_ms: list[float] = []
        details: list[dict] = []

        print(f"Tools: iverilog={settings.iverilog_bin} | yosys={settings.yosys_bin}")
        print(f"Running {len(TASKS)} benchmarks (max_iters=3)...\n")

        for task in TASKS:
            base_sim = run_iverilog_sim(task.rtl_code, task.tb_code, task.top_module, settings)
            base_ys = run_yosys_check(task.rtl_code, task.top_module, settings)
            base_ok = base_sim.passed and base_ys.passed
            if base_ok:
                baseline_pass += 1

            run_id = db.create_run(
                task_name=task.id,
                top_module=task.top_module,
                provider=provider.name,
                original_rtl=task.rtl_code,
                testbench=task.tb_code,
                max_iters=3,
            )
            result = await run_debug_loop(
                run_id=run_id,
                task_name=task.id,
                top_module=task.top_module,
                rtl_code=task.rtl_code,
                tb_code=task.tb_code,
                max_iters=3,
                settings=settings,
                db=db,
                retriever=retriever,
                provider=provider,
            )

            ok = bool(result.get("passed"))
            iters = int(result.get("iterations", 0))
            total_ms = float(result.get("total_ms", 0.0))
            lb = int(result.get("latches_before") or 0)
            la = int(result.get("latches_after") or 0)
            if ok and iters <= 1:
                pass_at_1 += 1
            if ok and iters <= 3:
                pass_at_3 += 1
            if lb > la:
                latches_eliminated += (lb - la)
            iters_list.append(iters)
            latencies_ms.append(total_ms)

            status = "PASS" if ok else "FAIL"
            print(
                f"  [{status}] {task.id:16s} | baseline={base_ok!s:5s} "
                f"| iters={iters} | latches={lb}->{la} | {total_ms:6.1f} ms"
            )
            details.append(
                {
                    "task_id": task.id,
                    "bug_category": task.bug_category,
                    "baseline_passed": base_ok,
                    "baseline_sim_compiled": base_sim.compiled,
                    "baseline_sim_passed": base_sim.passed,
                    "baseline_yosys_latches": base_ys.latch_count,
                    "agent_passed": ok,
                    "iterations": iters,
                    "latches_before": lb,
                    "latches_after": la,
                    "total_ms": round(total_ms, 2),
                }
            )

        summary = {
            "total_tasks": len(TASKS),
            "baseline_pass": baseline_pass,
            "pass_at_1": pass_at_1,
            "pass_at_3": pass_at_3,
            "latches_eliminated": latches_eliminated,
            "avg_iters": round(float(np.mean(iters_list)), 2),
            "median_ms": round(float(np.median(latencies_ms)), 2),
            "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "details": details,
        }

        out_path = ROOT / "eval" / "eval_results.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\n--- Evaluation Summary ---")
        print(f"Baseline pass:      {baseline_pass}/{len(TASKS)}")
        print(f"Agent pass@1:       {pass_at_1}/{len(TASKS)}")
        print(f"Agent pass@3:       {pass_at_3}/{len(TASKS)}")
        print(f"Latches eliminated: {latches_eliminated}")
        print(f"Avg iterations:     {summary['avg_iters']}")
        print(f"Median / p95 time:  {summary['median_ms']} ms / {summary['p95_ms']} ms")
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
