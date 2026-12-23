from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.db import WorkbenchDB  # noqa: E402
from app.eda_sandbox import SandboxSecurityError, run_iverilog_sim, run_yosys_check  # noqa: E402
from app.llm_provider import AzureOpenAIProvider, LocalRuleAgentProvider  # noqa: E402
from app.main import create_app  # noqa: E402
from app.rag import HybridRetriever  # noqa: E402
from benchmarks.tasks import get_task  # noqa: E402


class TestRTLAgentWorkbench(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Settings(db_path=str(Path(self.tmp.name) / "test.db"), max_iters=3)
        self.retriever = HybridRetriever(self.settings.kb_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_hybrid_rag_ranks_latch_playbook_first(self) -> None:
        hits = self.retriever.search("Yosys latch inferred dlatch missing default always @*", top_k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], "PB-01")
        self.assertGreater(hits[0]["rrf_score"], 0.0)

    def test_sandbox_blocks_system_tasks(self) -> None:
        with self.assertRaises(SandboxSecurityError):
            run_iverilog_sim('module m; initial $system("echo hi"); endmodule', "module tb; endmodule", "m", self.settings)
        with self.assertRaises(SandboxSecurityError):
            run_yosys_check('module m; initial $fopen("x.txt"); endmodule', "m", self.settings)
        with self.assertRaises(SandboxSecurityError):
            run_yosys_check("module m; endmodule", "bad;rm -rf /", self.settings)

    def test_real_iverilog_and_yosys_detect_latch(self) -> None:
        task = get_task("mux_latch")
        assert task is not None
        ys = run_yosys_check(task.rtl_code, task.top_module, self.settings)
        self.assertTrue(ys.ok)
        self.assertFalse(ys.passed)
        self.assertGreater(ys.latch_count, 0)

    def test_sqlite_persistence_roundtrip(self) -> None:
        db = WorkbenchDB(self.settings.db_path)
        rid = db.create_run("demo", "m", "local", "module m; endmodule", "module tb; endmodule", 3)
        db.add_step(rid, 0, "iter_0", "iverilog_sim", "Compile failed", {"errors": ["err"]}, 12.5)
        db.update_run(rid, status="completed", passed=1, iterations=1, total_ms=55.0)
        fetched = db.get_run(rid)
        assert fetched is not None
        self.assertEqual(fetched["passed"], 1)
        self.assertEqual(len(fetched["steps"]), 1)
        self.assertEqual(fetched["steps"][0]["tool_name"], "iverilog_sim")

    def test_azure_openai_provider_retries_429_and_parses_json(self) -> None:
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            self.assertEqual(request.headers.get("api-key"), "test-key")
            self.assertIn("/openai/deployments/gpt4o-mini/chat/completions", str(request.url))
            if attempts["count"] == 1:
                return httpx.Response(429, json={"error": "rate limited"})
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "diagnosis": "Missing default",
                                    "patch_strategy": "Add default branch",
                                    "patched_rtl": "module m; endmodule\n",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            }
            return httpx.Response(200, json=body)

        provider = AzureOpenAIProvider(
            endpoint="https://example.openai.azure.com",
            api_key="test-key",
            deployment="gpt4o-mini",
            base_backoff_sec=0.01,
            transport=httpx.MockTransport(handler),
        )
        task = get_task("mux_latch")
        assert task is not None
        sim = run_iverilog_sim(task.rtl_code, task.tb_code, task.top_module, self.settings)
        ys = run_yosys_check(task.rtl_code, task.top_module, self.settings)
        prop = asyncio.run(provider.propose_patch(task.rtl_code, task.tb_code, sim, ys, [], 1))
        self.assertEqual(attempts["count"], 2)
        self.assertEqual(prop.provider, "azure_openai")
        self.assertEqual(prop.prompt_tokens, 120)
        self.assertEqual(prop.patched_rtl.strip(), "module m; endmodule")

    def test_fastapi_end_to_end_run_and_sse_stream(self) -> None:
        app = create_app(settings=self.settings, provider=LocalRuleAgentProvider())
        with TestClient(app) as client:
            h = client.get("/api/v1/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.json()["tools"]["iverilog"])
            self.assertTrue(h.json()["tools"]["yosys"])

            s = client.post("/api/v1/search", json={"query": "blocking assignment shift register", "top_k": 2})
            self.assertEqual(s.status_code, 200)
            self.assertEqual(s.json()["items"][0]["id"], "PB-02")

            cr = client.post("/api/v1/runs", json={"task_id": "syntax_semi", "max_iters": 3})
            self.assertEqual(cr.status_code, 202)
            run_id = cr.json()["run_id"]

            # Read SSE stream until completion event
            events = []
            with client.stream("GET", f"/api/v1/runs/{run_id}/stream") as resp:
                self.assertEqual(resp.status_code, 200)
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        ev = json.loads(line[6:])
                        events.append(ev)
                        if ev.get("type") == "done":
                            break

            self.assertTrue(any(e["type"] == "done" for e in events))
            done = [e for e in events if e["type"] == "done"][-1]["data"]
            self.assertEqual(done["passed"], 1)
            self.assertIn("+    assign ab = a & b;", done["unified_diff"])

            # Verify metrics endpoint reflects completed run
            m = client.get("/api/v1/metrics")
            self.assertEqual(m.status_code, 200)
            self.assertGreaterEqual(m.json()["passed_runs"], 1)


if __name__ == "__main__":
    unittest.main()
