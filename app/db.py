from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class WorkbenchDB:
    """Thread-safe WAL SQLite store for agent runs and tool trace steps."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        id TEXT PRIMARY KEY,
                        task_name TEXT NOT NULL,
                        top_module TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        status TEXT NOT NULL,
                        original_rtl TEXT NOT NULL,
                        testbench TEXT NOT NULL,
                        final_rtl TEXT,
                        unified_diff TEXT,
                        passed INTEGER NOT NULL DEFAULT 0,
                        iterations INTEGER NOT NULL DEFAULT 0,
                        max_iters INTEGER NOT NULL DEFAULT 4,
                        latches_before INTEGER,
                        latches_after INTEGER,
                        error_message TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        completed_at REAL,
                        total_ms REAL
                    );

                    CREATE TABLE IF NOT EXISTS trace_steps (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        step_idx INTEGER NOT NULL,
                        phase TEXT NOT NULL,
                        tool_name TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        duration_ms REAL NOT NULL,
                        created_at REAL NOT NULL,
                        FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_trace_run ON trace_steps(run_id, step_idx);
                    CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def create_run(
        self,
        task_name: str,
        top_module: str,
        provider: str,
        original_rtl: str,
        testbench: str,
        max_iters: int,
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO runs (
                        id, task_name, top_module, provider, status,
                        original_rtl, testbench, max_iters, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)
                    """,
                    (run_id, task_name, top_module, provider, original_rtl, testbench, max_iters, now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return run_id

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [run_id]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(f"UPDATE runs SET {cols} WHERE id = ?", vals)
                conn.commit()
            finally:
                conn.close()

    def add_step(
        self,
        run_id: str,
        step_idx: int,
        phase: str,
        tool_name: str,
        summary: str,
        payload: dict[str, Any],
        duration_ms: float,
    ) -> dict[str, Any]:
        now = time.time()
        payload_json = json.dumps(payload, ensure_ascii=True)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO trace_steps (
                        run_id, step_idx, phase, tool_name, summary,
                        payload_json, duration_ms, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, step_idx, phase, tool_name, summary, payload_json, duration_ms, now),
                )
                conn.commit()
            finally:
                conn.close()
        return {
            "run_id": run_id,
            "step_idx": step_idx,
            "phase": phase,
            "tool_name": tool_name,
            "summary": summary,
            "payload": payload,
            "duration_ms": round(duration_ms, 2),
            "created_at": now,
        }

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, task_name, top_module, provider, status, passed,
                           iterations, max_iters, latches_before, latches_after,
                           created_at, completed_at, total_ms
                    FROM runs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
                if not row:
                    return None
                run = dict(row)
                steps = conn.execute(
                    """
                    SELECT step_idx, phase, tool_name, summary, payload_json, duration_ms, created_at
                    FROM trace_steps
                    WHERE run_id = ?
                    ORDER BY step_idx ASC
                    """,
                    (run_id,),
                ).fetchall()
                run["steps"] = [
                    {
                        "step_idx": s["step_idx"],
                        "phase": s["phase"],
                        "tool_name": s["tool_name"],
                        "summary": s["summary"],
                        "payload": json.loads(s["payload_json"]),
                        "duration_ms": round(s["duration_ms"], 2),
                        "created_at": s["created_at"],
                    }
                    for s in steps
                ]
                return run
            finally:
                conn.close()

    def summary_metrics(self) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_runs,
                        SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_runs,
                        SUM(CASE WHEN passed = 1 THEN 1 ELSE 0 END) AS passed_runs,
                        SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_runs,
                        AVG(CASE WHEN status = 'completed' THEN total_ms END) AS avg_ms,
                        AVG(CASE WHEN passed = 1 THEN iterations END) AS avg_iters
                    FROM runs
                    """
                ).fetchone()
                return {
                    "total_runs": row["total_runs"] or 0,
                    "completed_runs": row["completed_runs"] or 0,
                    "passed_runs": row["passed_runs"] or 0,
                    "failed_runs": row["failed_runs"] or 0,
                    "avg_ms": round(row["avg_ms"], 2) if row["avg_ms"] is not None else 0.0,
                    "avg_iters": round(row["avg_iters"], 2) if row["avg_iters"] is not None else 0.0,
                }
            finally:
                conn.close()
