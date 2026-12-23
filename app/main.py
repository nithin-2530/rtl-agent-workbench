from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from benchmarks.tasks import TASKS, get_task

from .config import BASE_DIR, Settings
from .db import WorkbenchDB
from .llm_provider import LLMProvider
from .rag import HybridRetriever
from .worker import RunManager


class CreateRunRequest(BaseModel):
    task_id: str | None = None
    task_name: str = Field(default="custom_rtl", min_length=1, max_length=100)
    top_module: str = Field(default="", max_length=64)
    rtl_code: str = Field(default="", max_length=50000)
    tb_code: str = Field(default="", max_length=50000)
    max_iters: int | None = Field(default=None, ge=1, le=8)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


def create_app(
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    db = WorkbenchDB(cfg.db_path)
    retriever = HybridRetriever(cfg.kb_path)
    manager = RunManager(cfg, db, retriever, provider=provider)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await manager.start()
        try:
            yield
        finally:
            await manager.stop()

    app = FastAPI(title="RTL Agent Workbench", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.db = db
    app.state.retriever = retriever
    app.state.manager = manager

    static_index = BASE_DIR / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(static_index)

    @app.get("/api/v1/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "provider": manager.provider.name,
            "kb_docs": len(retriever.docs),
            "tools": {
                "iverilog": bool(cfg.iverilog_bin),
                "vvp": bool(cfg.vvp_bin),
                "yosys": bool(cfg.yosys_bin),
            },
        }

    @app.get("/api/v1/metrics")
    async def metrics() -> dict:
        return {
            **db.summary_metrics(),
            "provider": manager.provider.name,
            "kb_docs": len(retriever.docs),
            "benchmarks": len(TASKS),
        }

    @app.get("/api/v1/benchmarks")
    async def list_benchmarks() -> dict:
        return {"items": [t.to_dict() for t in TASKS]}

    @app.post("/api/v1/search")
    async def search_kb(req: SearchRequest) -> dict:
        return {"items": retriever.search(req.query, top_k=req.top_k)}

    @app.post("/api/v1/runs", status_code=202)
    async def create_run(req: CreateRunRequest) -> dict:
        if req.task_id:
            task = get_task(req.task_id)
            if not task:
                raise HTTPException(status_code=404, detail=f"Unknown benchmark task_id: {req.task_id}")
            task_name = task.id
            top_module = task.top_module
            rtl_code = task.rtl_code
            tb_code = task.tb_code
        else:
            if not (req.top_module and req.rtl_code and req.tb_code):
                raise HTTPException(
                    status_code=422,
                    detail="Provide either task_id or all of top_module, rtl_code, and tb_code.",
                )
            task_name = req.task_name
            top_module = req.top_module
            rtl_code = req.rtl_code
            tb_code = req.tb_code

        run_id = await manager.enqueue(
            task_name=task_name,
            top_module=top_module,
            rtl_code=rtl_code,
            tb_code=tb_code,
            max_iters=req.max_iters,
        )
        return {"run_id": run_id, "status": "queued", "stream_url": f"/api/v1/runs/{run_id}/stream"}

    @app.get("/api/v1/runs")
    async def list_runs(limit: int = Query(default=25, ge=1, le=100)) -> dict:
        return {"items": db.list_runs(limit=limit)}

    @app.get("/api/v1/runs/{run_id}")
    async def get_run(run_id: str) -> dict:
        run = db.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return run

    @app.get("/api/v1/runs/{run_id}/stream")
    async def stream_run(run_id: str) -> StreamingResponse:
        run = db.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        async def event_gen() -> AsyncIterator[str]:
            # Replay persisted steps first so reconnecting clients see complete history.
            current = db.get_run(run_id)
            if current:
                for step in current.get("steps", []):
                    yield f"data: {json.dumps({'type': 'step', 'data': step})}\n\n"
                if current["status"] in ("completed", "failed"):
                    yield f"data: {json.dumps({'type': 'done', 'data': current})}\n\n"
                    return

            sub = manager.subscribe(run_id)
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(sub.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") == "done":
                        break
            finally:
                manager.unsubscribe(run_id, sub)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    return app


app = create_app()
