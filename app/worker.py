from __future__ import annotations

import asyncio
from typing import Any

from .agent import run_debug_loop
from .config import Settings
from .db import WorkbenchDB
from .llm_provider import LLMProvider, create_provider
from .rag import HybridRetriever


class RunManager:
    """Bounded async job queue executing RTL debug runs and fanning out SSE events."""

    def __init__(
        self,
        settings: Settings,
        db: WorkbenchDB,
        retriever: HybridRetriever,
        provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.retriever = retriever
        self.provider = provider or create_provider(settings)
        self._queue: asyncio.Queue[tuple[str, str, str, str, str, int]] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for i in range(max(1, self.settings.max_workers)):
            self._workers.append(asyncio.create_task(self._worker_loop(i)))

    async def stop(self) -> None:
        for task in self._workers:
            task.cancel()
        for task in self._workers:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._workers.clear()
        self._started = False

    def subscribe(self, run_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.setdefault(run_id, []).append(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(run_id)
        if subs and q in subs:
            subs.remove(q)
            if not subs:
                self._subscribers.pop(run_id, None)

    async def _broadcast(self, run_id: str, event: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(run_id, [])):
            await q.put(event)

    async def enqueue(
        self,
        task_name: str,
        top_module: str,
        rtl_code: str,
        tb_code: str,
        max_iters: int | None = None,
    ) -> str:
        iters = max_iters if max_iters is not None else self.settings.max_iters
        run_id = self.db.create_run(
            task_name=task_name,
            top_module=top_module,
            provider=self.provider.name,
            original_rtl=rtl_code,
            testbench=tb_code,
            max_iters=iters,
        )
        await self._queue.put((run_id, task_name, top_module, rtl_code, tb_code, iters))
        return run_id

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            run_id, task_name, top_module, rtl_code, tb_code, max_iters = await self._queue.get()
            try:
                async def emit(ev: dict[str, Any]) -> None:
                    await self._broadcast(run_id, ev)

                await run_debug_loop(
                    run_id=run_id,
                    task_name=task_name,
                    top_module=top_module,
                    rtl_code=rtl_code,
                    tb_code=tb_code,
                    max_iters=max_iters,
                    settings=self.settings,
                    db=self.db,
                    retriever=self.retriever,
                    provider=self.provider,
                    emit=emit,
                )
            finally:
                self._queue.task_done()
