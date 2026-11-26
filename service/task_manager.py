from __future__ import annotations

import asyncio

from .job_store import JobStore
from .orchestrator import JobOrchestrator


class JobTaskManager:
    def __init__(self, store: JobStore, orchestrator: JobOrchestrator):
        self._store = store
        self._orchestrator = orchestrator
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        if self._worker_task is None:
            return
        self._worker_task.cancel()
        try:
            await self._worker_task
        except asyncio.CancelledError:
            pass
        self._worker_task = None

    async def submit(self, job_id: str) -> None:
        await self._queue.put(job_id)

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await asyncio.to_thread(self._orchestrator.process, job_id)
            finally:
                self._queue.task_done()
