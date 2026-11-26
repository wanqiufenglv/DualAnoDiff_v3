from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import Branch, JobStatus


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    branch: Branch
    request: Dict[str, Any]
    status: JobStatus = JobStatus.queued
    created_at: str = field(default_factory=utc_now)
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    error: Optional[str] = None
    logs: List[str] = field(default_factory=list)


class JobStore:
    def __init__(self, jobs_root: Path):
        self._jobs_root = jobs_root
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create(self, branch: Branch, request: Dict[str, Any]) -> JobRecord:
        with self._lock:
            job_id = uuid.uuid4().hex
            job = JobRecord(job_id=job_id, branch=branch, request=request)
            self._jobs[job_id] = job
            self._write_status(job)
            return job

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def set_status(self, job_id: str, status: JobStatus) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = status
            if status == JobStatus.running:
                job.started_at = utc_now()
            if status in (JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled):
                job.ended_at = utc_now()
            self._write_status(job)

    def set_error(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.error = error
            self._write_status(job)

    def append_log(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.logs.append(message)
            self._write_status(job)

    def as_dict(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs[job_id]
            return asdict(job)

    def update_request(self, job_id: str, request: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.request = request
            self._write_status(job)

    def job_dir(self, job_id: str) -> Path:
        path = self._jobs_root / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_status(self, job: JobRecord) -> None:
        job_dir = self.job_dir(job.job_id)
        status_file = job_dir / "status.json"
        status_file.write_text(json.dumps(asdict(job), indent=2, ensure_ascii=False), encoding="utf-8")
