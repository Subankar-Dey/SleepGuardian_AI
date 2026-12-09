from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "Queued for local processing"
    result: dict[str, Any] | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, progress: float, message: str) -> None:
        with self.lock:
            self.progress = max(0, min(1, float(progress)))
            self.message = str(message)
            self.status = "running"


_jobs: dict[str, Job] = {}
_jobs_lock = threading.RLock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sleepguardian-analysis")


def submit(work: Callable[[Callable[[float, str], None]], dict[str, Any]]) -> Job:
    job = Job(id=uuid.uuid4().hex)
    with _jobs_lock:
        _jobs[job.id] = job

    def run() -> None:
        job.update(0, "Starting local analysis")
        try:
            result = work(job.update)
            with job.lock:
                job.result = result
                job.progress = 1
                job.status = "completed"
                job.message = "Analysis complete"
        except Exception as exc:
            with job.lock:
                job.error = str(exc)
                job.status = "failed"
                job.message = "Analysis failed"

    _executor.submit(run)
    return job


def get_job(job_id: str) -> Job | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def status(job: Job) -> dict[str, Any]:
    with job.lock:
        return {"id": job.id, "status": job.status, "progress": job.progress,
                "message": job.message, "error": job.error,
                "result_available": job.result is not None}
