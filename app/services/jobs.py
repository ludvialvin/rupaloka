"""Antrean pekerjaan latar (batch) dengan pelaporan progres dan hasil ZIP."""

from __future__ import annotations

import io
import logging
import threading
import time
import uuid
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from app import logging_setup
from app.config import settings

logger = logging.getLogger("rupaloka.jobs")

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_ERROR = "error"


@dataclass
class Job:
    id: str
    kind: str
    total: int
    status: str = STATUS_PENDING
    completed: int = 0
    message: str = ""
    error: str = ""
    result: bytes | None = None
    result_name: str = "hasil.zip"
    result_mime: str = "application/zip"
    items: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    @property
    def progress(self) -> float:
        if self.total <= 0:
            return 0.0
        return round(min(1.0, self.completed / self.total), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": self.progress,
            "completed": self.completed,
            "total": self.total,
            "message": self.message,
            "error": self.error,
            "result_name": self.result_name,
            "result_mime": self.result_mime,
            "result_bytes": len(self.result) if self.result else 0,
            "items": self.items,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }


class JobStore:
    """Menyimpan pekerjaan di memori dan menjalankannya di thread pool."""

    def __init__(self, max_workers: int | None = None, retention_minutes: int | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers or settings.job_workers, thread_name_prefix="rupaloka-job"
        )
        self.retention = (retention_minutes or settings.job_retention_minutes) * 60

    # ---------------- API ----------------

    def create(self, kind: str, total: int, items: list[dict[str, Any]] | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, total=total, items=items or [])
        with self._lock:
            self._jobs[job.id] = job
        self._cleanup()
        return job

    def submit(
        self,
        job: Job,
        worker: Callable[[Job], None],
        on_error: Callable[[Job, Exception], None] | None = None,
    ) -> Job:
        """Jalankan `worker(job)` di latar belakang."""

        def run() -> None:
            job.status = STATUS_RUNNING
            job.updated_at = time.time()
            try:
                worker(job)
                job.status = STATUS_DONE
                job.message = job.message or "Selesai"
            except Exception as exc:  # noqa: BLE001
                logger.exception("Job %s gagal", job.id)
                job.status = STATUS_ERROR
                job.error = str(exc)
                job.message = "Gagal"
                if on_error:
                    on_error(job, exc)
            finally:
                job.updated_at = time.time()
                job.finished_at = time.time()

        self._executor.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job: Job, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = time.time()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                job.to_dict() for job in sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            ]

    def _cleanup(self) -> None:
        """Buang pekerjaan lama agar memori tidak membengkak."""
        cutoff = time.time() - self.retention
        with self._lock:
            stale = [jid for jid, job in self._jobs.items() if job.finished_at and job.finished_at < cutoff]
            for jid in stale:
                self._jobs.pop(jid, None)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


# Simpanan global yang dipakai router API.
job_store = JobStore()


def zip_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    """Bangun arsip ZIP dari daftar (nama, isi)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return buffer.getvalue()


def log_job_start(job: Job) -> None:
    logging_setup.log_event(logger, "job_started", job_id=job.id, kind=job.kind, total=job.total)
