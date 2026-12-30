"""Fixture bersama untuk rangkaian tes Rupaloka.

Menyediakan:
- ``client``   : fastapi.testclient.TestClient untuk app utama,
- ``h``        : modul helper pembangun gambar (tests.helpers),
- ``wait_job`` : penunggu pekerjaan latar sampai status terminal.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import settings as app_settings
from app.main import app
from app.security import rate_limiter
from tests import helpers

TERMINAL_STATUSES = {"done", "error"}


def _existing_tokens() -> set[str]:
    """Token hasil tersimpan yang sudah ada sebelum rangkaian tes berjalan."""
    path = app_settings.storage_path
    if not path.exists():
        return set()
    with sqlite3.connect(path) as conn:
        try:
            return {row[0] for row in conn.execute("SELECT token FROM results")}
        except sqlite3.Error:
            return set()


@pytest.fixture(scope="session")
def _baseline_store_tokens() -> set[str]:
    return _existing_tokens()


@pytest.fixture(autouse=True)
def _store_hygiene(_baseline_store_tokens: set[str]):
    """Hapus baris baru pada data/store.db agar tes tidak meninggalkan sampah."""
    yield
    path = app_settings.storage_path
    if not path.exists():
        return
    new_tokens = _existing_tokens() - _baseline_store_tokens
    if not new_tokens:
        return
    with sqlite3.connect(path) as conn:
        conn.executemany("DELETE FROM results WHERE token = ?", [(t,) for t in new_tokens])
        conn.commit()


@pytest.fixture()
def client() -> TestClient:
    """Klien HTTP in-process untuk aplikasi FastAPI."""
    return TestClient(app)


@pytest.fixture()
def h():
    """Akses mudah ke pembangun gambar uji."""
    return helpers


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Kuota laju bersifat global; kosongkan agar tes tidak saling mengganggu."""
    rate_limiter.reset()
    yield
    rate_limiter.reset()


@pytest.fixture()
def wait_job() -> Callable[..., dict[str, Any]]:
    """Kembalikan fungsi penunggu: poll /api/jobs/{id} sampai done/error."""

    def _wait(client: TestClient, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
        deadline = time.time() + timeout
        payload: dict[str, Any] = {}
        while time.time() < deadline:
            response = client.get(f"/api/jobs/{job_id}")
            assert response.status_code == 200, response.text
            payload = response.json()
            if payload["status"] in TERMINAL_STATUSES:
                return payload
            time.sleep(0.05)
        raise AssertionError(f"Pekerjaan {job_id} tidak selesai dalam {timeout}s: {payload}")

    return _wait
