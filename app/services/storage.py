"""Penyimpanan hasil opsional (SQLite) dengan tautan berbagi."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings


@dataclass
class StoredItem:
    id: str
    token: str
    name: str
    mime: str
    size: int
    created_at: float
    expires_at: float | None


class ResultStore:
    """Penyimpanan sederhana berbasis SQLite (aman untuk akses multi-thread)."""

    def __init__(self, path: Path | None = None, max_items: int | None = None) -> None:
        self.path = path or settings.storage_path
        self.max_items = max_items or settings.storage_max_items
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS results (
                    id TEXT PRIMARY KEY,
                    token TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    mime TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    data BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS presets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    steps TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gen_datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    images TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gen_models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    # ---------------- Hasil gambar ----------------

    def save(
        self,
        data: bytes,
        name: str,
        mime: str,
        ttl_minutes: int | None = None,
    ) -> StoredItem:
        item_id = uuid.uuid4().hex[:12]
        token = uuid.uuid4().hex[:20]
        now = time.time()
        expires = now + ttl_minutes * 60 if ttl_minutes else None
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO results (id, token, name, mime, size, data, created_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (item_id, token, name, mime, len(data), data, now, expires),
            )
            conn.commit()
            self._enforce_limit(conn)
        return StoredItem(item_id, token, name, mime, len(data), now, expires)

    def get_by_token(self, token: str) -> sqlite3.Row | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, token, name, mime, size, data, created_at, expires_at "
                "FROM results WHERE token = ?",
                (token,),
            ).fetchone()
        if row is None:
            return None
        if row["expires_at"] and row["expires_at"] < time.time():
            self.delete(token)
            return None
        return row

    def delete(self, token: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM results WHERE token = ?", (token,))
            conn.commit()
            return cur.rowcount > 0

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(size), 0) AS total FROM results"
            ).fetchone()
        return {"items": rows["n"], "bytes": rows["total"], "path": str(self.path)}

    def _enforce_limit(self, conn: sqlite3.Connection) -> None:
        """Buang item terlama bila melebihi batas."""
        count = conn.execute("SELECT COUNT(*) AS n FROM results").fetchone()["n"]
        if count <= self.max_items:
            return
        excess = count - self.max_items
        conn.execute(
            "DELETE FROM results WHERE id IN (SELECT id FROM results ORDER BY created_at ASC LIMIT ?)",
            (excess,),
        )
        conn.commit()

    # ---------------- Preset pipeline ----------------

    def save_preset(
        self, name: str, steps: list[dict[str, Any]], preset_id: str | None = None
    ) -> dict[str, Any]:
        import json

        pid = preset_id or uuid.uuid4().hex[:10]
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO presets (id, name, steps, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, steps=excluded.steps",
                (pid, name, json.dumps(steps), now),
            )
            conn.commit()
        return {"id": pid, "name": name, "steps": steps, "created_at": now}

    def list_presets(self) -> list[dict[str, Any]]:
        import json

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, steps, created_at FROM presets ORDER BY created_at DESC"
            ).fetchall()
        return [
            {"id": r["id"], "name": r["name"], "steps": json.loads(r["steps"]), "created_at": r["created_at"]}
            for r in rows
        ]

    def get_preset(self, preset_id: str) -> dict[str, Any] | None:
        import json

        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, steps, created_at FROM presets WHERE id = ?", (preset_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "steps": json.loads(row["steps"]),
            "created_at": row["created_at"],
        }

    def delete_preset(self, preset_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM presets WHERE id = ?", (preset_id,))
            conn.commit()
            return cur.rowcount > 0

    # ---------------- Dataset & model generatif ----------------

    def save_dataset(self, name: str, images: list[bytes], dataset_id: str | None = None) -> dict[str, Any]:
        did = dataset_id or uuid.uuid4().hex[:10]
        record = {
            "id": did,
            "name": name.strip()[:80] or "Dataset saya",
            "images": [base64.b64encode(data).decode("ascii") for data in images],
            "created_at": time.time(),
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO gen_datasets (id, name, images, created_at) VALUES (?, ?, ?, ?)",
                (did, record["name"], json.dumps(record["images"]), record["created_at"]),
            )
            conn.commit()
        return {"id": did, "name": record["name"], "count": len(images), "created_at": record["created_at"]}

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, images, created_at FROM gen_datasets ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "id": r["id"],
                "name": r["name"],
                "count": len(json.loads(r["images"])),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_dataset_images(self, dataset_id: str) -> list[bytes] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT images FROM gen_datasets WHERE id = ?", (dataset_id,)).fetchone()
        if row is None:
            return None
        return [base64.b64decode(item) for item in json.loads(row["images"])]

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM gen_datasets WHERE id = ?", (dataset_id,))
            conn.commit()
            return cur.rowcount > 0

    def save_model(self, model_id: str, name: str, payload: str, created_at: float) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO gen_models (id, name, payload, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, payload=excluded.payload",
                (model_id, name, payload, created_at),
            )
            conn.commit()

    def list_models(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, payload, created_at FROM gen_models ORDER BY created_at DESC"
            ).fetchall()
        result = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except (ValueError, TypeError):
                continue
            result.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "created_at": row["created_at"],
                    "summary": {k: payload.get(k) for k in ("samples", "grid_w", "grid_h", "cell")},
                }
            )
        return result

    def get_model_payload(self, model_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM gen_models WHERE id = ?", (model_id,)).fetchone()
        return row["payload"] if row else None

    def delete_model(self, model_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM gen_models WHERE id = ?", (model_id,))
            conn.commit()
            return cur.rowcount > 0


# Simpanan global.
result_store = ResultStore()


def to_data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
