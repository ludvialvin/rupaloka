"""Konfigurasi aplikasi berbasis environment variable.

Semua pengaturan dapat diubah tanpa menyentuh kode:

    RUPALOKA_PORT=9000
    RUPALOKA_API_TOKEN=rahasia
    RUPALOKA_MAX_UPLOAD_MB=50
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


@dataclass(frozen=True)
class Settings:
    """Pengaturan runtime yang tidak berubah selama proses hidup."""

    app_name: str = "Rupaloka"
    version: str = "0.4.0"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    # Batas unggahan
    max_upload_mb: int = 25
    max_pixels: int = 40_000_000

    # Keamanan
    api_token: str = ""
    rate_limit_per_min: int = 60
    rate_limit_burst: int = 20

    # Model & inferensi
    model_dir: Path = BASE_DIR / "models"
    onnx_threads: int = 0  # 0 = biarkan onnxruntime memutuskan
    prefer_gpu: bool = True

    # Keluaran
    default_format: str = "PNG"
    default_quality: int = 90

    # Pekerjaan latar (batch)
    job_workers: int = 2
    job_retention_minutes: int = 30

    # Penyimpanan hasil
    storage_path: Path = BASE_DIR / "data" / "store.db"
    storage_max_items: int = 500

    # Observabilitas
    log_level: str = "INFO"
    log_json: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_token)

    @property
    def superres_model(self) -> Path:
        return self.model_dir / "super-resolution-10.onnx"

    @property
    def background_model(self) -> Path:
        return self.model_dir / "u2netp.onnx"


def load_settings() -> Settings:
    return Settings(
        app_name=os.environ.get("RUPALOKA_APP_NAME", "Rupaloka"),
        version=os.environ.get("RUPALOKA_VERSION", "0.4.0"),
        host=os.environ.get("RUPALOKA_HOST", "127.0.0.1"),
        port=_int("RUPALOKA_PORT", 8000),
        max_upload_mb=_int("RUPALOKA_MAX_UPLOAD_MB", 25),
        max_pixels=_int("RUPALOKA_MAX_PIXELS", 40_000_000),
        api_token=os.environ.get("RUPALOKA_API_TOKEN", "").strip(),
        rate_limit_per_min=_int("RUPALOKA_RATE_LIMIT_PER_MIN", 60),
        rate_limit_burst=_int("RUPALOKA_RATE_LIMIT_BURST", 20),
        model_dir=_path("RUPALOKA_MODEL_DIR", BASE_DIR / "models"),
        onnx_threads=_int("RUPALOKA_ONNX_THREADS", 0),
        prefer_gpu=_bool("RUPALOKA_PREFER_GPU", True),
        default_format=os.environ.get("RUPALOKA_OUTPUT_FORMAT", "PNG").upper(),
        default_quality=_int("RUPALOKA_OUTPUT_QUALITY", 90),
        job_workers=max(1, _int("RUPALOKA_JOB_WORKERS", 2)),
        job_retention_minutes=_int("RUPALOKA_JOB_RETENTION_MINUTES", 30),
        storage_path=_path("RUPALOKA_STORAGE_PATH", BASE_DIR / "data" / "store.db"),
        storage_max_items=_int("RUPALOKA_STORAGE_MAX_ITEMS", 500),
        log_level=os.environ.get("RUPALOKA_LOG_LEVEL", "INFO").upper(),
        log_json=_bool("RUPALOKA_LOG_JSON", True),
    )


settings = load_settings()
