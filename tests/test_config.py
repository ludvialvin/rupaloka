"""Tes konfigurasi berbasis environment variable (RUPALOKA_*)."""

from __future__ import annotations

import dataclasses

import pytest

from app.config import BASE_DIR, Settings, load_settings


@pytest.fixture()
def clean_env(monkeypatch):
    """Hapus semua variabel RUPALOKA_* agar tes tidak terpengaruh lingkungan."""
    import os

    for key in list(os.environ):
        if key.startswith("RUPALOKA_"):
            monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_defaults_without_env(clean_env) -> None:
    settings = load_settings()
    assert settings.app_name == "Rupaloka"
    # Versi dibaca dari default dataclass, bukan dipatok, agar tidak rapuh saat rilis baru.
    assert settings.version == Settings().version
    assert settings.port == 8000
    assert settings.host == "127.0.0.1"
    assert settings.max_upload_mb == 25
    assert settings.default_format == "PNG"
    assert settings.default_quality == 90
    assert settings.log_level == "INFO"
    assert settings.auth_enabled is False
    assert settings.job_workers >= 1
    assert settings.storage_path == BASE_DIR / "data" / "store.db"
    assert settings.model_dir == BASE_DIR / "models"


def test_env_overrides_are_read(clean_env) -> None:
    clean_env.setenv("RUPALOKA_MAX_UPLOAD_MB", "50")
    clean_env.setenv("RUPALOKA_PORT", "9999")
    clean_env.setenv("RUPALOKA_API_TOKEN", "abc")
    clean_env.setenv("RUPALOKA_RATE_LIMIT_PER_MIN", "5")
    clean_env.setenv("RUPALOKA_OUTPUT_FORMAT", "webp")
    clean_env.setenv("RUPALOKA_OUTPUT_QUALITY", "42")
    clean_env.setenv("RUPALOKA_LOG_LEVEL", "debug")
    clean_env.setenv("RUPALOKA_PREFER_GPU", "false")

    settings = load_settings()
    assert settings.max_upload_mb == 50
    assert settings.port == 9999
    assert settings.api_token == "abc"
    assert settings.auth_enabled is True
    assert settings.rate_limit_per_min == 5
    assert settings.default_format == "WEBP"  # selalu huruf besar
    assert settings.default_quality == 42
    assert settings.log_level == "DEBUG"
    assert settings.prefer_gpu is False


def test_invalid_int_falls_back_to_default(clean_env) -> None:
    clean_env.setenv("RUPALOKA_PORT", "bukan-angka")
    clean_env.setenv("RUPALOKA_MAX_UPLOAD_MB", "")
    settings = load_settings()
    assert settings.port == 8000
    assert settings.max_upload_mb == 25


def test_path_env_is_expanded_and_resolved(clean_env, tmp_path) -> None:
    clean_env.setenv("RUPALOKA_MODEL_DIR", str(tmp_path / "model"))
    clean_env.setenv("RUPALOKA_STORAGE_PATH", str(tmp_path / "hasil.db"))
    settings = load_settings()
    assert settings.model_dir == (tmp_path / "model").resolve()
    assert settings.storage_path == (tmp_path / "hasil.db").resolve()
    assert settings.superres_model == settings.model_dir / "super-resolution-10.onnx"
    assert settings.background_model == settings.model_dir / "u2netp.onnx"


def test_bool_parsing_accepts_common_truthy_values(clean_env) -> None:
    for value in ("1", "true", "TRUE", "yes", "on"):
        clean_env.setenv("RUPALOKA_LOG_JSON", value)
        assert load_settings().log_json is True
    for value in ("0", "false", "no", "off", "ngawur"):
        clean_env.setenv("RUPALOKA_LOG_JSON", value)
        assert load_settings().log_json is False


def test_job_workers_minimum_is_one(clean_env) -> None:
    clean_env.setenv("RUPALOKA_JOB_WORKERS", "0")
    assert load_settings().job_workers == 1
    clean_env.setenv("RUPALOKA_JOB_WORKERS", "4")
    assert load_settings().job_workers == 4


# --------------------------------------------------------------------------
# Properti turunan
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mb,expected", [(1, 1024 * 1024), (25, 25 * 1024 * 1024), (0, 0)])
def test_max_upload_bytes_math(mb: int, expected: int) -> None:
    assert Settings(max_upload_mb=mb).max_upload_bytes == expected


def test_auth_enabled_property() -> None:
    assert Settings(api_token="").auth_enabled is False
    assert Settings(api_token="x").auth_enabled is True


def test_settings_is_frozen() -> None:
    settings = Settings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.port = 1  # type: ignore[misc]


def test_model_paths_follow_model_dir(tmp_path) -> None:
    settings = Settings(model_dir=tmp_path)
    assert settings.superres_model == tmp_path / "super-resolution-10.onnx"
    assert settings.background_model == tmp_path / "u2netp.onnx"


def test_module_level_settings_matches_defaults() -> None:
    from app.config import settings

    assert isinstance(settings, Settings)
    # Versi dibaca dari default dataclass, bukan dipatok, agar tidak rapuh saat rilis baru.
    assert settings.version == Settings().version


# --------------------------------------------------------------------------
# Endpoint /api/health mengekspos konfigurasi
# --------------------------------------------------------------------------


def test_health_exposes_runtime_config(client) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["version"]
    assert body["model_ready"] is True
    assert body["model_checksum_ok"] is True
    assert body["background_model_ready"] is True
    assert body["auth_enabled"] is False
    assert body["rate_limit_per_min"] > 0
    assert body["max_upload_mb"] > 0
    assert "CPUExecutionProvider" in body["providers"]


def test_metrics_endpoint_shape(client) -> None:
    client.get("/api/health")  # pastikan ada minimal satu permintaan tercatat
    body = client.get("/api/metrics").json()
    assert body["uptime_seconds"] >= 0
    assert isinstance(body["counters"], dict)
    assert body["counters"].get("http.requests", 0) > 0
    assert isinstance(body["latency"], dict)
    assert "jobs" in body
    assert body["jobs"]["total"] >= 0
    assert "sessions" in body["jobs"]["cache"]
