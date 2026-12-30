"""Tes layanan model: superres (ONNX) dan bgremove (U^2-Net)."""

from __future__ import annotations

import asyncio
import io

import numpy as np
import pytest
from PIL import Image

from app.services import bgremove, superres
from tests import helpers

# --------------------------------------------------------------------------
# Konstanta & verifikasi model
# --------------------------------------------------------------------------


def test_scale_is_three() -> None:
    assert superres.SCALE == 3
    assert superres.NATIVE_PATCH == 224
    assert superres.OUT_PATCH == 672


def test_verify_model_ok_for_downloaded_model() -> None:
    ok, message = superres.verify_model()
    assert ok is True
    assert message == "ok"


def test_verify_model_reports_missing_file(tmp_path) -> None:
    missing = tmp_path / "tidak-ada.onnx"
    ok, message = superres.verify_model(missing)
    assert ok is False
    assert "tidak ditemukan" in message
    assert str(missing) in message


def test_verify_model_detects_checksum_mismatch(tmp_path) -> None:
    fake = tmp_path / "palsu.onnx"
    fake.write_bytes(b"bukan model sebenarnya")
    ok, message = superres.verify_model(fake)
    assert ok is False
    assert "Checksum" in message


def test_model_sha256_matches_constant() -> None:
    assert superres.model_sha256(superres.settings.superres_model) == superres.EXPECTED_SHA256


def test_get_session_raises_when_model_missing(monkeypatch, tmp_path) -> None:
    # Kosongkan cache agar sesi benar-benar dibangun ulang.
    monkeypatch.setattr(superres, "_sessions", {})
    monkeypatch.setattr(superres, "settings", superres.settings.__class__(model_dir=tmp_path))
    with pytest.raises(FileNotFoundError, match="Model tidak ditemukan"):
        superres.get_session()


# --------------------------------------------------------------------------
# Cache sesi & provider
# --------------------------------------------------------------------------


def test_session_is_cached() -> None:
    first = superres.get_session()
    second = superres.get_session()
    assert first is second


def test_session_cache_info_reports_entry() -> None:
    superres.get_session()
    info = superres.session_cache_info()
    assert info["sessions"] >= 1
    assert all(":" in key for key in info["keys"])


def test_active_providers_includes_cpu() -> None:
    providers = superres.active_providers()
    assert providers
    assert "CPUExecutionProvider" in providers


# --------------------------------------------------------------------------
# Upscale
# --------------------------------------------------------------------------


def test_upscale_triples_dimensions() -> None:
    out = superres.upscale(helpers.gradient(32, 24))
    assert out.size == (96, 72)
    assert out.mode == "RGB"


def test_upscale_one_pixel_pads_to_three() -> None:
    out = superres.upscale(helpers.solid(1, 1, (40, 90, 160)))
    assert out.size == (3, 3)
    assert out.mode == "RGB"


def test_upscale_reports_progress() -> None:
    calls: list[tuple[int, int]] = []
    superres.upscale(helpers.gradient(24, 16), progress=lambda d, t: calls.append((d, t)))
    assert calls
    assert calls[-1][0] == calls[-1][1]  # tile terakhir = total


def test_upscale_with_sharpen_returns_rgb() -> None:
    out = superres.upscale(helpers.gradient(20, 20), sharpen=True)
    assert out.size == (60, 60)
    assert out.mode == "RGB"


def test_upscale_async_matches_sync_size() -> None:
    out = asyncio.run(superres.upscale_async(helpers.gradient(16, 12)))
    assert out.size == (48, 36)


def test_run_in_pool_executes_callable() -> None:
    assert asyncio.run(superres.run_in_pool(lambda a, b: a + b, 2, b=3)) == 5


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------


def test_benchmark_returns_timings_and_providers() -> None:
    result = superres.benchmark(repeats=1)
    assert result["repeats"] == 1
    assert result["avg_seconds"] > 0
    assert result["min_seconds"] > 0
    assert result["max_seconds"] >= result["min_seconds"]
    assert result["providers"]
    assert "CPUExecutionProvider" in result["providers"]
    assert result["image_size"] == [224, 224]


def test_benchmark_endpoint(client) -> None:
    res = client.post("/api/benchmark", data={"repeats": "1"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["repeats"] == 1
    assert body["avg_seconds"] > 0
    assert body["providers"]


def test_benchmark_endpoint_clamps_repeats(client) -> None:
    res = client.post("/api/benchmark", data={"repeats": "99"})
    assert res.status_code == 200
    assert res.json()["repeats"] == 10


# --------------------------------------------------------------------------
# /api/upscale
# --------------------------------------------------------------------------


def test_upscale_endpoint_with_preprocess_options(client) -> None:
    res = client.post(
        "/api/upscale",
        files={"file": helpers.upload("kecil.png", helpers.png(helpers.gradient(16, 16)))},
        data={"denoise": "1.0", "white_balance": "1.0", "sharpen": "true"},
    )
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (48, 48)


def test_upscale_endpoint_rejects_non_image(client) -> None:
    res = client.post("/api/upscale", files={"file": helpers.upload("x.txt", b"bukan gambar", "text/plain")})
    assert res.status_code == 400


# --------------------------------------------------------------------------
# bgremove (U^2-Net)
# --------------------------------------------------------------------------


@pytest.mark.skipif(not bgremove.is_available(), reason="model u2netp.onnx tidak tersedia")
def test_bgremove_returns_rgba_same_size() -> None:
    image = helpers.gradient(64, 64)
    out = bgremove.remove_background(image)
    assert out.mode == "RGBA"
    assert out.size == (64, 64)
    # Mask harus menghasilkan alpha bervariasi (bukan seluruhnya buram/transparan).
    alpha = np.asarray(out.split()[-1])
    assert alpha.min() != alpha.max()


@pytest.mark.skipif(not bgremove.is_available(), reason="model u2netp.onnx tidak tersedia")
def test_bgremove_with_solid_background_returns_rgb() -> None:
    out = bgremove.remove_background(helpers.gradient(48, 48), background=(255, 255, 255))
    assert out.mode == "RGB"
    assert out.size == (48, 48)


def test_bgremove_is_available_true() -> None:
    assert bgremove.is_available() is True
    assert bgremove.model_path().name == "u2netp.onnx"
    assert bgremove.model_path().exists()


def test_bgremove_missing_model_raises(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(bgremove, "_session", None)
    monkeypatch.setattr(bgremove, "model_path", lambda: tmp_path / "tidak-ada.onnx")
    monkeypatch.setattr(bgremove, "is_available", lambda: False)
    with pytest.raises(bgremove.ModelUnavailable, match="belum ada"):
        bgremove.get_session()


def test_remove_background_endpoint_rejects_bad_background_color(client) -> None:
    res = client.post(
        "/api/remove-background",
        files={"file": helpers.upload("bg.png", helpers.png(helpers.solid(16, 16)))},
        data={"background": "merah"},
    )
    assert res.status_code == 422
    assert "R,G,B" in res.json()["detail"]
