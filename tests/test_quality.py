"""Tes modul kualitas: PSNR/SSIM, auto white balance, denoise, ketajaman."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.services import quality
from tests import helpers

# --------------------------------------------------------------------------
# Metrik: PSNR & SSIM
# --------------------------------------------------------------------------


def test_psnr_identical_images_is_max() -> None:
    img = helpers.gradient(40, 30)
    assert quality.psnr(img, img.copy()) == 100.0


def test_psnr_decreases_with_difference() -> None:
    a = helpers.solid(16, 16, (0, 0, 0))
    b = helpers.solid(16, 16, (10, 10, 10))
    c = helpers.solid(16, 16, (120, 120, 120))
    assert 0 < quality.psnr(a, b) < 100.0
    assert quality.psnr(a, c) < quality.psnr(a, b)


def test_ssim_identical_images_is_one() -> None:
    img = helpers.checkerboard(32)
    assert quality.ssim(img, img.copy()) == pytest.approx(1.0, abs=1e-6)


def test_ssim_drops_for_blurred_copy() -> None:
    sharp = helpers.checkerboard(48, 4)
    blur = helpers.blurred(sharp, 3)
    score = quality.ssim(sharp, blur)
    assert 0.0 < score < 1.0


def test_psnr_raises_on_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="PSNR"):
        quality.psnr(helpers.solid(10, 10), helpers.solid(20, 20))


def test_ssim_raises_on_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="SSIM"):
        quality.ssim(helpers.solid(10, 10), helpers.solid(20, 20))


# --------------------------------------------------------------------------
# compare_quality
# --------------------------------------------------------------------------


def test_compare_quality_identical() -> None:
    img = helpers.gradient(50, 40)
    result = quality.compare_quality(img, img.copy())
    assert result["psnr_db"] == 100.0
    assert result["ssim"] == 1.0
    assert result["original_size"] == [50, 40]
    assert result["enhanced_size"] == [50, 40]
    assert result["reference_resized"] is False


def test_compare_quality_resizes_reference_on_size_mismatch() -> None:
    small = helpers.gradient(20, 20)
    large = helpers.gradient(60, 60)
    result = quality.compare_quality(small, large)
    assert result["reference_resized"] is True
    assert result["original_size"] == [20, 20]
    assert result["enhanced_size"] == [60, 60]
    assert result["psnr_db"] > 0


def test_compare_quality_detects_difference() -> None:
    a = helpers.solid(16, 16, (0, 0, 0))
    b = helpers.solid(16, 16, (200, 200, 200))
    result = quality.compare_quality(a, b)
    assert result["psnr_db"] < 100.0
    assert result["ssim"] < 1.0


# --------------------------------------------------------------------------
# /api/compare-quality
# --------------------------------------------------------------------------


def test_api_compare_quality_identical(client) -> None:
    raw = helpers.png(helpers.gradient(40, 30))
    res = client.post(
        "/api/compare-quality",
        files={
            "file": helpers.upload("hasil.png", raw),
            "reference": helpers.upload("asli.png", raw),
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["psnr_db"] == 100.0
    assert body["ssim"] == 1.0
    assert body["reference_resized"] is False


def test_api_compare_quality_reports_resized_reference(client) -> None:
    res = client.post(
        "/api/compare-quality",
        files={
            "file": helpers.upload("hasil.png", helpers.png(helpers.gradient(60, 60))),
            "reference": helpers.upload("asli.png", helpers.png(helpers.gradient(20, 20))),
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["reference_resized"] is True
    assert body["original_size"] == [20, 20]
    assert body["enhanced_size"] == [60, 60]


def test_api_compare_quality_requires_both_files(client) -> None:
    res = client.post(
        "/api/compare-quality",
        files={"file": helpers.upload("hasil.png", helpers.png(helpers.solid(10, 10)))},
    )
    assert res.status_code == 422


# --------------------------------------------------------------------------
# Auto white balance
# --------------------------------------------------------------------------


def test_auto_white_balance_neutralizes_color_cast() -> None:
    cast = helpers.color_cast(48, 48, (200, 80, 60))
    before = helpers.channel_means(cast)
    after = helpers.channel_means(quality.auto_white_balance(cast, 1.0))
    assert before.max() - before.min() > 100  # cast awal memang kuat
    assert after.max() - after.min() < (before.max() - before.min()) * 0.1


def test_auto_white_balance_strength_zero_keeps_image() -> None:
    cast = helpers.color_cast(16, 16, (200, 80, 60))
    out = quality.auto_white_balance(cast, 0.0)
    assert out.tobytes() == cast.tobytes()


def test_auto_white_balance_partial_strength_is_between() -> None:
    cast = helpers.color_cast(32, 32, (210, 90, 70))
    full = helpers.channel_means(quality.auto_white_balance(cast, 1.0))
    half = helpers.channel_means(quality.auto_white_balance(cast, 0.5))
    before = helpers.channel_means(cast)
    spread_before = before.max() - before.min()
    assert (full.max() - full.min()) < (half.max() - half.min()) < spread_before


def test_auto_white_balance_on_neutral_image_is_stable() -> None:
    neutral = helpers.solid(16, 16, (128, 128, 128))
    out = quality.auto_white_balance(neutral, 1.0)
    assert out.getpixel((8, 8)) == (128, 128, 128)


# --------------------------------------------------------------------------
# Denoise
# --------------------------------------------------------------------------


def test_denoise_reduces_variance() -> None:
    noisy = helpers.noisy(64, 64, sigma=40)
    cleaned = quality.denoise(noisy, 1.0)
    assert helpers.pixel_variance(cleaned) < helpers.pixel_variance(noisy) * 0.5


def test_denoise_keeps_dimensions_and_mode() -> None:
    noisy = helpers.noisy(40, 24)
    cleaned = quality.denoise(noisy, 2.0)
    assert cleaned.size == (40, 24)
    assert cleaned.mode == "RGB"


def test_denoise_strength_is_clamped() -> None:
    """Strength di luar rentang tetap diproses tanpa error."""
    noisy = helpers.noisy(32, 32)
    assert quality.denoise(noisy, 0.0).size == (32, 32)
    assert quality.denoise(noisy, 99.0).size == (32, 32)


# --------------------------------------------------------------------------
# Ketajaman & penajaman
# --------------------------------------------------------------------------


def test_sharpness_score_blurred_is_lower() -> None:
    original = helpers.checkerboard(64, 4)
    assert quality.sharpness_score(helpers.blurred(original, 4)) < quality.sharpness_score(original)


def test_sharpness_score_tiny_image_is_zero() -> None:
    assert quality.sharpness_score(helpers.solid(2, 2)) == 0.0


def test_sharpen_increases_sharpness_score() -> None:
    soft = helpers.blurred(helpers.checkerboard(48, 4), 1.5)
    sharper = quality.sharpen(soft, 2.0)
    assert quality.sharpness_score(sharper) > quality.sharpness_score(soft)


def test_sharpen_amount_zero_is_identity() -> None:
    img = helpers.gradient(20, 10)
    assert quality.sharpen(img, 0.0).tobytes() == img.tobytes()


# --------------------------------------------------------------------------
# Preprocess & auto levels
# --------------------------------------------------------------------------


def test_preprocess_applies_denoise_and_white_balance() -> None:
    rng = np.random.default_rng(3)
    arr = np.asarray(helpers.solid(32, 32, (180, 100, 70)), dtype=np.float32)
    arr = np.clip(arr + rng.normal(0, 15, (32, 32, 3)), 0, 255)
    noisy_cast = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    out = quality.preprocess(noisy_cast, denoise_strength=1.0, white_balance=1.0)
    assert out.mode == "RGB"
    before = helpers.channel_means(noisy_cast)
    after = helpers.channel_means(out)
    assert after.max() - after.min() < before.max() - before.min()


def test_preprocess_without_options_is_plain_convert() -> None:
    img = helpers.gradient(16, 8)
    assert quality.preprocess(img).tobytes() == img.tobytes()


def test_auto_levels_stretches_contrast() -> None:
    arr = np.full((16, 16, 3), 110, dtype=np.uint8)
    arr[:, :8] = 140
    flat = Image.fromarray(arr, mode="RGB")
    out = quality.auto_levels(flat)
    assert out.convert("L").getextrema()[1] > flat.convert("L").getextrema()[1]


def test_enhance_endpoint_auto_levels_and_preprocess(client) -> None:
    raw = helpers.png(helpers.gradient(40, 30))
    res = client.post(
        "/api/enhance",
        files={"file": helpers.upload("auto.png", raw)},
        data={"auto_levels": "true", "denoise": "1.0", "white_balance": "0.5"},
    )
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (40, 30)
