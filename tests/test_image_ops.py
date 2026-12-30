"""Tes app.services.image_ops + endpoint /api/edit, /api/watermark, /api/analyze.

Mencakup gambar ekstrem (1x1, besar), orientasi EXIF, mode RGBA/16-bit/palet,
format keluaran, crop, resize, dan watermark.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.services import image_ops
from tests import helpers

# --------------------------------------------------------------------------
# Ukuran ekstrem
# --------------------------------------------------------------------------


def test_load_image_one_pixel_roundtrip() -> None:
    raw = helpers.png(helpers.solid(1, 1, (7, 8, 9)))
    img = image_ops.load_image(raw)
    assert img.size == (1, 1)
    assert img.mode == "RGB"
    assert img.getpixel((0, 0)) == (7, 8, 9)


def test_enhance_one_pixel_via_api(client) -> None:
    res = client.post(
        "/api/enhance",
        files={"file": helpers.upload("satu.png", helpers.png(helpers.solid(1, 1, (10, 20, 30))))},
        data={"brightness": "1.0"},
    )
    assert res.status_code == 200, res.text
    assert res.headers["x-image-width"] == "1"
    assert res.headers["x-image-height"] == "1"
    assert Image.open(io.BytesIO(res.content)).size == (1, 1)


def test_edit_grayscale_one_pixel_via_api(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("satu.png", helpers.png(helpers.solid(1, 1, (255, 0, 0))))},
        data={"operation": "grayscale"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.size == (1, 1)
    # Konversi grayscale menyeimbangkan ketiga kanal.
    assert len(set(out.convert("RGB").getpixel((0, 0)))) == 1


def test_upscale_one_pixel_pads_to_triple(client) -> None:
    """Gambar 1x1 tetap menghasilkan 3x3 (tile dipad dengan mode edge)."""
    res = client.post(
        "/api/upscale",
        files={"file": helpers.upload("satu.png", helpers.png(helpers.solid(1, 1, (90, 120, 150))))},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.size == (3, 3)
    assert out.mode == "RGB"


def test_edit_resize_large_image(client) -> None:
    """Gambar 2000x1500 (3 MP) harus selesai cepat lewat resize langsung."""
    raw = helpers.png(helpers.gradient(2000, 1500))
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("besar.png", raw)},
        data={"operation": "resize", "width": "640"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.size == (640, 480)  # rasio 4:3 dipertahankan


def test_large_image_rejected_when_over_max_pixels(client, monkeypatch) -> None:
    """Batas MAX_PIXELS dihormati (413) tanpa harus mengunggah gambar raksasa."""
    from app import deps
    from app.config import Settings

    small_limit = Settings(max_pixels=100)
    monkeypatch.setattr(deps, "settings", small_limit)
    res = client.post(
        "/api/enhance",
        files={"file": helpers.upload("sedang.png", helpers.png(helpers.solid(20, 20)))},
    )
    assert res.status_code == 413
    assert "piksel" in res.json()["detail"]


# --------------------------------------------------------------------------
# EXIF orientation
# --------------------------------------------------------------------------


def test_load_image_applies_exif_orientation() -> None:
    raw = helpers.exif_oriented_jpeg(60, 30, orientation=6)
    # Data mentah masih 60x30 (tag EXIF menandai perlu diputar).
    assert Image.open(io.BytesIO(raw)).size == (60, 30)
    img = image_ops.load_image(raw)
    assert img.size == (30, 60)  # dimensi bertukar setelah transpose


def test_load_image_without_exif_keeps_dimensions() -> None:
    raw = helpers.jpeg(helpers.solid(60, 30))
    assert image_ops.load_image(raw).size == (60, 30)


def test_enhance_handles_exif_orientation(client) -> None:
    raw = helpers.exif_oriented_jpeg(80, 40, orientation=6)
    res = client.post("/api/enhance", files={"file": helpers.upload("kamera.jpg", raw)})
    assert res.status_code == 200, res.text
    assert res.headers["x-image-width"] == "40"
    assert res.headers["x-image-height"] == "80"
    assert Image.open(io.BytesIO(res.content)).size == (40, 80)


# --------------------------------------------------------------------------
# Mode warna
# --------------------------------------------------------------------------


def test_load_image_flattens_rgba_onto_white() -> None:
    img = image_ops.load_image(helpers.png(helpers.rgba_transparent(24, 16)))
    assert img.mode == "RGB"
    assert img.size == (24, 16)
    assert img.getpixel((5, 5)) == (255, 255, 255)


def test_load_image_blends_semi_transparent_onto_white() -> None:
    img = image_ops.load_image(helpers.png(helpers.rgba_half(10, 10)))
    r, g, b = img.getpixel((5, 5))
    # Merah 200 dengan alpha 128 di atas putih -> merah muda (bukan 255,0,0).
    assert 220 <= r <= 235
    assert g == b
    assert 120 <= g <= 135


def test_load_image_keeps_opaque_rgba_color() -> None:
    img = image_ops.load_image(helpers.png(helpers.rgba_opaque(8, 8, (200, 20, 20, 255))))
    assert img.mode == "RGB"
    assert img.getpixel((4, 4)) == (200, 20, 20)


def test_load_image_handles_16bit_grayscale() -> None:
    raw = helpers.png(helpers.i16_image(32, 16))
    assert Image.open(io.BytesIO(raw)).mode == "I;16"
    img = image_ops.load_image(raw)
    assert img.mode == "RGB"
    assert img.size == (32, 16)
    # Konversi berhasil dan menghasilkan gambar (tidak melempar error).
    assert len(np.unique(np.asarray(img))) > 1


def test_load_image_16bit_preserves_tonal_range() -> None:
    """Nilai di atas 255 harus diskalakan, bukan dipotong jadi putih rata."""
    arr = np.linspace(1000, 4000, 32 * 16).reshape(16, 32).astype(np.uint16)
    raw = helpers.png(Image.fromarray(arr))
    gray = image_ops.load_image(raw).convert("L")
    # Rentang tonal harus dipertahankan (bukan (255, 255)).
    assert gray.getextrema()[1] > gray.getextrema()[0]
    assert len(set(gray.tobytes())) > 1


def test_load_image_handles_palette_mode() -> None:
    raw = helpers.png(helpers.palette_image(20, 10))
    assert Image.open(io.BytesIO(raw)).mode == "P"
    img = image_ops.load_image(raw)
    assert img.mode == "RGB"
    assert img.size == (20, 10)
    assert len(np.unique(np.asarray(img))) > 1


def test_enhance_accepts_rgba_upload(client) -> None:
    raw = helpers.png(helpers.rgba_transparent(30, 20))
    res = client.post("/api/enhance", files={"file": helpers.upload("alpha.png", raw)})
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.mode == "RGB"
    assert out.getpixel((10, 10)) == (255, 255, 255)


def test_enhance_accepts_16bit_upload(client) -> None:
    raw = helpers.png(helpers.i16_image(40, 24))
    res = client.post("/api/enhance", files={"file": helpers.upload("dalam.png", raw)})
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (40, 24)


# --------------------------------------------------------------------------
# Format keluaran
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt,mime,ext",
    [("PNG", "image/png", "PNG"), ("JPEG", "image/jpeg", "JPEG"), ("WEBP", "image/webp", "WEBP")],
)
def test_enhance_output_formats(client, fmt: str, mime: str, ext: str) -> None:
    raw = helpers.png(helpers.gradient(40, 30))
    res = client.post(
        "/api/enhance",
        files={"file": helpers.upload("format.png", raw)},
        data={"format": fmt, "quality": "80"},
    )
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == mime
    out = Image.open(io.BytesIO(res.content))
    assert out.format == ext
    assert out.size == (40, 30)


def test_convert_normalizes_jpg_alias(client) -> None:
    res = client.post(
        "/api/convert",
        files={"file": helpers.upload("alias.png", helpers.png(helpers.solid(20, 20)))},
        data={"format": "jpg", "quality": "70"},
    )
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "image/jpeg"
    assert "gambar.jpg" in res.headers["content-disposition"]


def test_convert_rejects_unknown_format(client) -> None:
    res = client.post(
        "/api/convert",
        files={"file": helpers.upload("x.png", helpers.png(helpers.solid(20, 20)))},
        data={"format": "BMP"},
    )
    assert res.status_code == 422
    assert "JPEG" in res.json()["detail"]


def test_encode_extensions() -> None:
    img = helpers.solid(12, 12)
    assert image_ops.encode(img, "PNG")[2] == "png"
    assert image_ops.encode(img, "JPEG")[2] == "jpg"
    assert image_ops.encode(img, "JPG")[2] == "jpg"
    assert image_ops.encode(img, "WEBP")[2] == "webp"
    data, mime, ext = image_ops.encode(img, "JPEG", 60)
    assert mime == "image/jpeg"
    assert Image.open(io.BytesIO(data)).format == "JPEG"


def test_encode_jpeg_of_rgba_does_not_crash() -> None:
    """RGBA -> JPEG harus diratakan ke putih, bukan melempar OSError."""
    data, mime, _ = image_ops.encode(helpers.rgba_transparent(16, 16), "JPEG", 85)
    assert mime == "image/jpeg"
    out = Image.open(io.BytesIO(data))
    assert out.mode == "RGB"
    assert out.getpixel((8, 8)) == (255, 255, 255)


def test_jpeg_quality_low_produces_fewer_bytes() -> None:
    raw = helpers.png(helpers.noisy(64, 64, sigma=60))
    img = image_ops.load_image(raw)
    low = image_ops.encode(img, "JPEG", 1)[0]
    high = image_ops.encode(img, "JPEG", 100)[0]
    assert len(low) < len(high)


def test_normalize_format_falls_back_to_png() -> None:
    assert image_ops.normalize_format("bmp") == "PNG"
    assert image_ops.normalize_format(None) in image_ops.OUTPUT_FORMATS
    assert image_ops.normalize_format(" jpeg ") == "JPEG"


# --------------------------------------------------------------------------
# /api/edit lanjutan
# --------------------------------------------------------------------------


def test_edit_crop_exact_dimensions(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("potong.png", helpers.png(helpers.gradient(120, 80)))},
        data={"operation": "crop", "left": "10", "top": "20", "right": "70", "bottom": "60"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.size == (60, 40)


def test_edit_crop_clamps_out_of_bounds(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("potong.png", helpers.png(helpers.gradient(120, 80)))},
        data={"operation": "crop", "left": "-50", "top": "-50", "right": "9999", "bottom": "9999"},
    )
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (120, 80)


def test_edit_crop_reversed_coords_are_sorted(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("potong.png", helpers.png(helpers.gradient(60, 40)))},
        data={"operation": "crop", "left": "40", "top": "30", "right": "10", "bottom": "5"},
    )
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (30, 25)


def test_edit_crop_zero_area_rejected(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("potong.png", helpers.png(helpers.gradient(60, 40)))},
        data={"operation": "crop", "left": "10", "top": "10", "right": "10", "bottom": "30"},
    )
    assert res.status_code == 422
    assert "crop" in res.json()["detail"].lower()


def test_edit_resize_width_only_keeps_aspect(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("ubah.png", helpers.png(helpers.gradient(300, 200)))},
        data={"operation": "resize", "width": "150"},
    )
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (150, 100)


def test_edit_resize_non_positive_width_rejected(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("ubah.png", helpers.png(helpers.gradient(30, 20)))},
        data={"operation": "resize", "width": "0"},
    )
    assert res.status_code == 422
    assert "width" in res.json()["detail"]


def test_edit_rotate_free_grows_canvas(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("putar.png", helpers.png(helpers.gradient(100, 100)))},
        data={"operation": "rotate_free", "value": "45"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.width > 100 and out.height > 100


def test_edit_sharpen_increases_local_contrast(client) -> None:
    raw = helpers.png(helpers.gradient(64, 64))
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("tajam.png", raw)},
        data={"operation": "sharpen", "value": "2"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content)).convert("RGB")
    original = helpers.gradient(64, 64)
    assert helpers.pixel_variance(out) > helpers.pixel_variance(original)


def test_edit_blur_reduces_detail(client) -> None:
    raw = helpers.png(helpers.checkerboard(64, 4))
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("buram.png", raw)},
        data={"operation": "blur", "value": "3"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content)).convert("RGB")
    assert helpers.pixel_variance(out) < helpers.pixel_variance(helpers.checkerboard(64, 4))


def test_edit_unknown_operation_lists_choices(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("x.png", helpers.png(helpers.solid(10, 10)))},
        data={"operation": "terbang"},
    )
    assert res.status_code == 422
    assert "crop" in res.json()["detail"]


def test_edit_rejects_non_image(client) -> None:
    res = client.post(
        "/api/edit",
        files={"file": helpers.upload("catatan.txt", b"bukan gambar", "text/plain")},
        data={"operation": "grayscale"},
    )
    assert res.status_code == 400


# --------------------------------------------------------------------------
# Watermark
# --------------------------------------------------------------------------


def test_watermark_text_changes_pixels(client) -> None:
    raw = helpers.png(helpers.gradient(160, 120))
    res = client.post(
        "/api/watermark",
        files={"file": helpers.upload("wm.png", raw)},
        data={"text": "Rupaloka", "opacity": "0.9", "position": "bottom-right"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content)).convert("RGB")
    assert out.size == (160, 120)
    assert out.tobytes() != helpers.gradient(160, 120).tobytes()


def test_watermark_requires_text_or_logo(client) -> None:
    res = client.post(
        "/api/watermark",
        files={"file": helpers.upload("wm.png", helpers.png(helpers.solid(40, 40)))},
        data={"text": "   "},
    )
    assert res.status_code == 422
    assert "logo" in res.json()["detail"]


def test_watermark_rejects_bad_opacity(client) -> None:
    res = client.post(
        "/api/watermark",
        files={"file": helpers.upload("wm.png", helpers.png(helpers.solid(40, 40)))},
        data={"text": "x", "opacity": "1.5"},
    )
    assert res.status_code == 422
    assert "opacity" in res.json()["detail"]


def test_watermark_logo_overlay(client) -> None:
    base = helpers.gradient(120, 90)
    logo = helpers.png(helpers.solid(30, 15, (0, 255, 0, 255), mode="RGBA"))
    res = client.post(
        "/api/watermark",
        files={
            "file": helpers.upload("base.png", helpers.png(base)),
            "logo": helpers.upload("logo.png", logo),
        },
        data={"position": "center", "opacity": "1.0", "scale": "0.2"},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content)).convert("RGB")
    assert out.size == (120, 90)
    assert out.getpixel((60, 45)) != base.getpixel((60, 45))


def test_watermark_text_noop_on_empty_text_service() -> None:
    img = image_ops.add_text_watermark(helpers.solid(20, 20), "   ")
    assert img.tobytes() == helpers.solid(20, 20).tobytes()


# --------------------------------------------------------------------------
# /api/analyze
# --------------------------------------------------------------------------


def test_analyze_returns_dimensions_and_sharpness(client) -> None:
    res = client.post(
        "/api/analyze",
        files={"file": helpers.upload("ukur.png", helpers.png(helpers.checkerboard(48)))},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["width"] == 48
    assert body["height"] == 48
    assert body["megapixels"] == pytest.approx(0.0, abs=0.01)
    assert body["sharpness"] > 50
    assert body["denoise_recommended"] is False


def test_analyze_sharp_scores_higher_than_blurred(client) -> None:
    sharp = client.post(
        "/api/analyze", files={"file": helpers.upload("tajam.png", helpers.png(helpers.checkerboard(64)))}
    ).json()
    blur = client.post(
        "/api/analyze",
        files={
            "file": helpers.upload("buram.png", helpers.png(helpers.blurred(helpers.checkerboard(64), 5)))
        },
    ).json()
    assert sharp["sharpness"] > blur["sharpness"]
    assert blur["denoise_recommended"] is True
