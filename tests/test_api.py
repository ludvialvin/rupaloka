"""Pengujian dasar Rupaloka (pytest).

Jalankan: .venv/bin/python -m pytest -q
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services import image_ops

client = TestClient(app)


def make_image(width: int = 300, height: int = 200, color: tuple = (200, 60, 40)) -> bytes:
    """Buat gambar uji bergradasi dalam format PNG."""
    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = ((color[0] + x) % 256, (color[1] + y) % 256, color[2])
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_model() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["scale"] == 3


def test_index_page_served() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Rupaloka" in res.text


def test_enhance_returns_png() -> None:
    files = {"file": ("uji.png", make_image(), "image/png")}
    data = {"brightness": "1.2", "contrast": "1.1", "saturation": "1.0", "sharpness": "1.5"}
    res = client.post("/api/enhance", files=files, data=data)
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    out = Image.open(io.BytesIO(res.content))
    assert out.size == (300, 200)


def test_enhance_rejects_out_of_range() -> None:
    files = {"file": ("uji.png", make_image(), "image/png")}
    res = client.post("/api/enhance", files=files, data={"brightness": "9"})
    assert res.status_code == 422


def test_rejects_non_image() -> None:
    files = {"file": ("catatan.txt", b"bukan gambar", "text/plain")}
    res = client.post("/api/enhance", files=files)
    assert res.status_code == 400


@pytest.mark.parametrize(
    "op,extra,expect_size",
    [
        ("grayscale", {}, (300, 200)),
        ("flip", {"value": 1}, (300, 200)),
        ("rotate", {"value": 90}, (200, 300)),
        ("blur", {"value": 2}, (300, 200)),
        ("resize", {"width": 150}, (150, 100)),
    ],
)
def test_edit_operations(op: str, extra: dict, expect_size: tuple) -> None:
    files = {"file": ("uji.png", make_image(), "image/png")}
    res = client.post("/api/edit", files=files, data={"operation": op, **extra})
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == expect_size


def test_edit_unknown_operation() -> None:
    files = {"file": ("uji.png", make_image(), "image/png")}
    res = client.post("/api/edit", files=files, data={"operation": "terbang"})
    assert res.status_code == 422


def test_convert_to_webp() -> None:
    files = {"file": ("uji.png", make_image(), "image/png")}
    res = client.post("/api/convert", files=files, data={"format": "WEBP", "quality": 80})
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/webp"


def test_upscale_triples_dimensions() -> None:
    """Model ONNX memperbesar tepat 3x (uji kecil agar cepat)."""
    files = {"file": ("kecil.png", make_image(64, 48), "image/png")}
    res = client.post("/api/upscale", files=files)
    assert res.status_code == 200, res.text
    assert Image.open(io.BytesIO(res.content)).size == (192, 144)


def test_image_ops_grayscale_is_gray() -> None:
    img = Image.new("RGB", (10, 10), (255, 0, 0))
    out = image_ops.grayscale(img)
    r, g, b = out.getpixel((5, 5))
    assert r == g == b
