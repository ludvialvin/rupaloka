"""Tes identitas merek: nama aplikasi, logo SVG, favicon, dan manifest PWA."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest

from app.config import BASE_DIR, settings

STATIC = BASE_DIR / "app" / "static"
SVG_NS = "{http://www.w3.org/2000/svg}"


# --------------------------------------------------------------------------
# Nama merek
# --------------------------------------------------------------------------


def test_brand_name_is_rupaloka() -> None:
    assert settings.app_name == "Rupaloka"


def test_index_page_shows_brand_and_logo(client) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Rupaloka" in res.text
    assert "/static/logo.svg" in res.text  # logo diterapkan di header
    assert "favicon.svg" in res.text  # favicon diterapkan


def test_index_has_single_title_tag(client) -> None:
    text = client.get("/").text
    assert text.count("<title>") == 1
    assert "Rupaloka" in text.split("<title>")[1].split("</title>")[0]


# --------------------------------------------------------------------------
# Berkas SVG
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relative,viewbox",
    [
        ("logo.svg", "0 0 64 64"),
        ("favicon.svg", "0 0 32 32"),
        ("icons/maskable.svg", "0 0 64 64"),
        ("logo-lockup.svg", "0 0 268 64"),
    ],
)
def test_svg_assets_are_valid_and_compact(relative: str, viewbox: str) -> None:
    path = STATIC / relative
    assert path.exists(), f"{relative} tidak ada"
    root = ET.parse(path).getroot()
    assert root.tag == f"{SVG_NS}svg"
    assert root.get("viewBox") == viewbox
    assert root.get("width") and root.get("height")
    # Ikon harus ringan agar cepat dimuat.
    assert path.stat().st_size < 4096


def test_logo_uses_gradient_and_white_mark() -> None:
    root = ET.parse(STATIC / "logo.svg").getroot()
    raw = (STATIC / "logo.svg").read_text()
    assert root.find(f".//{SVG_NS}linearGradient") is not None
    assert "#6366f1" in raw  # warna merek indigo
    assert "#8b5cf6" in raw  # warna merek violet
    # Elemen grafis putih (lensa + kilau) harus ada, bukan emoji/teks.
    assert root.find(f".//{SVG_NS}circle") is not None
    assert root.find(f".//{SVG_NS}path") is not None
    assert "<text" not in raw


def test_favicon_has_no_text_and_is_simplified() -> None:
    raw = (STATIC / "favicon.svg").read_text()
    assert "<text" not in raw
    assert "🖼" not in raw
    root = ET.parse(STATIC / "favicon.svg").getroot()
    # Versi kecil lebih sedikit elemen daripada logo utama.
    assert len(list(root.iter())) < len(list(ET.parse(STATIC / "logo.svg").getroot().iter()))


def test_maskable_icon_fills_canvas_and_keeps_safe_zone() -> None:
    """Ikon maskable harus berlatar penuh dan konten diperkecil ke zona aman."""
    raw = (STATIC / "icons" / "maskable.svg").read_text()
    assert "<rect" in raw
    assert "scale(0.72)" in raw  # konten diskalakan ke dalam zona aman 80%


# --------------------------------------------------------------------------
# Endpoint & manifest
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    ["/static/logo.svg", "/static/favicon.svg", "/static/icons/maskable.svg", "/static/logo-lockup.svg"],
)
def test_svg_served_with_correct_mime(client, path: str) -> None:
    res = client.get(path)
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("image/svg+xml")


def test_manifest_references_new_brand_and_icons(client) -> None:
    res = client.get("/static/manifest.webmanifest")
    assert res.status_code == 200
    data = json.loads(res.text)
    assert data["name"].startswith("Rupaloka")
    assert data["short_name"] == "Rupaloka"
    purposes = {icon.get("purpose") for icon in data["icons"]}
    assert "any" in purposes and "maskable" in purposes
    for icon in data["icons"]:
        assert icon["src"].startswith("/static/")
        # URL /static/x.svg dipetakan ke app/static/x.svg di disk.
        assert (BASE_DIR / "app" / icon["src"].lstrip("/")).exists()


def test_share_page_uses_brand_and_logo(client) -> None:
    res = client.post("/api/store", files={"file": ("a.png", _png(), "image/png")}, data={"ttl_minutes": "5"})
    token = res.json()["token"]
    page = client.get(f"/s/{token}")
    assert page.status_code == 200
    assert "Rupaloka" in page.text
    assert "/static/logo.svg" in page.text
    client.delete(f"/api/store/{token}")


def _png() -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), (120, 90, 200)).save(buffer, format="PNG")
    return buffer.getvalue()
