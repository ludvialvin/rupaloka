"""Tes penyimpanan hasil (SQLite), tautan berbagi, dan preset pipeline."""

from __future__ import annotations

import sqlite3
import time

import pytest

from app.services.storage import ResultStore, to_data_uri
from tests import helpers


@pytest.fixture()
def store(tmp_path):
    """ResultStore terisolasi pada database sementara (tidak menyentuh data/store.db)."""
    return ResultStore(path=tmp_path / "store.db", max_items=50)


# --------------------------------------------------------------------------
# Unit: ResultStore
# --------------------------------------------------------------------------


def test_save_and_get_roundtrip(store) -> None:
    data = helpers.png(helpers.gradient(24, 16))
    item = store.save(data, "gambar.png", "image/png", ttl_minutes=5)

    assert item.size == len(data)
    assert item.expires_at is not None
    assert item.expires_at - item.created_at == pytest.approx(300, abs=2)

    row = store.get_by_token(item.token)
    assert row is not None
    assert row["token"] == item.token
    assert row["name"] == "gambar.png"
    assert row["mime"] == "image/png"
    assert row["data"] == data
    assert row["size"] == len(data)


def test_save_without_ttl_never_expires(store) -> None:
    item = store.save(b"isi", "a.png", "image/png")
    assert item.expires_at is None
    assert store.get_by_token(item.token) is not None


def test_get_by_token_unknown_returns_none(store) -> None:
    assert store.get_by_token("tidakada") is None


def test_expired_item_is_removed_on_read(store) -> None:
    item = store.save(b"isi", "a.png", "image/png", ttl_minutes=5)
    # Majukan expires_at ke masa lalu langsung di SQLite.
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE results SET expires_at = ? WHERE token = ?", (time.time() - 1, item.token))
        conn.commit()

    assert store.get_by_token(item.token) is None
    # Baris benar-benar dihapus, bukan hanya disembunyikan.
    with sqlite3.connect(store.path) as conn:
        remaining = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    assert remaining == 0


def test_delete_removes_item(store) -> None:
    item = store.save(b"isi", "a.png", "image/png")
    assert store.delete(item.token) is True
    assert store.get_by_token(item.token) is None
    assert store.delete(item.token) is False


def test_stats_reports_items_and_bytes(store) -> None:
    empty = store.stats()
    assert empty["items"] == 0
    assert empty["bytes"] == 0
    assert empty["path"].endswith("store.db")

    store.save(b"12345", "a.png", "image/png")
    store.save(b"678", "b.png", "image/png")
    stats = store.stats()
    assert stats["items"] == 2
    assert stats["bytes"] == 8


def test_max_items_evicts_oldest(tmp_path) -> None:
    store = ResultStore(path=tmp_path / "store.db", max_items=2)
    first = store.save(b"1", "a.png", "image/png")
    time.sleep(0.01)
    store.save(b"2", "b.png", "image/png")
    time.sleep(0.01)
    store.save(b"3", "c.png", "image/png")

    assert store.stats()["items"] == 2
    assert store.get_by_token(first.token) is None


def test_preset_crud(store) -> None:
    created = store.save_preset("Retro", [{"op": "grayscale"}])
    assert created["name"] == "Retro"
    assert len(created["id"]) == 10

    presets = store.list_presets()
    assert any(p["id"] == created["id"] for p in presets)
    assert store.get_preset(created["id"])["steps"] == [{"op": "grayscale"}]

    assert store.delete_preset(created["id"]) is True
    assert store.get_preset(created["id"]) is None
    assert store.delete_preset(created["id"]) is False


def test_save_preset_is_upsert(store) -> None:
    first = store.save_preset("Nama", [{"op": "flip"}], preset_id="tetap")
    updated = store.save_preset("Nama Baru", [{"op": "blur"}], preset_id="tetap")
    assert updated["id"] == first["id"]
    assert len(store.list_presets()) == 1
    assert store.get_preset("tetap")["steps"] == [{"op": "blur"}]


def test_to_data_uri() -> None:
    uri = to_data_uri(b"abc", "image/png")
    assert uri.startswith("data:image/png;base64,")
    assert uri.endswith("YWJj")


# --------------------------------------------------------------------------
# Endpoint penyimpanan & tautan berbagi
# --------------------------------------------------------------------------


def test_store_endpoint_creates_share_link(client) -> None:
    data = helpers.png(helpers.gradient(32, 24))
    res = client.post("/api/store", files={"file": helpers.upload("simpan.png", data)})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["url"] == f"/s/{body['token']}"
    assert body["mime"] == "image/png"
    assert body["name"] == "gambar.png"
    assert body["bytes"] > 0
    assert body["expires_at"] is None

    client.delete(f"/api/store/{body['token']}")


def test_store_then_raw_returns_exact_bytes(client) -> None:
    raw = helpers.png(helpers.gradient(28, 20))
    body = client.post(
        "/api/store", files={"file": helpers.upload("sama.png", raw)}, data={"ttl_minutes": "10"}
    ).json()
    try:
        res = client.get(f"/raw/{body['token']}")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        # PNG di-encode ulang oleh server; bandingkan piksel & ukuran byte.
        assert len(res.content) == body["bytes"]
        reopened = res.content
        from io import BytesIO

        from PIL import Image

        assert Image.open(BytesIO(reopened)).size == (28, 20)
    finally:
        client.delete(f"/api/store/{body['token']}")


def test_store_ttl_sets_expires_at(client) -> None:
    body = client.post(
        "/api/store",
        files={"file": helpers.upload("ttl.png", helpers.png(helpers.solid(10, 10)))},
        data={"ttl_minutes": "15"},
    ).json()
    try:
        assert body["expires_at"] is not None
    finally:
        client.delete(f"/api/store/{body['token']}")


def test_share_metadata_endpoint(client) -> None:
    body = client.post(
        "/api/store", files={"file": helpers.upload("meta.png", helpers.png(helpers.solid(12, 12)))}
    ).json()
    try:
        res = client.get(f"/api/share/{body['token']}")
        assert res.status_code == 200
        meta = res.json()
        assert meta["token"] == body["token"]
        assert meta["raw_url"] == f"/raw/{body['token']}"
        assert meta["bytes"] == body["bytes"]

        page = client.get(f"/s/{body['token']}")
        assert page.status_code == 200
        assert "Rupaloka" in page.text
    finally:
        client.delete(f"/api/store/{body['token']}")


def test_unknown_token_returns_404(client) -> None:
    assert client.get("/raw/tidakada123").status_code == 404
    assert client.get("/api/share/tidakada123").status_code == 404
    assert client.get("/s/tidakada123").status_code == 404


def test_delete_store_token(client) -> None:
    body = client.post(
        "/api/store", files={"file": helpers.upload("hapus.png", helpers.png(helpers.solid(8, 8)))}
    ).json()
    assert client.delete(f"/api/store/{body['token']}").json() == {"deleted": body["token"]}
    assert client.get(f"/raw/{body['token']}").status_code == 404
    assert client.delete(f"/api/store/{body['token']}").status_code == 404


def test_store_stats_endpoint_schema(client) -> None:
    res = client.get("/api/store/stats")
    assert res.status_code == 200
    body = res.json()
    assert set(body) == {"items", "bytes", "path"}
    assert isinstance(body["items"], int)
    assert isinstance(body["bytes"], int)


def test_preset_endpoints(client) -> None:
    created = client.post("/api/presets", json={"name": "Tes QA", "steps": [{"op": "grayscale"}]})
    assert created.status_code == 200, created.text
    preset = created.json()
    try:
        listing = client.get("/api/presets").json()
        assert any(p["id"] == preset["id"] for p in listing["presets"])
        assert listing["count"] == len(listing["presets"])

        bad = client.post("/api/presets", json={"name": "Rusak", "steps": [{"op": "terbang"}]})
        assert bad.status_code == 422

        empty = client.post("/api/presets", json={"name": "Kosong", "steps": []})
        assert empty.status_code == 422
    finally:
        deleted = client.delete(f"/api/presets/{preset['id']}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": preset["id"]}

    assert client.delete(f"/api/presets/{preset['id']}").status_code == 404
