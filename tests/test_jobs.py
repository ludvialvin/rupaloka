"""Tes antrean pekerjaan (batch), progres, hasil ZIP, dan aliran SSE."""

from __future__ import annotations

import io
import json
import zipfile

from PIL import Image

from app.services.jobs import job_store, zip_bytes
from tests import helpers


def _batch_files(count: int = 3, size: tuple[int, int] = (24, 16)):
    return [
        (
            "files",
            (
                f"gambar-{i}.png",
                helpers.png(helpers.solid(*size, (40 * i % 255, 120, 60))),
                "image/png",
            ),
        )
        for i in range(count)
    ]


def _post_batch(client, count: int = 3, operation: str = "grayscale") -> dict:
    response = client.post("/api/batch", files=_batch_files(count), data={"operation": operation})
    assert response.status_code == 200, response.text
    return response.json()


# --------------------------------------------------------------------------
# Pembuatan pekerjaan & progres
# --------------------------------------------------------------------------


def test_batch_creates_job_with_total(client) -> None:
    body = _post_batch(client, 3)
    job = body["job"]
    assert job["id"]
    assert job["kind"] == "batch"
    assert job["total"] == 3
    assert job["status"] in {"pending", "running", "done"}
    assert body["poll"] == f"/api/jobs/{job['id']}"


def test_batch_job_completes_with_progress(client, wait_job) -> None:
    body = _post_batch(client, 3)
    done = wait_job(client, body["job"]["id"])
    assert done["status"] == "done"
    assert done["progress"] == 1.0
    assert done["completed"] == done["total"] == 3
    assert done["error"] == ""
    assert len(done["items"]) == 3
    assert all(item["ok"] for item in done["items"])
    assert done["result_bytes"] > 0
    assert done["finished_at"] is not None


def test_batch_result_is_zip_of_valid_pngs(client, wait_job) -> None:
    body = _post_batch(client, 3)
    done = wait_job(client, body["job"]["id"])
    res = client.get(f"/api/jobs/{done['id']}/result")
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "application/zip"
    assert ".zip" in res.headers["content-disposition"]

    archive = zipfile.ZipFile(io.BytesIO(res.content))
    names = archive.namelist()
    assert sorted(names) == ["gambar-0.png", "gambar-1.png", "gambar-2.png"]
    for name in names:
        with Image.open(io.BytesIO(archive.read(name))) as member:
            member.load()
            assert member.format == "PNG"
            assert member.size == (24, 16)
            # Operasi grayscale -> ketiga kanal identik.
            r, g, b = member.convert("RGB").getpixel((5, 5))
            assert r == g == b


def test_batch_requested_format_applied_to_members(client, wait_job) -> None:
    response = client.post(
        "/api/batch",
        files=_batch_files(2),
        data={"operation": "enhance", "format": "JPEG", "quality": 70},
    )
    assert response.status_code == 200, response.text
    done = wait_job(client, response.json()["job"]["id"])
    assert done["status"] == "done"
    res = client.get(f"/api/jobs/{done['id']}/result")
    archive = zipfile.ZipFile(io.BytesIO(res.content))
    assert sorted(archive.namelist()) == ["gambar-0.jpg", "gambar-1.jpg"]
    assert Image.open(io.BytesIO(archive.read("gambar-0.jpg"))).format == "JPEG"


def test_batch_unknown_operation_marks_item_failed(client, wait_job) -> None:
    response = client.post("/api/batch", files=_batch_files(2), data={"operation": "terbang"})
    assert response.status_code == 200, response.text
    done = wait_job(client, response.json()["job"]["id"])
    # Semua item gagal -> pekerjaan berakhir error dengan pesan yang jelas.
    assert done["status"] == "error"
    assert "gagal" in done["error"].lower()


def test_batch_rejects_zero_files(client) -> None:
    response = client.post("/api/batch", data={"operation": "grayscale"})
    assert response.status_code == 422


def test_batch_rejects_non_image_member(client) -> None:
    response = client.post(
        "/api/batch",
        files={"files": ("catatan.txt", b"bukan gambar", "text/plain")},
        data={"operation": "grayscale"},
    )
    assert response.status_code == 400


# --------------------------------------------------------------------------
# Pencarian pekerjaan
# --------------------------------------------------------------------------


def test_list_jobs_includes_new_job(client) -> None:
    body = _post_batch(client, 1)
    listing = client.get("/api/jobs").json()
    assert listing["count"] >= 1
    assert any(job["id"] == body["job"]["id"] for job in listing["jobs"])


def test_unknown_job_returns_404(client) -> None:
    assert client.get("/api/jobs/tidakada123").status_code == 404


def test_unknown_job_result_returns_404(client) -> None:
    assert client.get("/api/jobs/tidakada123/result").status_code == 404


def test_unknown_job_events_returns_404(client) -> None:
    assert client.get("/api/jobs/tidakada123/events").status_code == 404


def test_result_before_ready_returns_409(client) -> None:
    """Pekerjaan yang belum dijalankan belum punya hasil -> 409 Conflict."""
    pending = job_store.create("batch", total=2)
    try:
        res = client.get(f"/api/jobs/{pending.id}/result")
        assert res.status_code == 409
        assert "belum siap" in res.json()["detail"]
        # Detail pekerjaan tetap bisa dibaca.
        info = client.get(f"/api/jobs/{pending.id}").json()
        assert info["status"] == "pending"
        assert info["progress"] == 0.0
    finally:
        job_store._jobs.pop(pending.id, None)


# --------------------------------------------------------------------------
# SSE
# --------------------------------------------------------------------------


def test_job_events_stream_reports_progress(client, wait_job) -> None:
    body = _post_batch(client, 2)
    job_id = body["job"]["id"]
    wait_job(client, job_id)

    events: list[str] = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        for line in stream.iter_lines():
            events.append(line)
            if len(events) >= 4:
                break

    assert events[0] == "event: progress"
    payload = json.loads(events[1].removeprefix("data: "))
    assert payload["id"] == job_id
    assert payload["total"] == 2
    assert events[0].startswith("event: progress")


def test_job_events_stream_ends_with_terminal_event(client, wait_job) -> None:
    body = _post_batch(client, 1)
    job_id = body["job"]["id"]
    wait_job(client, job_id)

    text = ""
    with client.stream("GET", f"/api/jobs/{job_id}/events") as stream:
        for chunk in stream.iter_text():
            text += chunk

    assert "event: progress" in text
    assert "event: done" in text
    assert job_id in text


# --------------------------------------------------------------------------
# Unit: zip_bytes
# --------------------------------------------------------------------------


def test_zip_bytes_roundtrip() -> None:
    data = zip_bytes([("a.png", b"isi-a"), ("b.png", b"isi-b")])
    archive = zipfile.ZipFile(io.BytesIO(data))
    assert archive.namelist() == ["a.png", "b.png"]
    assert archive.read("b.png") == b"isi-b"


def test_job_progress_property() -> None:
    job = job_store.create("batch", total=4)
    try:
        assert job.progress == 0.0
        job_store.update(job, completed=2)
        assert job.progress == 0.5
        job_store.update(job, completed=99)
        assert job.progress == 1.0
        assert job.to_dict()["completed"] == 99
    finally:
        job_store._jobs.pop(job.id, None)
