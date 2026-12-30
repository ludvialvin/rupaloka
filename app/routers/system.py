"""Endpoint sistem: kesehatan, metrik, pekerjaan (jobs/SSE), preset, dan tautan berbagi."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from app import logging_setup
from app.config import settings
from app.deps import read_upload
from app.services import bgremove, image_ops, pipeline, storage, superres
from app.services.jobs import job_store

logger = logging.getLogger("rupaloka.system")
router = APIRouter(prefix="/api", tags=["sistem"])


# --------------------------------------------------------------------------
# Kesehatan & metrik
# --------------------------------------------------------------------------


@router.get("/health", summary="Status layanan dan model")
async def health() -> dict:
    """Status layanan, ketersediaan model, dan mode keamanan."""
    model_ok = settings.superres_model.exists()
    checksum_ok, checksum_msg = superres.verify_model() if model_ok else (False, "model tidak ada")
    return {
        "status": "ok",
        "version": settings.version,
        "model_ready": model_ok,
        "model": "sub_pixel_cnn_2016 (super-resolution-10.onnx)",
        "scale": superres.SCALE,
        "model_checksum_ok": checksum_ok,
        "model_checksum_note": None if checksum_ok else checksum_msg,
        "background_model_ready": bgremove.is_available(),
        "providers": superres.active_providers(),
        "auth_enabled": settings.auth_enabled,
        "rate_limit_per_min": settings.rate_limit_per_min,
        "max_upload_mb": settings.max_upload_mb,
    }


@router.get("/metrics", summary="Metrik permintaan dan inferensi")
async def metrics() -> dict:
    """Cuplikan metrik dalam proses (durasi, hitungan, dan status pekerjaan)."""
    snapshot = logging_setup.metrics_snapshot()
    snapshot["jobs"] = {
        "total": len(job_store.list()),
        "cache": superres.session_cache_info(),
    }
    return snapshot


@router.post("/benchmark", summary="Benchmark singkat inferensi upscale")
async def benchmark(repeats: int = Form(3)) -> dict:
    """Ukur waktu inferensi pada gambar uji sintetis."""
    repeats = max(1, min(10, repeats))
    try:
        return await superres.run_in_pool(superres.benchmark, None, repeats)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# --------------------------------------------------------------------------
# Pekerjaan (jobs)
# --------------------------------------------------------------------------


@router.get("/jobs", summary="Daftar pekerjaan")
async def list_jobs() -> dict:
    jobs = job_store.list()
    return {"count": len(jobs), "jobs": jobs}


@router.get("/jobs/{job_id}", summary="Detail satu pekerjaan")
async def get_job(job_id: str) -> dict:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Pekerjaan tidak ditemukan.")
    return job.to_dict()


@router.get("/jobs/{job_id}/result", summary="Unduh hasil pekerjaan (ZIP)")
async def get_job_result(job_id: str) -> Response:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Pekerjaan tidak ditemukan.")
    if job.result is None:
        raise HTTPException(status_code=409, detail=f"Hasil belum siap (status: {job.status}).")
    return Response(
        content=job.result,
        media_type=job.result_mime,
        headers={"Content-Disposition": f'attachment; filename="{job.result_name}"'},
    )


@router.get("/jobs/{job_id}/events", summary="Aliran progres pekerjaan (SSE)")
async def job_events(job_id: str) -> StreamingResponse:
    """Server-Sent Events: kirim progres pekerjaan sampai selesai/gagal."""
    if job_store.get(job_id) is None:
        raise HTTPException(status_code=404, detail="Pekerjaan tidak ditemukan.")

    async def stream():
        last_payload = ""
        deadline = time.time() + 600
        while time.time() < deadline:
            job = job_store.get(job_id)
            if job is None:
                yield 'event: error\ndata: {"detail":"pekerjaan hilang"}\n\n'
                return
            payload = json.dumps(job.to_dict())
            if payload != last_payload:
                yield f"event: progress\ndata: {payload}\n\n"
                last_payload = payload
            if job.status in {"done", "error"}:
                yield f"event: {job.status}\ndata: {payload}\n\n"
                return
            await asyncio.sleep(0.4)
        yield 'event: timeout\ndata: {"detail":"waktu tunggu habis"}\n\n'

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# --------------------------------------------------------------------------
# Preset pipeline
# --------------------------------------------------------------------------


class PresetPayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    steps: list[dict[str, Any]] = Field(..., min_length=1, max_length=20)


@router.get("/presets", summary="Daftar preset pipeline")
async def list_presets() -> dict:
    presets = storage.result_store.list_presets()
    return {"count": len(presets), "presets": presets}


@router.post("/presets", summary="Simpan preset pipeline")
async def create_preset(payload: PresetPayload) -> dict:
    try:
        pipeline.validate_steps(payload.steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return storage.result_store.save_preset(payload.name, payload.steps)


@router.delete("/presets/{preset_id}", summary="Hapus preset")
async def delete_preset(preset_id: str) -> dict:
    if not storage.result_store.delete_preset(preset_id):
        raise HTTPException(status_code=404, detail="Preset tidak ditemukan.")
    return {"deleted": preset_id}


# --------------------------------------------------------------------------
# Penyimpanan & tautan berbagi
# --------------------------------------------------------------------------


@router.get("/store/stats", summary="Statistik penyimpanan hasil")
async def store_stats() -> dict:
    return storage.result_store.stats()


@router.post("/store", summary="Simpan gambar & buat tautan berbagi")
async def store_image(
    file: UploadFile = File(...),
    format: str | None = Form(None),
    quality: int | None = Form(None),
    ttl_minutes: int = Form(0),
) -> dict:
    """Simpan gambar yang diunggah dan kembalikan tautan `/s/{token}`."""
    image = await read_upload(file)
    data, mime, extension = image_ops.encode(image, format, quality)
    item = storage.result_store.save(data, f"gambar.{extension}", mime, ttl_minutes or None)
    return {
        "token": item.token,
        "url": f"/s/{item.token}",
        "name": item.name,
        "mime": item.mime,
        "bytes": item.size,
        "expires_at": item.expires_at,
    }


@router.delete("/store/{token}", summary="Hapus hasil tersimpan")
async def delete_stored(token: str) -> dict:
    if not storage.result_store.delete(token):
        raise HTTPException(status_code=404, detail="Tautan tidak ditemukan.")
    return {"deleted": token}
