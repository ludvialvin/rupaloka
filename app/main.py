"""Rupaloka - backend FastAPI untuk edit & enhance gambar.

Jalankan: uvicorn app.main:app --reload
Dokumentasi API: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app import logging_setup
from app.config import BASE_DIR, settings
from app.routers import generate, images, system
from app.security import RateLimitMiddleware, require_token
from app.services import bgremove, storage
from app.services.jobs import job_store

logging_setup.setup_logging(settings.log_level, settings.log_json)
logger = logging.getLogger("rupaloka.main")

# Batas keamanan Pillow terhadap gambar "decompression bomb".
Image.MAX_IMAGE_PIXELS = settings.max_pixels

STATIC_DIR = BASE_DIR / "app" / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Siapkan sumber daya saat start dan bersihkan saat shutdown."""
    logging_setup.log_event(
        logger,
        "startup",
        version=settings.version,
        auth=settings.auth_enabled,
        model_ready=settings.superres_model.exists(),
        background_model=bgremove.is_available(),
    )
    yield
    job_store.shutdown()
    logging_setup.log_event(logger, "shutdown")


app = FastAPI(
    title=settings.app_name,
    description=(
        "API sederhana untuk enhance dan mengedit gambar: upscale 3× (ONNX Sub-Pixel CNN), "
        "penyesuaian warna, edit ringan, crop, watermark, hapus latar, batch ZIP, pipeline, "
        "serta generasi gambar dari model yang dilatih dengan contoh Anda sendiri."
    ),
    version=settings.version,
    lifespan=lifespan,
)

app.add_middleware(RateLimitMiddleware)

# Router API diproteksi token opsional (bila RUPALOKA_API_TOKEN diisi).
protected = [Depends(require_token)]
app.include_router(images.router, dependencies=protected)
app.include_router(system.router, dependencies=protected)
app.include_router(generate.router, dependencies=protected)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Catat durasi & status setiap permintaan, dan tangani galat tak terduga."""
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logging_setup.record_request(request.url.path, request.method, 500, time.perf_counter() - started)
        logger.exception("Permintaan gagal: %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Kesalahan internal server."})
    duration = time.perf_counter() - started
    logging_setup.record_request(request.url.path, request.method, response.status_code, duration)
    response.headers["X-Process-Time-Ms"] = f"{duration * 1000:.1f}"
    return response


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Halaman utama antarmuka."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/s/{token}", include_in_schema=False)
async def share_page(token: str):
    """Tautan berbagi publik untuk hasil tersimpan."""
    row = storage.result_store.get_by_token(token)
    if row is None:
        return JSONResponse(status_code=404, content={"detail": "Tautan tidak ditemukan atau kedaluwarsa."})
    return FileResponse(STATIC_DIR / "share.html")


# Aset statis dipasang paling akhir agar rute API tetap diutamakan.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/api/share/{token}", include_in_schema=False)
async def share_meta(token: str) -> dict:
    """Metadata hasil tersimpan (dipakai halaman berbagi)."""
    row = storage.result_store.get_by_token(token)
    if row is None:
        return JSONResponse(status_code=404, content={"detail": "Tautan tidak ditemukan."})
    return {
        "token": row["token"],
        "name": row["name"],
        "mime": row["mime"],
        "bytes": row["size"],
        "created_at": row["created_at"],
        "expires_at": row["expires_at"],
        "raw_url": f"/raw/{token}",
    }


@app.get("/raw/{token}", include_in_schema=False)
async def share_raw(token: str):
    """Isi gambar untuk tautan berbagi."""
    from fastapi.responses import Response

    row = storage.result_store.get_by_token(token)
    if row is None:
        return JSONResponse(status_code=404, content={"detail": "Tautan tidak ditemukan."})
    return Response(
        content=row["data"],
        media_type=row["mime"],
        headers={"Cache-Control": "public, max-age=3600"},
    )
