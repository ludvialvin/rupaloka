"""Endpoint pemrosesan gambar: upscale, enhance, edit, crop, konversi, pipeline, batch."""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import logging_setup
from app.deps import decode_upload, image_response, raw_response, read_upload
from app.services import bgremove, image_ops, pipeline, superres
from app.services import quality as imgquality
from app.services.jobs import job_store, zip_bytes

logger = logging.getLogger("rupaloka.images")
router = APIRouter(prefix="/api", tags=["gambar"])


# --------------------------------------------------------------------------
# Skema
# --------------------------------------------------------------------------


class PipelineRequest(BaseModel):
    """Rantai operasi yang dijalankan pada satu gambar."""

    steps: list[dict[str, Any]] = Field(..., min_length=1, max_length=20)
    format: str | None = None
    quality: int | None = Field(default=None, ge=1, le=100)


class QualityRequest(BaseModel):
    """Perbandingan kualitas antara gambar asli dan hasil (data URI/base64)."""

    original: str
    enhanced: str


# --------------------------------------------------------------------------
# Enhance (AI upscale)
# --------------------------------------------------------------------------


@router.post("/upscale", summary="Enhance 3x dengan model Sub-Pixel CNN")
async def api_upscale(
    file: UploadFile = File(...),
    format: str | None = Form(None),
    quality: int | None = Form(None),
    sharpen: bool = Form(False),
    denoise: float = Form(0.0),
    white_balance: float = Form(0.0),
) -> Any:
    """Perbesar gambar 3x dan opsional bersihkan noise / perbaiki warna lebih dulu."""
    image = await read_upload(file)
    prepared = imgquality.preprocess(image, denoise_strength=denoise, white_balance=white_balance)
    try:
        result = await superres.upscale_async(prepared, sharpen=sharpen)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logging_setup.record_inference("upscale", 0.0, ok=False)
        raise HTTPException(status_code=500, detail=f"Inferensi model gagal: {exc}") from exc
    return image_response(result, format, quality, "upscaled")


# --------------------------------------------------------------------------
# Enhance dasar
# --------------------------------------------------------------------------


@router.post("/enhance", summary="Penyesuaian dasar kecerahan/kontras/saturasi/ketajaman")
async def api_enhance(
    file: UploadFile = File(...),
    brightness: float = Form(1.0),
    contrast: float = Form(1.0),
    saturation: float = Form(1.0),
    sharpness: float = Form(1.0),
    auto_levels: bool = Form(False),
    white_balance: float = Form(0.0),
    denoise: float = Form(0.0),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Enhance dasar dengan opsi tambahan auto-levels, white balance, dan denoise."""
    for name, value in {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "sharpness": sharpness,
    }.items():
        if not 0.0 <= value <= 3.0:
            raise HTTPException(status_code=422, detail=f"Nilai {name} harus 0.0 - 3.0.")
    if not 0.0 <= white_balance <= 1.0:
        raise HTTPException(status_code=422, detail="white_balance harus 0.0 - 1.0.")
    if not 0.0 <= denoise <= 3.0:
        raise HTTPException(status_code=422, detail="denoise harus 0.0 - 3.0.")

    image = await read_upload(file)
    prepared = imgquality.preprocess(image, denoise_strength=denoise, white_balance=white_balance)
    result = image_ops.enhance_basic(prepared, brightness, contrast, saturation, sharpness)
    if auto_levels:
        result = imgquality.auto_levels(result)
    return image_response(result, format, quality, "enhanced")


# --------------------------------------------------------------------------
# Edit
# --------------------------------------------------------------------------


@router.post("/edit", summary="Operasi edit ringan")
async def api_edit(
    file: UploadFile = File(...),
    operation: str = Form(...),
    value: float = Form(0.0),
    width: int = Form(0),
    left: int = Form(0),
    top: int = Form(0),
    right: int = Form(0),
    bottom: int = Form(0),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Grayscale, flip, rotate, rotate_free, blur, sharpen, resize, atau crop."""
    image = await read_upload(file)
    op = operation.lower().strip()

    if op == "grayscale":
        result = image_ops.grayscale(image)
    elif op == "flip":
        result = image_ops.flip(image, horizontal=value >= 0)
    elif op == "rotate":
        result = image_ops.rotate(image, value or 90)
    elif op == "rotate_free":
        result = image_ops.rotate_free(image, value)
    elif op == "blur":
        result = image_ops.blur(image, value or 2.0)
    elif op == "sharpen":
        result = imgquality.sharpen(image, value or 1.5)
    elif op == "resize":
        if width <= 0:
            raise HTTPException(status_code=422, detail="Parameter width wajib > 0 untuk resize.")
        result = image_ops.resize(image, width)
    elif op == "crop":
        try:
            result = image_ops.crop(image, left, top, right, bottom)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        raise HTTPException(
            status_code=422,
            detail=(
                "Operasi tidak dikenal. Pilihan: grayscale, flip, rotate, rotate_free, "
                "blur, sharpen, resize, crop."
            ),
        )
    return image_response(result, format, quality, op)


# --------------------------------------------------------------------------
# Konversi
# --------------------------------------------------------------------------


@router.post("/convert", summary="Konversi format gambar")
async def api_convert(
    file: UploadFile = File(...),
    format: str = Form("WEBP"),
    quality: int = Form(85),
) -> Any:
    """Konversi ke JPEG/PNG/WEBP dengan kualitas yang dapat diatur."""
    target = (format or "").upper().strip()
    if target not in image_ops.OUTPUT_FORMATS:
        raise HTTPException(status_code=422, detail="Format didukung: JPEG, PNG, WEBP.")
    image = await read_upload(file)
    data, mime, extension = image_ops.encode(image, target, quality)
    return raw_response(data, mime, f"gambar.{extension}")


# --------------------------------------------------------------------------
# Kualitas & analisis
# --------------------------------------------------------------------------


@router.post("/analyze", summary="Skor ketajaman dan statistik gambar")
async def api_analyze(file: UploadFile = File(...)) -> dict:
    """Kembalikan ukuran, skor ketajaman, dan rata-rata kanal."""
    image = await read_upload(file)
    return {
        "width": image.width,
        "height": image.height,
        "megapixels": round(image.width * image.height / 1e6, 2),
        "sharpness": round(imgquality.sharpness_score(image), 2),
        "denoise_recommended": imgquality.sharpness_score(image) < 50,
    }


# --------------------------------------------------------------------------
# Hapus latar
# --------------------------------------------------------------------------


@router.post("/remove-background", summary="Hapus latar belakang (U^2-Net)")
async def api_remove_background(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
    feather: float = Form(1.0),
    background: str = Form(""),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Hapus latar; hasil transparan (PNG/WEBP) atau berlatar warna solid."""
    image = await read_upload(file)
    bg_color = None
    if background.strip():
        try:
            parts = [int(p) for p in background.replace(" ", "").split(",")]
            if len(parts) != 3 or any(not 0 <= p <= 255 for p in parts):
                raise ValueError
            bg_color = (parts[0], parts[1], parts[2])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="background harus format 'R,G,B' (0-255).") from exc
    try:
        result = await superres.run_in_pool(
            bgremove.remove_background,
            image,
            threshold=threshold,
            feather=feather,
            background=bg_color,
        )
    except bgremove.ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Gagal menghapus latar: {exc}") from exc
    # Latar transparan membutuhkan format yang mendukung alpha.
    target_format = image_ops.normalize_format(format)
    if bg_color is None and target_format in image_ops.NO_ALPHA:
        target_format = "PNG"
    return image_response(result, target_format, quality, "no-bg")


# --------------------------------------------------------------------------
# Watermark
# --------------------------------------------------------------------------


@router.post("/watermark", summary="Tambahkan watermark gambar")
async def api_watermark(
    file: UploadFile = File(...),
    logo: UploadFile | None = File(None),
    text: str = Form(""),
    position: str = Form("bottom-right"),
    opacity: float = Form(0.7),
    scale: float = Form(0.05),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Watermark teks, atau logo bila file `logo` dikirim."""
    image = await read_upload(file)
    if not 0.0 <= opacity <= 1.0:
        raise HTTPException(status_code=422, detail="opacity harus 0.0 - 1.0.")
    if logo is not None:
        logo_img = decode_upload(await logo.read(), logo.filename, logo.content_type)
        result = image_ops.add_image_watermark(image, logo_img, position, opacity, max(0.02, scale * 4))
    else:
        if not text.strip():
            raise HTTPException(status_code=422, detail="Kirim 'text' atau file 'logo'.")
        result = image_ops.add_text_watermark(image, text, position, opacity, scale)
    return image_response(result, format, quality, "watermark")


# --------------------------------------------------------------------------
# Pipeline preset
# --------------------------------------------------------------------------


@router.post("/pipeline", summary="Jalankan rantai operasi (JSON)")
async def api_pipeline(
    file: UploadFile = File(...),
    steps: str = Form(
        ..., description='JSON daftar langkah, mis. [{"op":"upscale"},{"op":"sharpen","value":1.5}]'
    ),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Terapkan beberapa operasi berurutan dalam satu permintaan."""
    import json

    try:
        parsed = json.loads(steps)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"JSON tidak valid: {exc}") from exc
    # Terima bentuk daftar langsung maupun objek {"steps": [...]}.
    if isinstance(parsed, dict):
        parsed_steps = parsed.get("steps")
        format = parsed.get("format", format)
        quality = parsed.get("quality", quality)
    else:
        parsed_steps = parsed
    try:
        validated = pipeline.validate_steps(parsed_steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    image = await read_upload(file)
    try:
        result = await superres.run_in_pool(pipeline.run_pipeline, image, validated)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Pipeline gagal: {exc}") from exc
    return image_response(result, format, quality, "pipeline")


# --------------------------------------------------------------------------
# Batch (banyak gambar -> ZIP) dengan progres
# --------------------------------------------------------------------------


@router.post("/batch", summary="Proses banyak gambar sekaligus (hasil ZIP)")
async def api_batch(
    files: list[UploadFile] = File(...),
    operation: str = Form("upscale"),
    format: str | None = Form(None),
    quality: int | None = Form(None),
    steps: str = Form(""),
) -> dict:
    """Buat pekerjaan latar untuk memproses banyak gambar; pantau via /api/jobs/{id}."""
    if not files:
        raise HTTPException(status_code=422, detail="Kirim minimal satu file.")
    if len(files) > 50:
        raise HTTPException(status_code=422, detail="Maksimal 50 file per batch.")

    import json

    images: list[tuple[str, Any]] = []
    for upload in files:
        image = decode_upload(await upload.read(), upload.filename, upload.content_type)
        images.append((upload.filename or "gambar", image))

    pipeline_steps: list[dict[str, Any]] = []
    if steps.strip():
        try:
            parsed = json.loads(steps)
            pipeline_steps = parsed.get("steps", parsed) if isinstance(parsed, dict) else parsed
            if not isinstance(pipeline_steps, list) or not pipeline_steps:
                raise ValueError("steps harus berupa daftar tidak kosong.")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"steps tidak valid: {exc}") from exc

    job = job_store.create("batch", total=len(images))
    job_store.update(job, message=f"Menunggu {len(images)} gambar")

    def worker(current_job) -> None:
        entries: list[tuple[str, bytes]] = []
        results: list[dict[str, Any]] = []
        for index, (name, image) in enumerate(images, start=1):
            started = time.perf_counter()
            try:
                if pipeline_steps:
                    processed = pipeline.run_pipeline(image, pipeline_steps)
                elif operation == "upscale":
                    processed = imgquality.preprocess(image)
                    processed = superres.upscale(processed)
                elif operation == "enhance":
                    processed = image_ops.enhance_basic(image, 1.1, 1.08, 1.05, 1.3)
                elif operation == "grayscale":
                    processed = image_ops.grayscale(image)
                elif operation == "remove-background":
                    processed = bgremove.remove_background(image)
                else:
                    raise ValueError(f"Operasi batch tidak dikenal: {operation}")
                data, mime, extension = image_ops.encode(
                    processed, format or ("PNG" if operation == "remove-background" else None), quality or 90
                )
                stem = name.rsplit(".", 1)[0][:60] or "gambar"
                entries.append((f"{stem}.{extension}", data))
                results.append(
                    {
                        "name": name,
                        "ok": True,
                        "output": f"{stem}.{extension}",
                        "bytes": len(data),
                        "seconds": round(time.perf_counter() - started, 2),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - lanjutkan sisa gambar
                logger.warning("Batch item %s gagal: %s", name, exc)
                results.append({"name": name, "ok": False, "error": str(exc)})
            job_store.update(
                current_job,
                completed=index,
                message=f"{index}/{len(images)} gambar",
                items=list(results),
            )

        if not entries:
            raise RuntimeError("Semua gambar gagal diproses.")
        current_job.result = zip_bytes(entries)
        current_job.result_name = f"rupaloka-batch-{current_job.id}.zip"
        current_job.result_mime = "application/zip"
        current_job.message = f"{len(entries)} gambar selesai"
        logging_setup.log_event(logger, "batch_done", job_id=current_job.id, outputs=len(entries))

    job_store.submit(job, worker)
    return {"job": job.to_dict(), "poll": f"/api/jobs/{job.id}"}


# --------------------------------------------------------------------------
# Perbandingan kualitas
# --------------------------------------------------------------------------


@router.post("/compare-quality", summary="Hitung PSNR & SSIM antara dua gambar")
async def api_compare_quality(file: UploadFile = File(...), reference: UploadFile = File(...)) -> dict:
    """Bandingkan gambar hasil (`file`) dengan gambar acuan (`reference`)."""
    enhanced = await read_upload(file)
    original = await read_upload(reference)
    return imgquality.compare_quality(original, enhanced)
