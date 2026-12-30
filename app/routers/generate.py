"""Endpoint fitur generasi gambar: dataset, pelatihan, dan pembangkitan.

Alur pemakaian:
1. Unggah contoh gambar  -> `POST /api/generate/datasets`
2. Latih model           -> `POST /api/generate/train`  (pakai dataset atau unggahan langsung)
3. Bangkitkan gambar     -> `POST /api/generate` atau `POST /api/generate/preview`
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import logging_setup
from app.deps import decode_upload, image_response
from app.services import generate as gen
from app.services import superres
from app.services.storage import result_store

logger = logging.getLogger("rupaloka.generate")
router = APIRouter(prefix="/api/generate", tags=["generasi"])

MAX_EXAMPLES = 40


# --------------------------------------------------------------------------
# Skema
# --------------------------------------------------------------------------


class TrainRequest(BaseModel):
    """Pelatihan memakai dataset yang sudah tersimpan."""

    dataset_id: str
    name: str = Field(default="Model saya", max_length=80)
    colors: int = Field(default=16, ge=4, le=64)
    cell: int = Field(default=16, ge=8, le=64)


# --------------------------------------------------------------------------
# Utilitas internal
# --------------------------------------------------------------------------


def _load_model(model_id: str) -> gen.GenerateModel:
    payload = result_store.get_model_payload(model_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Model tidak ditemukan.")
    try:
        return gen.GenerateModel.from_json(payload)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=500, detail=f"Model rusak: {exc}") from exc


def _persist_model(model: gen.GenerateModel) -> dict[str, Any]:
    result_store.save_model(model.id, model.name, model.to_json(), model.created_at)
    return model.summary()


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


@router.post("/datasets", summary="Unggah dataset contoh gambar")
async def create_dataset(
    files: list[UploadFile] = File(...),
    name: str = Form("Dataset saya"),
) -> dict:
    """Simpan contoh gambar sebagai dataset yang dapat dipakai berulang kali."""
    if not files:
        raise HTTPException(status_code=422, detail="Unggah minimal satu gambar contoh.")
    if len(files) > MAX_EXAMPLES:
        raise HTTPException(status_code=422, detail=f"Maksimal {MAX_EXAMPLES} gambar contoh.")

    raw_images: list[bytes] = []
    for upload in files:
        raw = await upload.read()
        # Validasi isinya benar-benar gambar sebelum disimpan.
        decode_upload(raw, upload.filename, upload.content_type)
        raw_images.append(raw)

    saved = result_store.save_dataset(name, raw_images)
    logging_setup.log_event(logger, "dataset_saved", dataset_id=saved["id"], count=saved["count"])
    return {**saved, "message": f"{saved['count']} contoh gambar disimpan."}


@router.get("/datasets", summary="Daftar dataset")
async def list_datasets() -> dict:
    datasets = result_store.list_datasets()
    return {"count": len(datasets), "datasets": datasets}


@router.delete("/datasets/{dataset_id}", summary="Hapus dataset")
async def delete_dataset(dataset_id: str) -> dict:
    if not result_store.delete_dataset(dataset_id):
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")
    return {"deleted": dataset_id}


# --------------------------------------------------------------------------
# Pelatihan
# --------------------------------------------------------------------------


def _train_from_bytes(
    raws: list[bytes],
    name: str,
    colors: int,
    cell: int,
) -> gen.GenerateModel:
    if not raws:
        raise HTTPException(status_code=422, detail="Tidak ada gambar contoh untuk dilatih.")
    if len(raws) > MAX_EXAMPLES:
        raise HTTPException(status_code=422, detail=f"Maksimal {MAX_EXAMPLES} gambar contoh.")
    images = [decode_upload(raw) for raw in raws]
    try:
        return gen.train(images, name=name, colors=colors, cell=cell)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/train", summary="Latih model dari dataset tersimpan")
async def train_from_dataset(request: TrainRequest) -> dict:
    """Latih model generatif memakai dataset yang sudah diunggah."""
    raws = result_store.get_dataset_images(request.dataset_id)
    if raws is None:
        raise HTTPException(status_code=404, detail="Dataset tidak ditemukan.")

    def work() -> gen.GenerateModel:
        return _train_from_bytes(raws, request.name, request.colors, request.cell)

    try:
        model = await superres.run_in_pool(work)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Pelatihan gagal: {exc}") from exc
    return {"model": _persist_model(model), "message": f"Model '{model.name}' selesai dilatih."}


@router.post("/train-upload", summary="Latih model langsung dari unggahan")
async def train_from_upload(
    files: list[UploadFile] = File(...),
    name: str = Form("Model saya"),
    colors: int = Form(16),
    cell: int = Form(16),
    save_dataset: bool = Form(False),
) -> dict:
    """Latih model dari gambar yang diunggah, tanpa menyimpan dataset lebih dulu."""
    if not files:
        raise HTTPException(status_code=422, detail="Unggah minimal satu gambar contoh.")
    raws = [await upload.read() for upload in files]
    colors = int(max(4, min(64, colors)))
    cell = int(max(8, min(64, cell)))

    def work() -> gen.GenerateModel:
        return _train_from_bytes(raws, name, colors, cell)

    try:
        model = await superres.run_in_pool(work)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Pelatihan gagal: {exc}") from exc

    dataset_id = None
    if save_dataset:
        dataset_id = result_store.save_dataset(name, raws)["id"]
    return {
        "model": _persist_model(model),
        "dataset_id": dataset_id,
        "message": f"Model '{model.name}' selesai dilatih dari {model.samples} contoh.",
    }


# --------------------------------------------------------------------------
# Model tersimpan
# --------------------------------------------------------------------------


@router.get("/models", summary="Daftar model generatif")
async def list_models() -> dict:
    models = result_store.list_models()
    return {"count": len(models), "models": models}


@router.get("/models/{model_id}", summary="Detail satu model")
async def get_model(model_id: str) -> dict:
    model = _load_model(model_id)
    summary = model.summary()
    summary["perplexity"] = gen.perplexity(model)
    return summary


@router.delete("/models/{model_id}", summary="Hapus model")
async def delete_model(model_id: str) -> dict:
    if not result_store.delete_model(model_id):
        raise HTTPException(status_code=404, detail="Model tidak ditemukan.")
    return {"deleted": model_id}


# --------------------------------------------------------------------------
# Generasi
# --------------------------------------------------------------------------


async def _generate_one(
    model_id: str,
    seed: int | None,
    prompt: str,
    creativity: float,
    texture: float,
    smooth: bool,
    width: int,
    height: int,
):
    model = _load_model(model_id)

    def work():
        started = time.perf_counter()
        image = gen.generate(
            model,
            seed=seed,
            prompt_colors=gen.parse_prompt(prompt),
            creativity=creativity,
            texture=texture,
            smooth=smooth,
            width=width or None,
            height=height or None,
        )
        logging_setup.record_inference("generate", time.perf_counter() - started, ok=True)
        return image, time.perf_counter() - started

    try:
        image, elapsed = await superres.run_in_pool(work)
    except Exception as exc:  # noqa: BLE001
        logging_setup.record_inference("generate", 0.0, ok=False)
        raise HTTPException(status_code=500, detail=f"Generasi gagal: {exc}") from exc
    logging_setup.log_event(logger, "generate_done", model_id=model_id, seed=seed, seconds=round(elapsed, 3))
    return image, seed


@router.post("/preview", summary="Bangkitkan satu gambar (pratinjau)")
async def preview(
    model_id: str = Form(...),
    seed: int | None = Form(None),
    prompt: str = Form(""),
    creativity: float = Form(0.35),
    texture: float = Form(1.0),
    smooth: bool = Form(True),
    width: int = Form(0),
    height: int = Form(0),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Bangkitkan satu gambar dan kembalikan sebagai berkas gambar."""
    if not 0.0 <= creativity <= 1.0:
        raise HTTPException(status_code=422, detail="creativity harus 0.0 - 1.0.")
    if not 0.0 <= texture <= 2.0:
        raise HTTPException(status_code=422, detail="texture harus 0.0 - 2.0.")
    image, actual_seed = await _generate_one(
        model_id, seed, prompt, creativity, texture, smooth, width, height
    )
    response = image_response(image, format, quality, "generated")
    response.headers["X-Generate-Seed"] = str(actual_seed if actual_seed is not None else "")
    return response


@router.post("/batch", summary="Bangkitkan beberapa gambar sekaligus (ZIP)")
async def generate_batch(
    model_id: str = Form(...),
    count: int = Form(4),
    seed: int | None = Form(None),
    prompt: str = Form(""),
    creativity: float = Form(0.35),
    texture: float = Form(1.0),
    smooth: bool = Form(True),
    width: int = Form(0),
    height: int = Form(0),
    format: str | None = Form(None),
    quality: int | None = Form(None),
) -> Any:
    """Bangkitkan `count` gambar (maks 16) dan unduh sebagai satu ZIP."""
    from app.deps import raw_response
    from app.services.image_ops import encode
    from app.services.jobs import zip_bytes

    count = int(max(1, min(16, count)))
    model = _load_model(model_id)

    def work() -> list[tuple[str, bytes]]:
        entries: list[tuple[str, bytes]] = []
        base_seed = seed if seed is not None else gen.noise_seed()
        for index in range(count):
            image = gen.generate(
                model,
                seed=base_seed + index,
                prompt_colors=gen.parse_prompt(prompt),
                creativity=creativity,
                texture=texture,
                smooth=smooth,
                width=width or None,
                height=height or None,
            )
            data, _mime, extension = encode(image, format, quality)
            entries.append((f"generated-{index + 1:02d}-seed{base_seed + index}.{extension}", data))
        return entries

    try:
        entries = await superres.run_in_pool(work)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Generasi batch gagal: {exc}") from exc

    logging_setup.log_event(logger, "generate_batch", model_id=model_id, count=count)
    return raw_response(zip_bytes(entries), "application/zip", f"rupaloka-generated-{model_id}.zip")


@router.get("/colors", summary="Warna codebook sebuah model")
async def model_colors(model_id: str) -> dict:
    """Palet warna hasil pelatihan (dipakai UI sebagai saran prompt)."""
    model = _load_model(model_id)
    return {
        "model_id": model.id,
        "name": model.name,
        "colors": [gen._rgb_to_hex(color) for color in model.palette],
        "perplexity": gen.perplexity(model),
        "texture_std": round(model.texture_std, 2),
        "grid": [model.grid_w, model.grid_h],
        "cell_size": model.cell,
        "samples": model.samples,
    }
