"""Upscaling gambar dengan model ONNX Sub-Pixel CNN (super-resolution-10).

Model menerima satu kanal Y (224x224) dan menghasilkan 672x672 (skala 3x).
Gambar diubah ke ruang warna YCbCr, kanal Y di-upscale dengan model,
lalu kanal Cb/Cr diperbesar secara bilinear agar warna tetap konsisten.

Modul ini juga menyediakan:
- pemilihan provider (GPU bila tersedia, fallback CPU),
- cache sesi per konfigurasi thread,
- inferensi asinkron di thread pool agar event loop FastAPI tetap responsif,
- pemeriksaan integritas model (SHA-256).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from app import logging_setup
from app.config import settings

logger = logging.getLogger("rupaloka.superres")

SCALE = 3
NATIVE_PATCH = 224
OUT_PATCH = NATIVE_PATCH * SCALE

# SHA-256 model resmi super-resolution-10.onnx (± 240 KB), dihitung dari
# https://github.com/onnx/models/raw/main/validated/vision/super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx
EXPECTED_SHA256 = "85f36ff88cc504a24af5e0602148bc56a8aa09a58eca8c0da2756f3e8186035e"

_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rupaloka-infer")
_sessions: dict[tuple[int, str], ort.InferenceSession] = {}
_sessions_lock = threading.Lock()
_session_errors: dict[tuple[int, str], str] = {}


def _available_providers() -> list[str]:
    """Provider ORT yang tersedia, GPU lebih dulu bila diizinkan."""
    available = ort.get_available_providers()
    preferred: list[str] = []
    if settings.prefer_gpu:
        for name in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
            if name in available:
                preferred.append(name)
    preferred.append("CPUExecutionProvider")
    return preferred


def model_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path: Path | None = None) -> tuple[bool, str]:
    """Periksa keberadaan & checksum model. Kembalikan (ok, pesan)."""
    target = path or settings.superres_model
    if not target.exists():
        return False, f"Model tidak ditemukan: {target}"
    actual = model_sha256(target)
    if actual != EXPECTED_SHA256:
        return False, f"Checksum model tidak cocok (dapat {actual[:16]}…)."
    return True, "ok"


def get_session(threads: int | None = None) -> ort.InferenceSession:
    """Ambil sesi ONNX (cache per jumlah thread). Thread-safe dan lazy."""
    thread_count = settings.onnx_threads if threads is None else threads
    providers = _available_providers()
    key = (thread_count, providers[0])
    cached = _sessions.get(key)
    if cached is not None:
        return cached
    with _sessions_lock:
        cached = _sessions.get(key)
        if cached is not None:
            return cached
        model_path = settings.superres_model
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {model_path}. Jalankan: python scripts/download_model.py"
            )
        if model_path.name == "super-resolution-10.onnx" and not verify_model(model_path)[0]:
            logger.warning("Checksum model super-resolution tidak cocok; tetap memuat model lokal.")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if thread_count > 0:
            options.intra_op_num_threads = thread_count
        try:
            session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
            _session_errors.pop(key, None)
        except Exception as exc:  # provider GPU gagal -> fallback CPU
            logger.warning("Gagal memuat dengan provider %s: %s; fallback CPU", providers[0], exc)
            session = ort.InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            _session_errors[key] = str(exc)
        _sessions[key] = session
        logging_setup.log_event(
            logger, "model_loaded", model=model_path.name, providers=session.get_providers()
        )
        return session


def active_providers() -> list[str]:
    """Provider yang benar-benar dipakai sesi aktif."""
    try:
        return get_session().get_providers()
    except Exception:
        return []


def session_cache_info() -> dict:
    return {"sessions": len(_sessions), "keys": [f"{t}:{p}" for (t, p) in _sessions]}


# --------------------------------------------------------------------------
# Pipeline gambar
# --------------------------------------------------------------------------


def _ycbcr_channels(rgb: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(rgb.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


def _merge_ycbcr(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> Image.Image:
    cb = cb - 0.5
    cr = cr - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = np.stack([r, g, b], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    return Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _predict_tile(session: ort.InferenceSession, y_tile: np.ndarray) -> np.ndarray:
    inp = y_tile[None, None, :, :].astype(np.float32)
    out = session.run(None, {"input": inp})[0]
    return np.clip(out[0, 0], 0.0, 1.0)


def _upscale_sync(
    image: Image.Image,
    tile: int = NATIVE_PATCH,
    progress: object | None = None,
    sharpen: bool = False,
) -> Image.Image:
    """Implementasi sinkron upscale 3x dengan tiling.

    progress: callable(done_tiles, total_tiles) opsional untuk pelaporan progres.
    """
    started = time.perf_counter()
    session = get_session()
    rgb = image.convert("RGB")
    y, cb, cr = _ycbcr_channels(rgb)
    h, w = y.shape

    out_y = np.zeros((h * SCALE, w * SCALE), dtype=np.float32)

    overlap = 16
    step = max(1, tile - 2 * overlap)
    ys = list(range(0, h, step))
    xs = list(range(0, w, step))
    total = len(ys) * len(xs)
    done = 0

    for y0 in ys:
        for x0 in xs:
            ty0 = max(0, min(y0, h - tile)) if h >= tile else 0
            tx0 = max(0, min(x0, w - tile)) if w >= tile else 0
            tile_img = y[ty0 : ty0 + tile, tx0 : tx0 + tile]

            ph = max(0, tile - tile_img.shape[0])
            pw = max(0, tile - tile_img.shape[1])
            if ph or pw:
                tile_img = np.pad(tile_img, ((0, ph), (0, pw)), mode="edge")

            pred = _predict_tile(session, tile_img)

            top = overlap if ty0 > 0 else 0
            left = overlap if tx0 > 0 else 0

            oy0, ox0 = ty0 * SCALE, tx0 * SCALE
            oy1, ox1 = min(oy0 + pred.shape[0], h * SCALE), min(ox0 + pred.shape[1], w * SCALE)
            sy1, sx1 = oy1 - oy0, ox1 - ox0
            out_y[oy0:oy1, ox0:ox1] = pred[top : top + (sy1 - top), left : left + (sx1 - left)]

            done += 1
            if callable(progress):
                progress(done, total)

    out_size = (w * SCALE, h * SCALE)
    cb_img = Image.fromarray((cb * 255).astype(np.uint8), mode="L").resize(out_size, Image.BILINEAR)
    cr_img = Image.fromarray((cr * 255).astype(np.uint8), mode="L").resize(out_size, Image.BILINEAR)
    cb_out = np.asarray(cb_img, dtype=np.float32) / 255.0
    cr_out = np.asarray(cr_img, dtype=np.float32) / 255.0

    result = _merge_ycbcr(out_y, cb_out, cr_out)
    if sharpen:
        from PIL import ImageEnhance

        result = ImageEnhance.Sharpness(result).enhance(1.5)

    elapsed = time.perf_counter() - started
    logging_setup.record_inference("upscale", elapsed, ok=True, scale=SCALE)
    logging_setup.log_event(
        logger,
        "upscale_done",
        input=f"{w}x{h}",
        output=f"{w * SCALE}x{h * SCALE}",
        tiles=total,
        seconds=round(elapsed, 3),
    )
    return result


def upscale(
    image: Image.Image,
    tile: int = NATIVE_PATCH,
    progress: object | None = None,
    sharpen: bool = False,
) -> Image.Image:
    """Perbesar gambar 3x (sinkron). Lihat `upscale_async` untuk pemakaian di FastAPI."""
    return _upscale_sync(image, tile=tile, progress=progress, sharpen=sharpen)


async def upscale_async(
    image: Image.Image,
    tile: int = NATIVE_PATCH,
    progress: object | None = None,
    sharpen: bool = False,
) -> Image.Image:
    """Jalankan upscale di thread pool agar event loop tidak terblokir."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _executor, lambda: _upscale_sync(image, tile=tile, progress=progress, sharpen=sharpen)
    )


async def run_in_pool(func, *args, **kwargs):
    """Jalankan fungsi sinkron di thread pool inferensi."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, lambda: func(*args, **kwargs))


def benchmark(image: Image.Image | None = None, repeats: int = 3) -> dict:
    """Benchmark singkat upscale (gambar uji sintetis bila tidak diberikan)."""
    if image is None:
        rng = np.random.default_rng(7)
        arr = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
        image = Image.fromarray(arr, mode="RGB")
    timings: list[float] = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        _upscale_sync(image)
        timings.append(time.perf_counter() - started)
    return {
        "repeats": repeats,
        "image_size": list(image.size),
        "avg_seconds": round(sum(timings) / len(timings), 3),
        "min_seconds": round(min(timings), 3),
        "max_seconds": round(max(timings), 3),
        "providers": active_providers(),
    }
