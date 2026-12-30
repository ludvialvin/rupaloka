"""Penghapusan latar belakang memakai model ONNX U^2-Net (u2netp)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

from app import logging_setup
from app.config import settings

MODEL_NAME = "u2netp.onnx"
DOWNLOAD_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"

_lock = threading.Lock()
_session = None


class ModelUnavailable(RuntimeError):
    """Model latar belum tersedia (belum diunduh)."""


def model_path() -> Path:
    return settings.model_dir / MODEL_NAME


def is_available() -> bool:
    return model_path().exists()


def get_session():
    """Muat sesi u2netp sekali saja."""
    global _session
    if _session is not None:
        return _session
    path = model_path()
    if not path.exists():
        raise ModelUnavailable(
            f"Model {MODEL_NAME} belum ada. Jalankan: python scripts/download_model.py --background"
        )
    import onnxruntime as ort

    with _lock:
        if _session is None:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            providers = ["CPUExecutionProvider"]
            _session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            logging_setup.log_event(
                logging_setup.get_logger("rupaloka.bgremove"),
                "bg_model_loaded",
                model=MODEL_NAME,
                providers=_session.get_providers(),
            )
    return _session


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = arr - arr.min()
    peak = arr.max()
    return arr / peak if peak > 1e-8 else arr


def _infer_mask(image: Image.Image) -> np.ndarray:
    """Hasilkan mask alpha (float 0..1) seukuran gambar asli."""
    session = get_session()
    inputs = session.get_inputs()[0]
    shape = inputs.shape
    size = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 320

    resized = image.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

    outputs = session.run(None, {inputs.name: tensor})
    # Model u2net mengembalikan beberapa peta; yang pertama adalah prediksi utama.
    pred = np.asarray(outputs[0]).squeeze()
    mask = _normalize(pred)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    mask_img = mask_img.resize(image.size, Image.BILINEAR)
    return np.asarray(mask_img, dtype=np.float32) / 255.0


def remove_background(
    image: Image.Image,
    threshold: float = 0.5,
    feather: float = 1.0,
    background: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Hapus latar gambar.

    threshold : ambang batas mask (0..1) untuk menegaskan tepi.
    feather   : radius penghalusan tepi.
    background: warna latar pengganti; None berarti transparan (RGBA).
    """
    rgb = image.convert("RGB")
    mask = _infer_mask(rgb)
    if threshold > 0:
        mask = np.clip((mask - threshold) / max(1e-6, 1.0 - threshold) + threshold, 0.0, 1.0)
    alpha = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8), mode="L")
    if feather > 0:
        from PIL import ImageFilter

        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=feather))

    if background is None:
        out = rgb.convert("RGBA")
        out.putalpha(alpha)
        return out
    canvas = Image.new("RGB", rgb.size, background)
    canvas.paste(rgb, mask=alpha)
    return canvas


def run_pool(func, *args, **kwargs):
    """Placeholder untuk pemakaian sinkron; API memakai run_in_pool dari superres."""
    return func(*args, **kwargs)
