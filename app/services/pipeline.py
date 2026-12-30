"""Preset pipeline: rantai operasi yang dapat disimpan dan dijalankan ulang."""

from __future__ import annotations

import uuid
from typing import Any

from PIL import Image

from app.services import image_ops, quality, superres


def _apply_step(image: Image.Image, step: dict[str, Any]) -> Image.Image:
    """Jalankan satu langkah pipeline terhadap gambar."""
    op = str(step.get("op", "")).lower().strip()
    if op == "enhance":
        return image_ops.enhance_basic(
            image,
            brightness=float(step.get("brightness", 1.0)),
            contrast=float(step.get("contrast", 1.0)),
            saturation=float(step.get("saturation", 1.0)),
            sharpness=float(step.get("sharpness", 1.0)),
        )
    if op == "grayscale":
        return image_ops.grayscale(image)
    if op == "flip":
        return image_ops.flip(image, horizontal=float(step.get("value", 1)) >= 0)
    if op == "rotate":
        return image_ops.rotate(image, float(step.get("value", 90)))
    if op == "rotate_free":
        return image_ops.rotate_free(image, float(step.get("value", 0)))
    if op == "blur":
        return image_ops.blur(image, float(step.get("value", 2.0)))
    if op == "sharpen":
        return quality.sharpen(image, float(step.get("value", 1.0)))
    if op == "denoise":
        return quality.denoise(image, float(step.get("value", 1.0)))
    if op == "white_balance":
        return quality.auto_white_balance(image, float(step.get("value", 1.0)))
    if op == "auto_levels":
        return quality.auto_levels(image)
    if op == "resize":
        width = int(step.get("width", 0))
        if width <= 0:
            raise ValueError("Langkah resize membutuhkan 'width' > 0.")
        height = int(step["height"]) if step.get("height") else None
        return image_ops.resize(image, width, height)
    if op == "crop":
        return image_ops.crop(
            image, int(step["left"]), int(step["top"]), int(step["right"]), int(step["bottom"])
        )
    if op == "watermark":
        return image_ops.add_text_watermark(
            image,
            str(step.get("text", "")),
            position=str(step.get("position", "bottom-right")),
            opacity=float(step.get("opacity", 0.6)),
            scale=float(step.get("scale", 0.05)),
        )
    if op == "upscale":
        img = quality.preprocess(
            image,
            denoise_strength=float(step.get("denoise", 0.0)),
            white_balance=float(step.get("white_balance", 0.0)),
        )
        return superres.upscale(img, sharpen=bool(step.get("sharpen", False)))
    if op == "bgremove":
        from app.services import bgremove

        return bgremove.remove_background(image)
    raise ValueError(f"Operasi pipeline tidak dikenal: '{op}'")


def run_pipeline(image: Image.Image, steps: list[dict[str, Any]]) -> Image.Image:
    """Terapkan seluruh langkah secara berurutan."""
    current = image.convert("RGB")
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"Langkah #{index + 1} harus berupa objek.")
        try:
            current = _apply_step(current, step)
        except KeyError as exc:
            raise ValueError(f"Langkah #{index + 1} ({step.get('op')}) kehilangan parameter {exc}.") from exc
    return current


def new_preset_id() -> str:
    return uuid.uuid4().hex[:10]


KNOWN_OPS = {
    "enhance",
    "grayscale",
    "flip",
    "rotate",
    "rotate_free",
    "blur",
    "sharpen",
    "denoise",
    "white_balance",
    "auto_levels",
    "resize",
    "crop",
    "watermark",
    "upscale",
    "bgremove",
}


def validate_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Periksa bentuk langkah pipeline tanpa menjalankannya."""
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps harus berupa daftar tidak kosong.")
    if len(steps) > 20:
        raise ValueError("Maksimal 20 langkah per pipeline.")
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(f"Langkah #{index} harus berupa objek.")
        op = str(step.get("op", "")).lower().strip()
        if op not in KNOWN_OPS:
            raise ValueError(f"Langkah #{index}: operasi '{op}' tidak dikenal.")
    return steps
