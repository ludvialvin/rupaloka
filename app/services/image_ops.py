"""Operasi edit gambar berbasis Pillow."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from app.config import settings

# Format keluaran yang didukung beserta mode & tipe MIME.
OUTPUT_FORMATS: dict[str, tuple[str, str]] = {
    "PNG": ("image/png", "PNG"),
    "JPEG": ("image/jpeg", "JPEG"),
    "JPG": ("image/jpeg", "JPEG"),
    "WEBP": ("image/webp", "WEBP"),
}

# Format yang tidak mendukung kanal alpha.
NO_ALPHA = {"JPEG", "JPG"}


def normalize_format(value: str | None) -> str:
    """Kembalikan format keluaran yang valid (fallback ke pengaturan default)."""
    candidate = (value or settings.default_format or "PNG").strip().upper()
    return candidate if candidate in OUTPUT_FORMATS else "PNG"


def load_image(raw: bytes) -> Image.Image:
    """Buka bytes menjadi gambar RGB, sekaligus menerapkan orientasi EXIF."""
    img = Image.open(io.BytesIO(raw))
    img.load()
    img = ImageOps.exif_transpose(img)  # hormati orientasi kamera
    if img.mode in {"RGBA", "LA", "P"}:
        # Ratakan transparansi ke latar putih agar hasil konsisten di RGB.
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    if img.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
        # Gambar 16-bit/float harus dinormalkan DULU ke 8-bit. `convert("L")`
        # memotong (clip) nilai > 255 menjadi 255, sehingga seluruh detail
        # hilang sebelum autocontrast sempat bekerja.
        arr = np.asarray(img, dtype=np.float32)
        peak = float(arr.max()) if arr.size else 0.0
        if peak > 255.0:
            arr = arr * (255.0 / peak)
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")
        img = ImageOps.autocontrast(img)
    return img.convert("RGB")


# --------------------------------------------------------------------------
# Edit dasar
# --------------------------------------------------------------------------


def enhance_basic(
    image: Image.Image,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    sharpness: float = 1.0,
) -> Image.Image:
    """Penyesuaian dasar: kecerahan, kontras, saturasi, ketajaman."""
    img = image.convert("RGB")
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if saturation != 1.0:
        img = ImageEnhance.Color(img).enhance(saturation)
    if sharpness != 1.0:
        img = ImageEnhance.Sharpness(img).enhance(sharpness)
    return img


def grayscale(image: Image.Image) -> Image.Image:
    return ImageOps.grayscale(image.convert("RGB")).convert("RGB")


def flip(image: Image.Image, horizontal: bool = True) -> Image.Image:
    img = image.convert("RGB")
    return ImageOps.mirror(img) if horizontal else ImageOps.flip(img)


def rotate(image: Image.Image, degrees: float = 90) -> Image.Image:
    """Putar gambar. Nilai positif = searah jarum jam."""
    return image.convert("RGB").rotate(-degrees, expand=True, resample=Image.BICUBIC)


def blur(image: Image.Image, radius: float = 2.0) -> Image.Image:
    return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius))


def resize(image: Image.Image, width: int, height: int | None = None) -> Image.Image:
    img = image.convert("RGB")
    if height is None:
        height = max(1, round(img.height * width / img.width))
    return img.resize((max(1, width), max(1, height)), Image.LANCZOS)


def crop(
    image: Image.Image,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> Image.Image:
    """Potong gambar dengan koordinat piksel; koordinat dirapikan ke batas gambar."""
    img = image.convert("RGB")
    w, h = img.size
    left, right = sorted((max(0, min(left, w)), max(0, min(right, w))))
    top, bottom = sorted((max(0, min(top, h)), max(0, min(bottom, h))))
    if right - left < 1 or bottom - top < 1:
        raise ValueError("Area crop tidak valid (lebar/tinggi nol).")
    return img.crop((left, top, right, bottom))


def rotate_free(
    image: Image.Image, degrees: float, background: tuple[int, int, int] = (0, 0, 0)
) -> Image.Image:
    """Putar bebas dengan sudut desimal (kanvas diperluas, latar solid)."""
    img = image.convert("RGB")
    return img.rotate(-float(degrees), expand=True, resample=Image.BICUBIC, fillcolor=background)


# --------------------------------------------------------------------------
# Watermark
# --------------------------------------------------------------------------


def _load_font(size: int) -> Any:
    """Cari font TrueType yang tersedia; fallback ke font bawaan Pillow."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def add_text_watermark(
    image: Image.Image,
    text: str,
    position: str = "bottom-right",
    opacity: float = 0.6,
    scale: float = 0.05,
) -> Image.Image:
    """Tambahkan watermark teks pada gambar."""
    img = image.convert("RGB")
    if not text.strip():
        return img
    w, h = img.size
    font_size = max(12, int(min(w, h) * float(scale)))
    font = _load_font(font_size)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = max(8, int(font_size * 0.5))
    positions = {
        "top-left": (pad, pad),
        "top-right": (w - tw - pad, pad),
        "bottom-left": (pad, h - th - pad * 2),
        "bottom-right": (w - tw - pad, h - th - pad * 2),
        "center": ((w - tw) // 2, (h - th) // 2),
    }
    x, y = positions.get(position, positions["bottom-right"])
    alpha = int(max(0.0, min(1.0, opacity)) * 255)
    # Bayangan tipis agar teks tetap terbaca di latar terang.
    draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0, int(alpha * 0.6)))
    draw.text((x, y), text, font=font, fill=(255, 255, 255, alpha))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def add_image_watermark(
    image: Image.Image,
    logo: Image.Image,
    position: str = "bottom-right",
    opacity: float = 0.7,
    scale: float = 0.2,
) -> Image.Image:
    """Tempel logo (PNG transparan) sebagai watermark."""
    img = image.convert("RGB")
    w, h = img.size
    target_w = max(16, int(w * float(scale)))
    ratio = target_w / logo.width
    logo_resized = logo.convert("RGBA").resize((target_w, max(1, int(logo.height * ratio))), Image.LANCZOS)
    if opacity < 1.0:
        alpha = logo_resized.split()[-1].point(lambda p: int(p * max(0.0, min(1.0, opacity))))
        logo_resized.putalpha(alpha)
    lw, lh = logo_resized.size
    pad = max(8, int(min(w, h) * 0.02))
    positions = {
        "top-left": (pad, pad),
        "top-right": (w - lw - pad, pad),
        "bottom-left": (pad, h - lh - pad),
        "bottom-right": (w - lw - pad, h - lh - pad),
        "center": ((w - lw) // 2, (h - lh) // 2),
    }
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    overlay.paste(logo_resized, positions.get(position, positions["bottom-right"]), logo_resized)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


# --------------------------------------------------------------------------
# Encoding keluaran
# --------------------------------------------------------------------------


def encode(
    image: Image.Image,
    fmt: str | None = None,
    quality: int | None = None,
) -> tuple[bytes, str, str]:
    """Encode gambar. Kembalikan (bytes, mime, ekstensi)."""
    name = normalize_format(fmt)
    mime, pil_format = OUTPUT_FORMATS[name]
    if quality is None:
        quality = settings.default_quality
    quality = max(1, min(100, int(quality)))
    out = image
    save_kwargs: dict[str, Any] = {}

    if name in NO_ALPHA and out.mode == "RGBA":
        canvas = Image.new("RGB", out.size, (255, 255, 255))
        canvas.paste(out, mask=out.split()[-1])
        out = canvas
    elif name in NO_ALPHA:
        out = out.convert("RGB")

    if pil_format == "JPEG":
        save_kwargs.update(quality=quality, optimize=True, progressive=True, subsampling=0)
    elif pil_format == "WEBP":
        save_kwargs.update(quality=quality, method=4)
    else:  # PNG
        save_kwargs.update(optimize=True)

    buffer = io.BytesIO()
    out.save(buffer, format=pil_format, **save_kwargs)
    extension = "jpg" if pil_format == "JPEG" else pil_format.lower()
    return buffer.getvalue(), mime, extension
