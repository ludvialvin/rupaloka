"""Pembangun gambar uji di memori untuk seluruh berkas tes.

Semua fungsi mengembalikan bytes (siap dikirim ke API) atau objek
``PIL.Image`` (siap dipakai untuk pengujian tingkat layanan).
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

# Pemetaan ekstensi -> MIME untuk unggahan multipart.
MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "bmp": "image/bmp",
}


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------


def encode(image: Image.Image, fmt: str = "PNG", **kwargs: Any) -> bytes:
    """Encode gambar PIL menjadi bytes mentah."""
    buffer = io.BytesIO()
    image.save(buffer, format=fmt.upper(), **kwargs)
    return buffer.getvalue()


def png(image: Image.Image, **kwargs: Any) -> bytes:
    return encode(image, "PNG", **kwargs)


def jpeg(image: Image.Image, quality: int = 90, exif: Image.Exif | None = None) -> bytes:
    kwargs: dict[str, Any] = {"quality": quality}
    if exif is not None:
        kwargs["exif"] = exif
    return encode(image, "JPEG", **kwargs)


def webp(image: Image.Image, quality: int = 90) -> bytes:
    return encode(image, "WEBP", quality=quality)


def upload(name: str, data: bytes, content_type: str | None = None) -> tuple[str, bytes, str]:
    """Tuple siap pakai untuk parameter ``files=`` TestClient."""
    if content_type is None:
        suffix = name.rsplit(".", 1)[-1].lower()
        content_type = MIME_TYPES.get(suffix, "application/octet-stream")
    return (name, data, content_type)


# --------------------------------------------------------------------------
# Pembangun gambar
# --------------------------------------------------------------------------


def gradient(width: int = 300, height: int = 200, color: tuple[int, int, int] = (200, 60, 40)) -> Image.Image:
    """Gambar bergradasi (vektor, cepat walau ukurannya besar)."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = ((color[0] + np.arange(width)) % 256).astype(np.uint8)[None, :]
    arr[..., 1] = ((color[1] + np.arange(height)) % 256).astype(np.uint8)[:, None]
    arr[..., 2] = color[2]
    return Image.fromarray(arr, mode="RGB")


def solid(
    width: int = 32,
    height: int = 24,
    color: tuple[int, int, int] = (120, 80, 200),
    mode: str = "RGB",
) -> Image.Image:
    return Image.new(mode, (width, height), color)


def checkerboard(size: int = 64, block: int = 4) -> Image.Image:
    """Papan catur kontras tinggi -> skor ketajaman besar."""
    idx = np.arange(size)
    pattern = (((idx[:, None] // block) + (idx[None, :] // block)) % 2 * 255).astype(np.uint8)
    return Image.fromarray(np.stack([pattern] * 3, axis=-1), mode="RGB")


def rgba_transparent(width: int = 24, height: int = 16) -> Image.Image:
    """RGBA dengan alpha 0 (harus menjadi putih setelah diratakan)."""
    return Image.new("RGBA", (width, height), (255, 0, 0, 0))


def rgba_opaque(
    width: int = 24, height: int = 16, color: tuple[int, int, int, int] = (200, 20, 20, 255)
) -> Image.Image:
    return Image.new("RGBA", (width, height), color)


def rgba_half(width: int = 24, height: int = 16) -> Image.Image:
    """Merah setengah transparan -> hasil campuran pada latar putih."""
    return Image.new("RGBA", (width, height), (200, 0, 0, 128))


def i16_image(width: int = 32, height: int = 16) -> Image.Image:
    """Grayscale 16-bit ("I;16")."""
    base = np.arange(width * height, dtype=np.uint32).reshape(height, width)
    arr = ((base * 977) % 65536).astype(np.uint16)
    return Image.fromarray(arr)


def palette_image(width: int = 20, height: int = 10) -> Image.Image:
    """Gambar mode "P" dengan palet penuh."""
    img = Image.new("P", (width, height))
    palette: list[int] = []
    for i in range(256):
        palette += [i, (i * 3) % 256, (i * 7) % 256]
    img.putpalette(palette)
    for y in range(height):
        for x in range(width):
            img.putpixel((x, y), (x * 7 + y * 3) % 256)
    return img


def exif_oriented_jpeg(
    width: int = 60,
    height: int = 30,
    orientation: int = 6,
    color: tuple[int, int, int] = (10, 200, 40),
) -> bytes:
    """JPEG dengan tag EXIF Orientation (6 = perlu diputar 90 derajat)."""
    image = solid(width, height, color)
    exif = Image.Exif()
    exif[274] = orientation
    return jpeg(image, exif=exif)


def color_cast(width: int = 48, height: int = 48, color: tuple[int, int, int] = (200, 80, 60)) -> Image.Image:
    """Gambar dengan cast warna kuat (kanal tidak seimbang)."""
    return solid(width, height, color)


def noisy(width: int = 64, height: int = 64, sigma: float = 40.0, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.normal(128.0, sigma, (height, width, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def blurred(image: Image.Image, radius: float = 4.0) -> Image.Image:
    return image.convert("RGB").filter(ImageFilter.GaussianBlur(radius))


def channel_means(image: Image.Image) -> np.ndarray:
    """Rata-rata tiap kanal RGB sebagai array numpy."""
    return np.asarray(image.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)


def pixel_variance(image: Image.Image) -> float:
    return float(np.asarray(image.convert("RGB"), dtype=np.float32).var())
