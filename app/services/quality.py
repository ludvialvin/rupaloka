"""Prapemrosesan & analisis kualitas gambar (Pillow + numpy)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps

# --------------------------------------------------------------------------
# Prapemrosesan
# --------------------------------------------------------------------------


def auto_white_balance(image: Image.Image, strength: float = 1.0) -> Image.Image:
    """Perbaiki cast warna memakai gray-world assumption, dicampur sesuai strength 0..1."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    means = arr.reshape(-1, 3).mean(axis=0)
    target = means.mean()
    gains = np.where(means > 1e-6, target / np.maximum(means, 1e-6), 1.0)
    gains = 1.0 + (gains - 1.0) * float(np.clip(strength, 0.0, 1.0))
    corrected = np.clip(arr * gains[None, None, :], 0, 255).astype(np.uint8)
    return Image.fromarray(corrected, mode="RGB")


def denoise(image: Image.Image, strength: float = 1.0) -> Image.Image:
    """Kurangi noise halus dengan filter median + perataan tepi lembut."""
    rgb = image.convert("RGB")
    sigma = float(np.clip(strength, 0.1, 3.0))
    # Median menjaga tepi lebih baik dari blur; blur ringan meratakan sisa grain.
    out = rgb.filter(ImageFilter.MedianFilter(size=3))
    out = out.filter(ImageFilter.GaussianBlur(radius=sigma * 0.4))
    # Campur dengan aslinya agar detail tidak hilang.
    return Image.blend(rgb, out, 0.6)


def auto_levels(image: Image.Image, cutoff: float = 0.5) -> Image.Image:
    """Regangkan rentang tonal (auto-contrast) dengan memotong ekor histogram."""
    return ImageOps.autocontrast(image.convert("RGB"), cutoff=cutoff)


def sharpen(image: Image.Image, amount: float = 1.5) -> Image.Image:
    """Pertajam dengan unsharp mask."""
    amount = float(np.clip(amount, 0.0, 5.0))
    if amount == 0:
        return image.convert("RGB")
    return image.convert("RGB").filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=int(100 + 80 * amount), threshold=2)
    )


def preprocess(image: Image.Image, denoise_strength: float = 0.0, white_balance: float = 0.0) -> Image.Image:
    """Pipeline prapemrosesan opsional sebelum upscale/kuatitas."""
    out = image.convert("RGB")
    if denoise_strength > 0:
        out = denoise(out, denoise_strength)
    if white_balance > 0:
        out = auto_white_balance(out, white_balance)
    return out


# --------------------------------------------------------------------------
# Metrik kualitas
# --------------------------------------------------------------------------


def _gray_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def psnr(a: Image.Image, b: Image.Image) -> float:
    """Peak Signal-to-Noise Ratio (dB). Nilai lebih tinggi = lebih mirip."""
    arr_a = np.asarray(a.convert("RGB"), dtype=np.float32)
    arr_b = np.asarray(b.convert("RGB"), dtype=np.float32)
    if arr_a.shape != arr_b.shape:
        raise ValueError("Ukuran gambar harus sama untuk PSNR.")
    mse = float(np.mean((arr_a - arr_b) ** 2))
    if mse == 0:
        return 100.0
    return float(10.0 * np.log10((255.0**2) / mse))


def ssim(a: Image.Image, b: Image.Image) -> float:
    """Structural Similarity Index dengan jendela 7x7 (konvolusi sederhana)."""
    gray_a = _gray_array(a)
    gray_b = _gray_array(b)
    if gray_a.shape != gray_b.shape:
        raise ValueError("Ukuran gambar harus sama untuk SSIM.")
    # Konvolusi kotak 7x7 memakai cumsum (tanpa dependensi tambahan).
    kernel = 7
    pad = kernel // 2
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    def box_filter(arr: np.ndarray) -> np.ndarray:
        padded = np.pad(arr, pad, mode="reflect")
        cumulative = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        cumulative = np.pad(cumulative, ((1, 0), (1, 0)))
        total = (
            cumulative[kernel:, kernel:]
            - cumulative[:-kernel, kernel:]
            - cumulative[kernel:, :-kernel]
            + cumulative[:-kernel, :-kernel]
        )
        return total / (kernel * kernel)

    mu_a = box_filter(gray_a)
    mu_b = box_filter(gray_b)
    sigma_a = box_filter(gray_a * gray_a) - mu_a * mu_a
    sigma_b = box_filter(gray_b * gray_b) - mu_b * mu_b
    sigma_ab = box_filter(gray_a * gray_b) - mu_a * mu_b
    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (sigma_a + sigma_b + c2)
    return float(np.mean(numerator / (denominator + 1e-12)))


def compare_quality(original: Image.Image, enhanced: Image.Image) -> dict:
    """Bandingkan hasil terhadap asli. Jika ukuran berbeda, asli diperbesar dulu ke ukuran hasil."""
    target = enhanced.convert("RGB")
    reference = original.convert("RGB")
    resized = False
    if reference.size != target.size:
        reference = reference.resize(target.size, Image.LANCZOS)
        resized = True
    return {
        "psnr_db": round(psnr(reference, target), 2),
        "ssim": round(ssim(reference, target), 4),
        "original_size": list(original.size),
        "enhanced_size": list(target.size),
        "reference_resized": resized,
    }


def sharpness_score(image: Image.Image) -> float:
    """Skor ketajaman kasar memakai varians Laplacian (semakin tinggi semakin tajam)."""
    gray = _gray_array(image)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    return float(np.var(lap))
