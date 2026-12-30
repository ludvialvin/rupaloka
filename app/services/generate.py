"""Mesin generasi gambar ringan yang dapat dilatih (CPU, numpy saja).

Pendekatan: **patch codebook + prior tata letak spasial**.

Model belajar dari contoh gambar yang diunggah pengguna:

1. Setiap gambar dicacah menjadi sel berukuran tetap (mis. 16x16 px).
2. Setiap sel direduksi menjadi satu vektor RGB rata-rata (warna sel).
3. Seluruh warna sel diklaster dengan **k-means** menjadi *K* entri *codebook* —
   ini "kosakata warna" yang khas dari contoh.
4. Setiap sel dipetakan ke indeks codebook terdekat, membentuk matriks token.
5. Di sisi statistik, model menyimpan:
   - probabilitas token global (seberapa sering tiap warna muncul),
   - himpunan token yang sah per posisi (baris, kolom) — *layout prior*,
   - transisi horizontal antar token tetangga (rantai Markov) untuk koherensi.

Generasi: gambar dibangkitkan sel demi sel (kiri→kanan, atas→bawah). Token
berikutnya diambil dari **distribusi campuran** antara prior posisi, transisi
horizontal dari sel kiri, dan distribusi global — lalu didorong oleh *prompt* warna
bila diberikan. Setelah matriks token lengkap, gambar disusun kembali dari warna
codebook; detail halus ditambahkan dari tekstur contoh (opsional).

Hasilnya bukan "AI difusi" tetapi model generatif yang benar-benar *fit* pada data
contoh, sangat cepat (milidetik) dan berjalan penuh di CPU tanpa torch.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from app import logging_setup

logger = logging_setup.get_logger("rupaloka.generate")


# --------------------------------------------------------------------------
# Utilitas matematika
# --------------------------------------------------------------------------


def _kmeans(data: np.ndarray, k: int, iterations: int = 12, seed: int = 0) -> np.ndarray:
    """K-means sederhana (numpy). Kembalikan pusat klaster berukuran (k, 3)."""
    k = int(max(1, min(k, len(data))))
    rng = np.random.default_rng(seed)
    # Inisialisasi k-means++ sederhana: pilih sampel acak pertama, lalu terdekat-jauh.
    centers = [data[rng.integers(len(data))]]
    for _ in range(k - 1):
        distances = np.min(((data[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(axis=2), axis=1)
        total = distances.sum()
        if total <= 1e-9:
            centers.append(data[rng.integers(len(data))])
        else:
            centers.append(data[int(rng.choice(len(data), p=distances / total))])
    centers_arr = np.array(centers, dtype=np.float32)

    for _ in range(iterations):
        distances = ((data[:, None, :] - centers_arr[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        moved = 0.0
        for index in range(len(centers_arr)):
            members = data[labels == index]
            if len(members):
                new_center = members.mean(axis=0)
                moved += float(np.abs(new_center - centers_arr[index]).sum())
                centers_arr[index] = new_center
        if moved < 1e-3:
            break
    return centers_arr


def _nearest(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Indeks titik terdekat untuk tiap baris `matrix` (Euclidean)."""
    distances = ((matrix[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = value.lstrip("#")
    if len(text) != 6:
        raise ValueError("Warna harus format hex #RRGGBB.")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def _rgb_to_hex(rgb: np.ndarray | tuple[int, int, int]) -> str:
    r, g, b = (int(round(float(c))) for c in rgb)
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass
class GenerateModel:
    """Model generatif hasil pelatihan dari contoh gambar."""

    id: str
    name: str
    palette: np.ndarray  # (K, 3) warna codebook
    global_prob: np.ndarray  # (K,) probabilitas token global
    row_masks: list[np.ndarray]  # per baris grid: (K,) mask token yang sah
    col_masks: list[np.ndarray]  # per kolom grid: (K,) mask token yang sah
    transitions: np.ndarray  # (K, K) probabilitas transisi horizontal
    grid_w: int  # jumlah sel horizontal
    grid_h: int  # jumlah sel vertikal
    cell: int  # ukuran sel (piksel)
    texture_std: float  # simpangan baku detail halus contoh
    created_at: float = field(default_factory=time.time)
    samples: int = 0  # jumlah gambar contoh
    source_size: tuple[int, int] = (0, 0)  # ukuran rata-rata contoh (w, h)

    # ---------------- serialisasi ----------------

    def to_json(self) -> str:
        payload = {
            "id": self.id,
            "name": self.name,
            "palette": self.palette.round(4).tolist(),
            "global_prob": self.global_prob.round(6).tolist(),
            "row_masks": [mask.astype(int).tolist() for mask in self.row_masks],
            "col_masks": [mask.astype(int).tolist() for mask in self.col_masks],
            "transitions": self.transitions.round(6).tolist(),
            "grid_w": self.grid_w,
            "grid_h": self.grid_h,
            "cell": self.cell,
            "texture_std": float(self.texture_std),
            "created_at": self.created_at,
            "samples": self.samples,
            "source_size": list(self.source_size),
        }
        return json.dumps(payload)

    @classmethod
    def from_json(cls, raw: str) -> GenerateModel:
        data = json.loads(raw)
        return cls(
            id=data["id"],
            name=data["name"],
            palette=np.asarray(data["palette"], dtype=np.float32),
            global_prob=np.asarray(data["global_prob"], dtype=np.float32),
            row_masks=[np.asarray(m, dtype=bool) for m in data["row_masks"]],
            col_masks=[np.asarray(m, dtype=bool) for m in data["col_masks"]],
            transitions=np.asarray(data["transitions"], dtype=np.float32),
            grid_w=int(data["grid_w"]),
            grid_h=int(data["grid_h"]),
            cell=int(data["cell"]),
            texture_std=float(data["texture_std"]),
            created_at=float(data.get("created_at", time.time())),
            samples=int(data.get("samples", 0)),
            source_size=tuple(data.get("source_size", [0, 0])),  # type: ignore[arg-type]
        )

    def summary(self) -> dict[str, Any]:
        """Ringkasan untuk daftar model di UI."""
        return {
            "id": self.id,
            "name": self.name,
            "colors": len(self.palette),
            "grid": [self.grid_w, self.grid_h],
            "cell_size": self.cell,
            "samples": self.samples,
            "created_at": self.created_at,
            "palette_hex": [_rgb_to_hex(c) for c in self.palette[:24]],
        }


# --------------------------------------------------------------------------
# Pelatihan
# --------------------------------------------------------------------------


def train(
    images: list[Image.Image],
    name: str = "Model saya",
    colors: int = 16,
    cell: int = 16,
    model_id: str | None = None,
) -> GenerateModel:
    """Latih model generatif dari daftar contoh gambar.

    images : contoh gambar (sudah dimuat via image_ops.load_image).
    colors : ukuran codebook warna (4-64).
    cell   : ukuran sel dalam piksel (8-64). Sel lebih besar = hasil lebih kasar
             tetapi pelatihan lebih cepat; sel kecil menangkap detail lebih halus.
    """
    if not images:
        raise ValueError("Minimal satu gambar contoh diperlukan.")
    colors = int(max(4, min(64, colors)))
    cell = int(max(8, min(64, cell)))
    started = time.perf_counter()

    # Ukuran grid mengikuti contoh yang paling umum (median), dibatasi agar ringan.
    widths = [img.width // cell for img in images if img.width >= cell]
    heights = [img.height // cell for img in images if img.height >= cell]
    grid_w = int(max(4, min(64, int(np.median(widths)) if widths else 8)))
    grid_h = int(max(4, min(64, int(np.median(heights)) if heights else 8)))

    cell_colors: list[np.ndarray] = []
    token_grids: list[np.ndarray] = []
    residuals: list[np.ndarray] = []

    for image in images:
        rgb = image.convert("RGB")
        # Setiap contoh diseragamkan ke ukuran grid agar bisa dibandingkan.
        target = rgb.resize((grid_w * cell, grid_h * cell), Image.LANCZOS)
        arr = np.asarray(target, dtype=np.float32)
        # Rata-rata tiap sel -> warna sel.
        cells = arr.reshape(grid_h, cell, grid_w, cell, 3).mean(axis=(1, 3))
        cell_colors.append(cells.reshape(-1, 3))
        token_grids.append(cells)  # (grid_h, grid_w, 3)
        # Residual = detail halus di dalam sel (untuk tekstur hasil generasi).
        expanded = np.repeat(np.repeat(cells, cell, axis=0), cell, axis=1)
        residuals.append(arr - expanded)

    all_colors = np.concatenate(cell_colors, axis=0)
    palette = _kmeans(all_colors, colors, seed=7)

    # Petakan setiap sel ke indeks palette terdekat.
    tokens_per_image: list[np.ndarray] = []
    for grids in token_grids:
        flat = grids.reshape(-1, 3)
        labels = _nearest(flat, palette)
        tokens_per_image.append(labels.reshape(grid_h, grid_w))

    # Statistik global & spasial.
    counts = np.bincount(np.concatenate([t.ravel() for t in tokens_per_image]), minlength=len(palette))
    global_prob = (counts + 1.0) / (counts.sum() + len(palette))  # Laplace smoothing

    row_masks = []
    for row in range(grid_h):
        present = np.zeros(len(palette), dtype=bool)
        for tokens in tokens_per_image:
            present[tokens[row, :]] = True
        if not present.any():
            present[:] = True
        row_masks.append(present)

    col_masks = []
    for col in range(grid_w):
        present = np.zeros(len(palette), dtype=bool)
        for tokens in tokens_per_image:
            present[tokens[:, col]] = True
        if not present.any():
            present[:] = True
        col_masks.append(present)

    # Transisi horizontal (Markov) dengan smoothing.
    transitions = np.ones((len(palette), len(palette)), dtype=np.float32)
    for tokens in tokens_per_image:
        left = tokens[:, :-1].ravel()
        right = tokens[:, 1:].ravel()
        np.add.at(transitions, (left, right), 1.0)
    transitions /= transitions.sum(axis=1, keepdims=True)

    texture_std = float(np.std(np.concatenate([r.ravel() for r in residuals]))) if residuals else 0.0

    model = GenerateModel(
        id=model_id or uuid.uuid4().hex[:10],
        name=name.strip()[:80] or "Model saya",
        palette=palette.astype(np.float32),
        global_prob=global_prob.astype(np.float32),
        row_masks=row_masks,
        col_masks=col_masks,
        transitions=transitions.astype(np.float32),
        grid_w=grid_w,
        grid_h=grid_h,
        cell=cell,
        texture_std=float(min(texture_std, 24.0)),
        samples=len(images),
        source_size=(grid_w * cell, grid_h * cell),
    )

    elapsed = time.perf_counter() - started
    logging_setup.log_event(
        logger,
        "model_trained",
        model_id=model.id,
        samples=len(images),
        colors=len(palette),
        grid=f"{grid_w}x{grid_h}",
        seconds=round(elapsed, 3),
    )
    return model


# --------------------------------------------------------------------------
# Generasi
# --------------------------------------------------------------------------


def _prompt_vector(prompt_colors: list[tuple[int, int, int]] | None) -> np.ndarray | None:
    if not prompt_colors:
        return None
    return np.asarray(prompt_colors, dtype=np.float32).mean(axis=0)


def generate(
    model: GenerateModel,
    seed: int | None = None,
    prompt_colors: list[tuple[int, int, int]] | None = None,
    creativity: float = 0.35,
    texture: float = 1.0,
    smooth: bool = True,
    width: int | None = None,
    height: int | None = None,
) -> Image.Image:
    """Bangkitkan gambar baru dari model.

    seed        : benih acak (None = acak).
    prompt_colors: daftar warna RGB yang mendorong hasil (opsional).
    creativity  : 0..1, seberapa berani menyimpang dari prior tata letak.
    texture     : 0..2, kekuatan detail halus tambahan.
    smooth      : haluskan tepi antar sel.
    width/height: ukuran keluaran piksel (default mengikuti ukuran latih).
    """
    rng = np.random.default_rng(seed)
    k = len(model.palette)
    creativity = float(max(0.0, min(1.0, creativity)))
    texture = float(max(0.0, min(2.0, texture)))

    tokens = np.zeros((model.grid_h, model.grid_w), dtype=np.int64)
    prompt = _prompt_vector(prompt_colors)

    # Bobot warna dari prompt (berbasis jarak ke warna prompt).
    if prompt is not None:
        distances = np.linalg.norm(model.palette - prompt, axis=1)
        prompt_prob = np.exp(-distances / 64.0)
        prompt_prob /= prompt_prob.sum()
    else:
        prompt_prob = None

    for row in range(model.grid_h):
        for col in range(model.grid_w):
            weights = model.global_prob * (1.0 - creativity)
            weights = weights + model.row_masks[row].astype(np.float32) * 0.6 * creativity
            weights = weights + model.col_masks[col].astype(np.float32) * 0.6 * creativity
            if col > 0:
                # Transisi horizontal dari sel kiri.
                weights = weights + model.transitions[tokens[row, col - 1]] * 1.4
            if row > 0:
                # Sedikit koherensi vertikal memakai transisi yang sama.
                weights = weights + model.transitions[tokens[row - 1, col]] * 0.5
            if prompt_prob is not None:
                weights = weights + prompt_prob * 3.0
            weights = np.maximum(weights, 1e-9)
            weights /= weights.sum()
            tokens[row, col] = int(rng.choice(k, p=weights))

    # Susun gambar dari warna codebook.
    cells = model.palette[tokens]  # (grid_h, grid_w, 3)
    out_w = int(width or model.source_size[0] or model.grid_w * model.cell)
    out_h = int(height or model.source_size[1] or model.grid_h * model.cell)
    out_w = int(max(32, min(2048, out_w)))
    out_h = int(max(32, min(2048, out_h)))

    canvas = np.repeat(np.repeat(cells, model.cell, axis=0), model.cell, axis=1)
    # Bulatkan (bukan potong) agar warna hasil sama persis dengan entri codebook.
    image = Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8), mode="RGB")
    if image.size != (out_w, out_h):
        image = image.resize((out_w, out_h), Image.BICUBIC)

    if smooth:
        image = image.filter(ImageFilter.GaussianBlur(radius=max(0.6, model.cell * 0.14)))

    if texture > 0 and model.texture_std > 0.01:
        arr = np.asarray(image, dtype=np.float32)
        noise = rng.normal(0.0, model.texture_std * 0.45 * texture, size=arr.shape)
        image = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    return image


def parse_prompt(text: str) -> list[tuple[int, int, int]]:
    """Ambil semua warna hex dari prompt teks bebas (mis. 'langit #87ceeb')."""
    import re

    colors: list[tuple[int, int, int]] = []
    for match in re.findall(r"#([0-9a-fA-F]{6})", text or ""):
        try:
            colors.append(_hex_to_rgb(match))
        except ValueError:
            continue
    return colors


def noise_seed() -> int:
    return int.from_bytes(uuid.uuid4().bytes[:4], "big")


def perplexity(model: GenerateModel) -> float:
    """Ukuran keragaman warna model (eksponensial entropi distribusi global)."""
    probs = model.global_prob[model.global_prob > 0]
    if not len(probs):
        return 0.0
    entropy = -float((probs * np.log(probs)).sum())
    return round(math.exp(entropy), 2)
