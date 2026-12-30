"""Tes fitur generasi gambar: model numpy, dataset, pelatihan, dan inferensi."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.services import generate as gen

# --------------------------------------------------------------------------
# Helper
# --------------------------------------------------------------------------


def sample_images(count: int = 4, size: tuple[int, int] = (96, 72)) -> list[Image.Image]:
    """Beberapa gambar bergaya serupa (gradien biru ke hijau)."""
    images = []
    for variant in range(count):
        image = Image.new("RGB", size)
        pixels = image.load()
        for y in range(size[1]):
            ratio = y / size[1]
            for x in range(size[0]):
                r = int(70 + ratio * 50 + variant * 3) % 256
                g = int(140 - ratio * 30 + variant * 2) % 256
                b = int(210 - ratio * 120) % 256
                pixels[x, y] = (r, g, b)
        images.append(image)
    return images


def uploads(images: list[Image.Image], fmt: str = "PNG") -> list[tuple[str, bytes, str]]:
    result = []
    for index, image in enumerate(images):
        buffer = io.BytesIO()
        image.save(buffer, format=fmt)
        result.append((f"contoh{index}.{fmt.lower()}", buffer.getvalue(), f"image/{fmt.lower()}"))
    return result


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def test_train_builds_model_with_expected_shape() -> None:
    model = gen.train(sample_images(4), name="Uji", colors=8, cell=16)
    assert model.id
    assert model.name == "Uji"
    assert model.palette.shape == (8, 3)
    assert model.global_prob.shape == (8,)
    assert len(model.row_masks) == model.grid_h
    assert len(model.col_masks) == model.grid_w
    assert model.transitions.shape == (8, 8)
    assert model.samples == 4
    # Probabilitas harus ternormalisasi.
    assert abs(float(model.global_prob.sum()) - 1.0) < 1e-4


def test_train_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="Minimal satu"):
        gen.train([])


@pytest.mark.parametrize("colors,cell", [(4, 8), (16, 16), (64, 32)])
def test_train_parameter_bounds_are_clamped(colors: int, cell: int) -> None:
    model = gen.train(sample_images(2), colors=colors, cell=cell)
    assert 4 <= len(model.palette) <= 64
    assert 8 <= model.cell <= 64


def test_model_serialization_roundtrip() -> None:
    model = gen.train(sample_images(3), name="Serial", colors=8, cell=16)
    restored = gen.GenerateModel.from_json(model.to_json())
    assert restored.id == model.id
    assert restored.name == model.name
    assert np.allclose(restored.palette, model.palette)
    assert np.allclose(restored.transitions, model.transitions)
    assert restored.grid_w == model.grid_w
    assert restored.grid_h == model.grid_h


def test_generate_is_reproducible_with_seed() -> None:
    model = gen.train(sample_images(3), colors=8)
    first = gen.generate(model, seed=123)
    second = gen.generate(model, seed=123)
    third = gen.generate(model, seed=999)
    assert first.size == second.size
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert not np.array_equal(np.asarray(first), np.asarray(third))


def test_generate_uses_prompt_colors() -> None:
    model = gen.train(sample_images(3), colors=12)
    plain = np.asarray(gen.generate(model, seed=5, texture=0, smooth=False), dtype=np.float32)
    warm = np.asarray(
        gen.generate(model, seed=5, prompt_colors=[(255, 0, 0)], texture=0, smooth=False),
        dtype=np.float32,
    )
    # Prompt merah harus mendorong kanal merah secara relatif terhadap biru.
    plain_rb = plain[..., 0].mean() - plain[..., 2].mean()
    warm_rb = warm[..., 0].mean() - warm[..., 2].mean()
    assert warm_rb > plain_rb


def test_generate_respects_size_and_creativity_bounds() -> None:
    model = gen.train(sample_images(2), colors=8)
    image = gen.generate(model, seed=1, width=128, height=96, creativity=2.0, texture=5.0)
    assert image.size == (128, 96)
    assert image.mode == "RGB"


def test_generate_outputs_only_palette_colors_when_smooth_and_texture_off() -> None:
    model = gen.train(sample_images(3), colors=6, cell=16)
    image = gen.generate(model, seed=11, texture=0, smooth=False, width=0, height=0)
    colors = {tuple(pixel) for pixel in np.asarray(image).reshape(-1, 3)}
    palette = {tuple(int(round(c)) for c in color) for color in model.palette}
    assert colors.issubset(palette)


def test_parse_prompt_extracts_hex_colors() -> None:
    assert gen.parse_prompt("langit #87ceeb dan rumput #2e8b57") == [(135, 206, 235), (46, 139, 87)]
    assert gen.parse_prompt("tanpa warna") == []
    assert gen.parse_prompt("#zzzzzz") == []


def test_rgb_hex_helpers_roundtrip() -> None:
    assert gen._hex_to_rgb("#ff8000") == (255, 128, 0)
    assert gen._rgb_to_hex((255, 128, 0)) == "#ff8000"
    with pytest.raises(ValueError):
        gen._hex_to_rgb("#abc")


def test_perplexity_grows_with_more_colors() -> None:
    few = gen.train(sample_images(3), colors=4)
    many = gen.train(sample_images(3), colors=32)
    assert gen.perplexity(many) >= gen.perplexity(few) > 0


def test_learns_distribution_of_training_data() -> None:
    """Model harus menangkap warna dominan contoh (bukan warna acak)."""
    reds = [Image.new("RGB", (64, 64), (200, 40, 40)) for _ in range(3)]
    model = gen.train(reds, colors=4, cell=16)
    image = np.asarray(gen.generate(model, seed=3, texture=0, smooth=False), dtype=np.float32)
    mean = image.reshape(-1, 3).mean(axis=0)
    assert mean[0] > mean[1] + 60  # kanal merah dominan
    assert mean[0] > mean[2] + 60


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------


def test_dataset_create_list_and_delete(client) -> None:
    files = [("files", upload) for upload in uploads(sample_images(3))]
    res = client.post("/api/generate/datasets", files=files, data={"name": "Himpunan"})
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["count"] == 3
    dataset_id = payload["id"]

    listing = client.get("/api/generate/datasets").json()
    assert any(item["id"] == dataset_id for item in listing["datasets"])

    assert client.delete(f"/api/generate/datasets/{dataset_id}").status_code == 200
    assert client.delete(f"/api/generate/datasets/{dataset_id}").status_code == 404


def test_dataset_rejects_non_image(client) -> None:
    files = [("files", ("a.txt", b"bukan gambar", "text/plain"))]
    res = client.post("/api/generate/datasets", files=files, data={"name": "x"})
    assert res.status_code == 400


def test_train_from_dataset_then_generate(client) -> None:
    files = [("files", upload) for upload in uploads(sample_images(4))]
    dataset_id = client.post("/api/generate/datasets", files=files, data={"name": "Latih"}).json()["id"]

    res = client.post(
        "/api/generate/train",
        json={"dataset_id": dataset_id, "name": "Model API", "colors": 8, "cell": 16},
    )
    assert res.status_code == 200, res.text
    model = res.json()["model"]
    assert model["id"]
    assert model["colors"] == 8

    listing = client.get("/api/generate/models").json()
    assert any(item["id"] == model["id"] for item in listing["models"])

    colors = client.get(f"/api/generate/colors?model_id={model['id']}").json()
    assert colors["colors"] and colors["colors"][0].startswith("#")

    preview = client.post("/api/generate/preview", data={"model_id": model["id"], "seed": "42"})
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "image/png"
    assert preview.headers.get("x-generate-seed") == "42"
    assert Image.open(io.BytesIO(preview.content)).size[0] > 0

    batch = client.post("/api/generate/batch", data={"model_id": model["id"], "count": "3"})
    assert batch.status_code == 200
    assert batch.headers["content-type"] == "application/zip"

    assert client.delete(f"/api/generate/models/{model['id']}").status_code == 200
    assert client.delete(f"/api/generate/datasets/{dataset_id}").status_code == 200


def test_train_upload_without_dataset(client) -> None:
    files = [("files", upload) for upload in uploads(sample_images(3))]
    res = client.post(
        "/api/generate/train-upload",
        files=files,
        data={"name": "Langsung", "colors": "8", "cell": "16"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["model"]["samples"] == 3
    assert body["dataset_id"] is None
    client.delete(f"/api/generate/models/{body['model']['id']}")


def test_train_upload_can_save_dataset(client) -> None:
    files = [("files", upload) for upload in uploads(sample_images(2))]
    res = client.post(
        "/api/generate/train-upload",
        files=files,
        data={"name": "Simpan", "colors": "8", "cell": "16", "save_dataset": "true"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["dataset_id"]
    client.delete(f"/api/generate/models/{body['model']['id']}")
    client.delete(f"/api/generate/datasets/{body['dataset_id']}")


def test_generate_requires_existing_model(client) -> None:
    assert client.post("/api/generate/preview", data={"model_id": "tidak-ada"}).status_code == 404
    assert client.get("/api/generate/colors?model_id=tidak-ada").status_code == 404
    assert client.delete("/api/generate/models/tidak-ada").status_code == 404


def test_generate_rejects_out_of_range_creativity(client) -> None:
    files = [("files", upload) for upload in uploads(sample_images(2))]
    model_id = client.post(
        "/api/generate/train-upload", files=files, data={"name": "R", "colors": "8", "cell": "16"}
    ).json()["model"]["id"]
    res = client.post("/api/generate/preview", data={"model_id": model_id, "creativity": "5"})
    assert res.status_code == 422
    client.delete(f"/api/generate/models/{model_id}")


def test_train_requires_at_least_one_file(client) -> None:
    res = client.post("/api/generate/train-upload", data={"name": "Kosong", "colors": "8", "cell": "16"})
    assert res.status_code == 422
