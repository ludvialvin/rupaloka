"""Tes pipeline: validasi langkah, eksekusi berurutan, dan endpoint /api/pipeline."""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

from app.services import pipeline
from tests import helpers

# --------------------------------------------------------------------------
# validate_steps
# --------------------------------------------------------------------------


def test_validate_steps_returns_input_when_valid() -> None:
    steps = [{"op": "grayscale"}, {"op": "resize", "width": 10}]
    assert pipeline.validate_steps(steps) is steps


def test_validate_steps_accepts_every_known_op() -> None:
    steps = [{"op": op} for op in sorted(pipeline.KNOWN_OPS)]
    assert pipeline.validate_steps(steps) == steps


def test_validate_steps_rejects_empty_list() -> None:
    with pytest.raises(ValueError, match="tidak kosong"):
        pipeline.validate_steps([])


def test_validate_steps_rejects_more_than_twenty() -> None:
    steps = [{"op": "grayscale"} for _ in range(21)]
    with pytest.raises(ValueError, match="20"):
        pipeline.validate_steps(steps)


def test_validate_steps_accepts_exactly_twenty() -> None:
    steps = [{"op": "grayscale"} for _ in range(20)]
    assert len(pipeline.validate_steps(steps)) == 20


def test_validate_steps_rejects_unknown_op() -> None:
    with pytest.raises(ValueError, match="tidak dikenal"):
        pipeline.validate_steps([{"op": "terbang"}])


def test_validate_steps_rejects_non_dict_step() -> None:
    with pytest.raises(ValueError, match="harus berupa objek"):
        pipeline.validate_steps(["grayscale"])  # type: ignore[list-item]


def test_validate_steps_rejects_non_list() -> None:
    with pytest.raises(ValueError):
        pipeline.validate_steps({"op": "grayscale"})  # type: ignore[arg-type]


def test_validate_steps_normalizes_case_and_spaces() -> None:
    assert pipeline.validate_steps([{"op": "  GRAYSCALE  "}]) == [{"op": "  GRAYSCALE  "}]


# --------------------------------------------------------------------------
# run_pipeline
# --------------------------------------------------------------------------


def test_run_pipeline_two_steps() -> None:
    img = helpers.gradient(120, 80)
    out = pipeline.run_pipeline(img, [{"op": "grayscale"}, {"op": "resize", "width": 60}])
    assert out.size == (60, 40)
    r, g, b = out.convert("RGB").getpixel((10, 10))
    assert r == g == b


def test_run_pipeline_three_steps() -> None:
    img = helpers.gradient(100, 50)
    out = pipeline.run_pipeline(
        img,
        [
            {"op": "resize", "width": 40},
            {"op": "flip", "value": 1},
            {"op": "sharpen", "value": 1.5},
        ],
    )
    assert out.size == (40, 20)


def test_run_pipeline_crop_and_watermark() -> None:
    img = helpers.gradient(100, 100)
    out = pipeline.run_pipeline(
        img,
        [
            {"op": "crop", "left": 10, "top": 10, "right": 60, "bottom": 40},
            {"op": "watermark", "text": "v0.2", "opacity": 0.8},
        ],
    )
    assert out.size == (50, 30)


def test_run_pipeline_upscale_small_image() -> None:
    out = pipeline.run_pipeline(helpers.gradient(24, 16), [{"op": "upscale"}])
    assert out.size == (72, 48)


def test_run_pipeline_unknown_op_raises() -> None:
    with pytest.raises(ValueError, match="tidak dikenal"):
        pipeline.run_pipeline(helpers.solid(8, 8), [{"op": "terbang"}])


def test_run_pipeline_non_dict_step_raises() -> None:
    with pytest.raises(ValueError, match="harus berupa objek"):
        pipeline.run_pipeline(helpers.solid(8, 8), ["grayscale"])  # type: ignore[list-item]


def test_run_pipeline_resize_without_width_raises() -> None:
    with pytest.raises(ValueError, match="width"):
        pipeline.run_pipeline(helpers.solid(8, 8), [{"op": "resize"}])


def test_run_pipeline_missing_crop_param_raises_value_error() -> None:
    """KeyError dari langkah crop dibungkus menjadi ValueError yang ramah."""
    with pytest.raises(ValueError, match="kehilangan parameter"):
        pipeline.run_pipeline(helpers.solid(20, 20), [{"op": "crop", "left": 0, "top": 0, "right": 5}])


def test_new_preset_id_is_short_and_unique() -> None:
    first, second = pipeline.new_preset_id(), pipeline.new_preset_id()
    assert len(first) == 10
    assert first != second


# --------------------------------------------------------------------------
# Endpoint /api/pipeline
# --------------------------------------------------------------------------


def test_pipeline_endpoint_accepts_bare_list(client) -> None:
    steps = json.dumps([{"op": "grayscale"}, {"op": "resize", "width": 32}])
    res = client.post(
        "/api/pipeline",
        files={"file": helpers.upload("pipa.png", helpers.png(helpers.gradient(64, 48)))},
        data={"steps": steps},
    )
    assert res.status_code == 200, res.text
    out = Image.open(io.BytesIO(res.content))
    assert out.size == (32, 24)
    r, g, b = out.convert("RGB").getpixel((5, 5))
    assert r == g == b


def test_pipeline_endpoint_accepts_steps_object(client) -> None:
    payload = json.dumps({"steps": [{"op": "flip", "value": 1}], "format": "WEBP", "quality": 70})
    res = client.post(
        "/api/pipeline",
        files={"file": helpers.upload("pipa.png", helpers.png(helpers.gradient(40, 30)))},
        data={"steps": payload},
    )
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "image/webp"
    assert Image.open(io.BytesIO(res.content)).size == (40, 30)


def test_pipeline_endpoint_rejects_bad_json(client) -> None:
    res = client.post(
        "/api/pipeline",
        files={"file": helpers.upload("pipa.png", helpers.png(helpers.solid(20, 20)))},
        data={"steps": "{bukan json"},
    )
    assert res.status_code == 422
    assert "JSON" in res.json()["detail"]


def test_pipeline_endpoint_rejects_unknown_op(client) -> None:
    res = client.post(
        "/api/pipeline",
        files={"file": helpers.upload("pipa.png", helpers.png(helpers.solid(20, 20)))},
        data={"steps": json.dumps([{"op": "terbang"}])},
    )
    assert res.status_code == 422
    assert "tidak dikenal" in res.json()["detail"]


def test_pipeline_endpoint_rejects_empty_steps(client) -> None:
    res = client.post(
        "/api/pipeline",
        files={"file": helpers.upload("pipa.png", helpers.png(helpers.solid(20, 20)))},
        data={"steps": "[]"},
    )
    assert res.status_code == 422


def test_pipeline_endpoint_requires_steps_field(client) -> None:
    res = client.post(
        "/api/pipeline",
        files={"file": helpers.upload("pipa.png", helpers.png(helpers.solid(20, 20)))},
    )
    assert res.status_code == 422
