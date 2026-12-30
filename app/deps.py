"""Helper bersama untuk router API (validasi unggahan, respons gambar)."""

from __future__ import annotations

import io

from fastapi import HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.services import image_ops


async def read_upload(file: UploadFile) -> Image.Image:
    """Baca unggahan menjadi gambar dengan validasi ukuran, tipe, dan resolusi."""
    raw = await file.read()
    return decode_upload(raw, filename=file.filename, content_type=file.content_type)


def decode_upload(
    raw: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> Image.Image:
    """Validasi dan dekode bytes gambar."""
    if not raw:
        raise HTTPException(status_code=400, detail="File kosong.")
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Ukuran file melebihi {settings.max_upload_mb} MB.",
        )
    if content_type and not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar.")
    try:
        img = image_ops.load_image(raw)
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Format gambar tidak dikenali.") from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca gambar: {exc}") from exc
    if img.width * img.height > settings.max_pixels:
        raise HTTPException(
            status_code=413,
            detail=f"Resolusi gambar terlalu besar (maks {settings.max_pixels:,} piksel).",
        )
    return img


def image_response(
    image: Image.Image,
    fmt: str | None = None,
    quality: int | None = None,
    filename: str = "hasil",
) -> StreamingResponse:
    """Kembalikan gambar sebagai respons dengan header metadata."""
    data, mime, extension = image_ops.encode(
        image, fmt or settings.default_format, quality if quality is not None else settings.default_quality
    )
    return StreamingResponse(
        io.BytesIO(data),
        media_type=mime,
        headers={
            "Content-Disposition": f'inline; filename="{filename}.{extension}"',
            "X-Image-Width": str(image.width),
            "X-Image-Height": str(image.height),
            "X-Image-Bytes": str(len(data)),
            "Access-Control-Expose-Headers": "X-Image-Width, X-Image-Height, X-Image-Bytes",
        },
    )


def raw_response(data: bytes, mime: str, filename: str) -> Response:
    return Response(
        content=data,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
