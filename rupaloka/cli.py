"""Antarmuka baris perintah `rupaloka` untuk Rupaloka.

Pemakaian singkat:

    rupaloka enhance foto.jpg --upscale
    rupaloka edit foto.jpg --op grayscale
    python -m rupaloka enhance foto.jpg

Modul ini sengaja hanya memakai pustaka standar (`argparse`, `json`, `pathlib`)
dan memanggil lapisan layanan yang sama dengan API FastAPI (`app.services`),
sehingga hasil CLI dan API selalu konsisten.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

# Direktori induk paket (akar proyek) dimasukkan ke sys.path agar
# `python -m rupaloka` dan skrip konsol `rupaloka` dapat dijalankan
# dari direktori mana pun tanpa instalasi.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PIL import Image  # noqa: E402

from app.services import image_ops, quality  # noqa: E402
from rupaloka import __version__  # noqa: E402

# Nama operasi `edit` -> (fungsi, akhiran nama berkas bawaan)
EDIT_OPS = ("grayscale", "flip", "rotate", "rotate-free", "blur", "sharpen", "resize", "crop")

_OP_SUFFIX = {
    "grayscale": "-grayscale",
    "flip": "-flip",
    "rotate": "-rotate",
    "rotate-free": "-rotate-free",
    "blur": "-blur",
    "sharpen": "-sharpen",
    "resize": "-resized",
    "crop": "-crop",
}

_EXT_TO_FORMAT = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}

_EXAMPLES = """contoh:
  rupaloka enhance foto.jpg --upscale
  rupaloka enhance foto.jpg --brightness 1.1 --contrast 1.05 --saturation 1.1 --sharpness 1.3
  rupaloka enhance foto.jpg --auto-levels --white-balance 0.8 --denoise 1.0 -o hasil.jpg --format JPEG
  rupaloka edit foto.jpg --op grayscale
  rupaloka edit foto.jpg --op resize --width 800
  rupaloka edit foto.jpg --op crop --crop 10,10,400,300
  rupaloka bgremove foto.jpg --threshold 0.5 --feather 1.0 --background 255,255,255
  rupaloka pipeline foto.jpg --steps '[{"op": "upscale"}, {"op": "sharpen", "value": 1.5}]'
  rupaloka info foto.jpg
  rupaloka batch *.jpg -o hasil/ --upscale
"""


class CliError(RuntimeError):
    """Kesalahan yang ditampilkan rapi ke pengguna (tanpa traceback)."""


class Saved(NamedTuple):
    """Hasil penyimpanan satu gambar."""

    path: Path
    size: int
    mime: str
    ext: str


# --------------------------------------------------------------------------
# Utilitas kecil
# --------------------------------------------------------------------------


def _human_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _read_bytes(path: Path) -> bytes:
    if not path.exists():
        raise CliError(f"Berkas tidak ditemukan: {path}")
    if not path.is_file():
        raise CliError(f"Bukan berkas biasa: {path}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CliError(f"Gagal membaca '{path}': {exc}") from exc


def _read_image(path: Path) -> Image.Image:
    raw = _read_bytes(path)
    try:
        return image_ops.load_image(raw)
    except CliError:
        raise
    except Exception as exc:  # noqa: BLE001 - pesan ramah untuk berkas cacat
        raise CliError(f"Gagal membuka gambar '{path}': {exc}") from exc


def _effective_format(fmt: str | None, out: Path | None) -> str | None:
    """Tentukan format: --format menang, lalu ekstensi -o, lalu pengaturan default."""
    if fmt:
        return fmt
    if out is not None:
        return _EXT_TO_FORMAT.get(out.suffix.lower())
    return None


def _save(
    image: Image.Image,
    *,
    out: str | None = None,
    fmt: str | None = None,
    quality_value: int | None = None,
    fallback: str | None = None,
) -> Saved:
    """Simpan gambar memakai `image_ops.encode`.

    `out`      : jalur eksplisit dari `-o` (boleh direktori).
    `fallback` : jalur dasar tanpa ekstensi bila `-o` tidak diberikan.
    """
    out_path = Path(out).expanduser() if out else None
    explicit_file = out_path if (out_path is not None and not out_path.is_dir()) else None
    data, mime, ext = image_ops.encode(image, _effective_format(fmt, explicit_file), quality_value)

    if out_path is not None:
        if out_path.is_dir():
            if not fallback:
                raise CliError(f"'{out_path}' adalah direktori; tentukan nama berkas keluaran.")
            target = out_path / f"{Path(fallback).name}.{ext}"
        else:
            target = out_path
    elif fallback:
        target = Path(f"{fallback}.{ext}")
    else:
        raise CliError("Jalur keluaran tidak ditentukan (gunakan -o/--out).")

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    except OSError as exc:
        raise CliError(f"Gagal menulis '{target}': {exc}") from exc
    return Saved(path=target, size=len(data), mime=mime, ext=ext)


def _report(label: str, saved: Saved, size: tuple[int, int], elapsed: float | None = None) -> None:
    parts = [f"{size[0]}x{size[1]} px", _human_size(saved.size), saved.ext.upper()]
    if elapsed is not None and elapsed >= 0.05:
        parts.append(f"{elapsed:.2f}s")
    print(f"{label:<10} -> {saved.path}  ({', '.join(parts)})")


def _fallback(input_path: Path, suffix: str) -> str:
    return str(input_path.with_name(f"{input_path.stem}{suffix}"))


# --------------------------------------------------------------------------
# Operasi berat (impor lambat agar --help tetap cepat)
# --------------------------------------------------------------------------


def _upscale(image: Image.Image, sharpen: bool) -> Image.Image:
    from app.services import superres

    try:
        return superres.upscale(image, sharpen=sharpen)
    except FileNotFoundError as exc:
        raise CliError(f"{exc} Jalankan: python scripts/download_model.py") from exc
    except Exception as exc:  # noqa: BLE001 - laporkan kegagalan inferensi dengan jelas
        raise CliError(f"Upscale gagal: {exc}") from exc


def _remove_background(
    image: Image.Image,
    threshold: float,
    feather: float,
    background: tuple[int, int, int] | None,
) -> Image.Image:
    from app.services import bgremove

    if not bgremove.is_available():
        raise CliError(
            f"Model {bgremove.MODEL_NAME} belum ada di {bgremove.model_path()}. "
            "Jalankan: python scripts/download_model.py --background"
        )
    try:
        return bgremove.remove_background(image, threshold=threshold, feather=feather, background=background)
    except Exception as exc:  # noqa: BLE001 - laporkan kegagalan model dengan jelas
        raise CliError(f"Hapus latar gagal: {exc}") from exc


# --------------------------------------------------------------------------
# Handler subperintah
# --------------------------------------------------------------------------


def _cmd_enhance(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    source = Path(args.input).expanduser()
    image = _read_image(source)

    if args.scale_sharpen and not args.upscale:
        print("peringatan: --scale-sharpen diabaikan tanpa --upscale.", file=sys.stderr)

    if args.denoise > 0 or args.white_balance > 0:
        image = quality.preprocess(image, denoise_strength=args.denoise, white_balance=args.white_balance)
    if args.auto_levels:
        image = quality.auto_levels(image)
    image = image_ops.enhance_basic(
        image,
        brightness=args.brightness,
        contrast=args.contrast,
        saturation=args.saturation,
        sharpness=args.sharpness,
    )
    if args.upscale:
        image = _upscale(image, args.scale_sharpen)

    suffix = "-upscaled" if args.upscale else "-enhanced"
    saved = _save(
        image,
        out=args.out,
        fmt=args.fmt,
        quality_value=args.quality,
        fallback=_fallback(source, suffix),
    )
    _report("enhance", saved, image.size, time.perf_counter() - started)
    return 0


def _cmd_edit(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    source = Path(args.input).expanduser()
    image = _read_image(source)
    op = args.op

    if op == "grayscale":
        image = image_ops.grayscale(image)
    elif op == "flip":
        # Bawaan: cermin horizontal; nilai negatif = flip vertikal.
        image = image_ops.flip(image, horizontal=(args.value is None or args.value >= 0))
    elif op == "rotate":
        image = image_ops.rotate(image, args.value if args.value is not None else 90)
    elif op == "rotate-free":
        image = image_ops.rotate_free(image, args.value if args.value is not None else 45.0)
    elif op == "blur":
        image = image_ops.blur(image, args.value if args.value is not None else 2.0)
    elif op == "sharpen":
        image = quality.sharpen(image, args.value if args.value is not None else 1.5)
    elif op == "resize":
        if not args.width:
            raise CliError("Operasi resize membutuhkan --width N (mis. --width 800).")
        image = image_ops.resize(image, args.width, args.height)
    elif op == "crop":
        if not args.crop:
            raise CliError("Operasi crop membutuhkan --crop L,T,R,B (mis. --crop 10,10,400,300).")
        left, top, right, bottom = args.crop
        image = image_ops.crop(image, left, top, right, bottom)
    else:  # pragma: no cover - dibatasi oleh argparse choices
        raise CliError(f"Operasi tidak dikenal: '{op}'")

    saved = _save(
        image,
        out=args.out,
        fmt=args.fmt,
        quality_value=args.quality,
        fallback=_fallback(source, _OP_SUFFIX[op]),
    )
    _report(f"edit:{op}", saved, image.size, time.perf_counter() - started)
    return 0


def _cmd_bgremove(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    source = Path(args.input).expanduser()
    image = _read_image(source)
    result = _remove_background(image, args.threshold, args.feather, args.background)
    saved = _save(
        result,
        out=args.out,
        fmt=args.fmt,
        quality_value=args.quality,
        fallback=_fallback(source, "-nobg"),
    )
    _report("bgremove", saved, result.size, time.perf_counter() - started)
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    from app.services import pipeline

    started = time.perf_counter()
    source = Path(args.input).expanduser()

    try:
        steps = json.loads(args.steps)
    except json.JSONDecodeError as exc:
        raise CliError(f"--steps bukan JSON yang valid: {exc}") from exc
    if isinstance(steps, dict):
        steps = [steps]
    try:
        pipeline.validate_steps(steps)
    except ValueError as exc:
        raise CliError(f"--steps tidak valid: {exc}") from exc

    image = _read_image(source)
    try:
        result = pipeline.run_pipeline(image, steps)
    except ValueError as exc:
        raise CliError(f"Pipeline gagal: {exc}") from exc

    saved = _save(
        result,
        out=args.out,
        fmt=args.fmt,
        quality_value=args.quality,
        fallback=_fallback(source, "-pipeline"),
    )
    _report("pipeline", saved, result.size, time.perf_counter() - started)
    print(f"{'langkah':<10} : {len(steps)} ({', '.join(str(s.get('op', '?')) for s in steps)})")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    source = Path(args.input).expanduser()
    raw = _read_bytes(source)
    try:
        with Image.open(io.BytesIO(raw)) as handle:
            raw_mode, raw_size, raw_format = handle.mode, handle.size, handle.format
    except Exception as exc:  # noqa: BLE001 - pesan ramah untuk berkas cacat
        raise CliError(f"Gagal membuka gambar '{source}': {exc}") from exc

    image = _read_image(source)
    score = quality.sharpness_score(image)
    megapixels = raw_size[0] * raw_size[1] / 1_000_000
    rows = [
        ("Berkas", str(source)),
        ("Dimensi", f"{raw_size[0]} x {raw_size[1]} px ({megapixels:.2f} MP)"),
        ("Mode", f"{raw_mode} (diproses sebagai RGB)"),
        ("Format", raw_format or "-"),
        ("Ukuran berkas", _human_size(len(raw))),
        ("Skor ketajaman", f"{score:.2f} (varians Laplacian, makin tinggi makin tajam)"),
    ]
    width = max(len(key) for key, _ in rows)
    for key, value in rows:
        print(f"{key:<{width}} : {value}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    out_dir = Path(args.outdir).expanduser()
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CliError(f"Gagal membuat direktori keluaran '{out_dir}': {exc}") from exc

    suffix = "-upscaled" if args.upscale else "-enhanced"
    total = len(args.inputs)
    ok = 0
    failures: list[str] = []
    total_bytes = 0

    for index, raw_input in enumerate(args.inputs, start=1):
        source = Path(raw_input).expanduser()
        try:
            image = _read_image(source)
            if args.upscale:
                image = _upscale(image, False)
            saved = _save(
                image,
                fmt=args.fmt,
                quality_value=args.quality,
                fallback=str(out_dir / f"{source.stem}{suffix}"),
            )
        except CliError as exc:
            failures.append(f"{source}: {exc}")
            print(f"  [{index}/{total}] {source.name}: GAGAL - {exc}", file=sys.stderr)
            continue
        ok += 1
        total_bytes += saved.size
        print(
            f"  [{index}/{total}] {source.name} -> {saved.path}  "
            f"({image.size[0]}x{image.size[1]} px, {_human_size(saved.size)}, {saved.ext.upper()})"
        )

    print(
        f"{'batch':<10} -> {total} berkas, {ok} berhasil, {len(failures)} gagal, "
        f"{_human_size(total_bytes)} total, {time.perf_counter() - started:.2f}s"
    )
    if failures:
        for detail in failures:
            print(f"rupaloka: {detail}", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


def _fmt_type(value: str) -> str:
    name = value.strip().upper()
    if name not in image_ops.OUTPUT_FORMATS:
        options = ", ".join(sorted(image_ops.OUTPUT_FORMATS))
        raise argparse.ArgumentTypeError(f"format '{value}' tidak dikenal (pilihan: {options}).")
    return name


def _crop_type(value: str) -> tuple[int, int, int, int]:
    parts = [part.strip() for part in value.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop harus L,T,R,B (mis. 10,10,400,300).")
    try:
        left, top, right, bottom = (int(float(part)) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"nilai crop tidak valid: '{value}'") from exc
    if right <= left or bottom <= top:
        raise argparse.ArgumentTypeError("crop membutuhkan R > L dan B > T.")
    return left, top, right, bottom


def _rgb_type(value: str) -> tuple[int, int, int]:
    parts = [part.strip() for part in value.replace(" ", "").split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("warna latar harus R,G,B (mis. 255,255,255).")
    try:
        channels = [int(float(part)) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"nilai warna tidak valid: '{value}'") from exc
    if any(channel < 0 or channel > 255 for channel in channels):
        raise argparse.ArgumentTypeError("setiap kanal warna harus 0..255.")
    return channels[0], channels[1], channels[2]


def _add_writer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--out", metavar="PATH", help="jalur keluaran (berkas atau direktori)")
    parser.add_argument(
        "--format",
        dest="fmt",
        type=_fmt_type,
        default=None,
        metavar="FMT",
        help="format keluaran: PNG (bawaan), JPEG, JPG, atau WEBP",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=None,
        metavar="N",
        help="kualitas 1-100 untuk JPEG/WEBP (bawaan 90)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rupaloka",
        description="CLI Rupaloka: enhance, edit, hapus latar, pipeline, dan batch.",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"rupaloka {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="PERINTAH", required=True)

    # enhance -------------------------------------------------------------
    enhance = subparsers.add_parser("enhance", help="perbaiki kualitas gambar (opsional upscale 3x)")
    enhance.add_argument("input", metavar="INPUT", help="berkas gambar masukan")
    _add_writer_args(enhance)
    enhance.add_argument("--upscale", action="store_true", help="upscale 3x dengan model ONNX")
    enhance.add_argument(
        "--scale-sharpen", action="store_true", help="pertajam setelah upscale (butuh --upscale)"
    )
    enhance.add_argument("--brightness", type=float, default=1.0, metavar="F", help="1.0 = netral")
    enhance.add_argument("--contrast", type=float, default=1.0, metavar="F", help="1.0 = netral")
    enhance.add_argument("--saturation", type=float, default=1.0, metavar="F", help="1.0 = netral")
    enhance.add_argument("--sharpness", type=float, default=1.0, metavar="F", help="1.0 = netral")
    enhance.add_argument("--auto-levels", action="store_true", help="regangkan rentang tonal")
    enhance.add_argument(
        "--white-balance", type=float, default=0.0, metavar="F", help="koreksi white balance 0..1"
    )
    enhance.add_argument("--denoise", type=float, default=0.0, metavar="F", help="kekuatan denoise 0..3")
    enhance.set_defaults(func=_cmd_enhance)

    # edit ----------------------------------------------------------------
    edit = subparsers.add_parser("edit", help="operasi edit ringan (grayscale, resize, crop, ...)")
    edit.add_argument("input", metavar="INPUT", help="berkas gambar masukan")
    _add_writer_args(edit)
    edit.add_argument("--op", required=True, choices=list(EDIT_OPS), help="operasi yang dijalankan")
    edit.add_argument(
        "--value",
        type=float,
        default=None,
        metavar="F",
        help="nilai operasi: flip (>=0 horizontal, <0 vertikal), rotate (derajat, bawaan 90), "
        "rotate-free (derajat, bawaan 45), blur (radius, bawaan 2.0), sharpen (bawaan 1.5)",
    )
    edit.add_argument("--width", type=int, default=None, metavar="N", help="lebar untuk --op resize")
    edit.add_argument("--height", type=int, default=None, metavar="N", help="tinggi untuk --op resize")
    edit.add_argument(
        "--crop", type=_crop_type, default=None, metavar="L,T,R,B", help="area crop untuk --op crop"
    )
    edit.set_defaults(func=_cmd_edit)

    # bgremove ------------------------------------------------------------
    bgremove = subparsers.add_parser("bgremove", help="hapus latar belakang (model u2netp)")
    bgremove.add_argument("input", metavar="INPUT", help="berkas gambar masukan")
    _add_writer_args(bgremove)
    bgremove.add_argument("--threshold", type=float, default=0.5, metavar="F", help="ambang mask 0..1")
    bgremove.add_argument("--feather", type=float, default=1.0, metavar="F", help="penghalusan tepi")
    bgremove.add_argument(
        "--background",
        type=_rgb_type,
        default=None,
        metavar="R,G,B",
        help="warna latar pengganti (bawaan: transparan)",
    )
    bgremove.set_defaults(func=_cmd_bgremove)

    # pipeline ------------------------------------------------------------
    pipeline = subparsers.add_parser("pipeline", help="jalankan rantai operasi dari JSON")
    pipeline.add_argument("input", metavar="INPUT", help="berkas gambar masukan")
    _add_writer_args(pipeline)
    pipeline.add_argument(
        "--steps",
        required=True,
        metavar="JSON",
        help='daftar langkah, mis. \'[{"op":"upscale"},{"op":"sharpen","value":1.5}]\'',
    )
    pipeline.set_defaults(func=_cmd_pipeline)

    # info ----------------------------------------------------------------
    info = subparsers.add_parser("info", help="tampilkan dimensi, mode, dan skor ketajaman")
    info.add_argument("input", metavar="INPUT", help="berkas gambar masukan")
    info.set_defaults(func=_cmd_info)

    # batch ---------------------------------------------------------------
    batch = subparsers.add_parser("batch", help="proses banyak berkas sekaligus")
    batch.add_argument("inputs", nargs="+", metavar="INPUTS", help="satu atau beberapa berkas masukan")
    batch.add_argument("-o", "--outdir", required=True, metavar="OUTDIR", help="direktori keluaran")
    batch.add_argument("--upscale", action="store_true", help="upscale 3x setiap berkas")
    batch.add_argument(
        "--format",
        dest="fmt",
        type=_fmt_type,
        default=None,
        metavar="FMT",
        help="format keluaran: PNG (bawaan), JPEG, JPG, atau WEBP",
    )
    batch.add_argument(
        "--quality", type=int, default=None, metavar="N", help="kualitas 1-100 untuk JPEG/WEBP"
    )
    batch.set_defaults(func=_cmd_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Titik masuk CLI. Kembalikan kode keluar proses."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler: Any = args.func
    try:
        return int(handler(args) or 0)
    except CliError as exc:
        print(f"rupaloka: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interaksi pengguna
        print("rupaloka: dibatalkan oleh pengguna.", file=sys.stderr)
        return 130
    except BrokenPipeError:  # pragma: no cover - pipa ditutup
        return 1
    except Exception as exc:  # noqa: BLE001 - jaring terakhir agar pesan tetap rapi
        print(f"rupaloka: kesalahan tak terduga: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
