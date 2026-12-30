"""Unduh model ONNX yang dipakai Rupaloka ke folder models/.

Model:
  super-resolution-10.onnx  Sub-Pixel CNN, enhance 3x
      https://github.com/onnx/models/tree/main/validated/vision/super_resolution/sub_pixel_cnn_2016
  u2netp.onnx               U^2-Net kecil, hapus latar belakang (opsional)

Pemakaian:
    python scripts/download_model.py                # model super-resolution
    python scripts/download_model.py --background    # + model hapus latar
    python scripts/download_model.py --all           # semua model
    python scripts/download_model.py --check         # verifikasi checksum saja
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

SUPERRES_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/"
    "super_resolution/sub_pixel_cnn_2016/model/super-resolution-10.onnx"
)
SUPERRES_SHA256 = "85f36ff88cc504a24af5e0602148bc56a8aa09a58eca8c0da2756f3e8186035e"

BACKGROUND_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
# Checksum dicatat dari unduhan resmi (rilis rembg v0.0.0).
BACKGROUND_SHA256 = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"

MODELS = {
    "superres": ("super-resolution-10.onnx", SUPERRES_URL, SUPERRES_SHA256),
    "background": ("u2netp.onnx", BACKGROUND_URL, BACKGROUND_SHA256),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Mengunduh {dest.name} …")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            total = 0
            while chunk := response.read(1 << 16):
                out.write(chunk)
                total += len(chunk)
    except Exception as exc:  # noqa: BLE001
        print(f"  Gagal mengunduh {url}: {exc}", file=sys.stderr)
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    print(f"  Tersimpan: {dest} ({total:,} bytes)")
    return True


def verify(dest: Path, expected: str) -> tuple[bool, str]:
    if not dest.exists():
        return False, "file tidak ada"
    actual = sha256_file(dest)
    if not expected:
        return True, f"sha256={actual} (belum ada acuan resmi, dicatat saja)"
    if actual != expected:
        return False, f"checksum tidak cocok: {actual}"
    return True, "checksum cocok"


def ensure(key: str, force: bool = False) -> int:
    name, url, expected = MODELS[key]
    dest = MODEL_DIR / name
    if dest.exists() and not force:
        ok, note = verify(dest, expected)
        status = "OK" if ok else "PERINGATAN"
        print(f"{name}: sudah ada ({dest.stat().st_size:,} bytes) — {status}: {note}")
        return 0 if ok else 1
    if not download(url, dest):
        return 1
    ok, note = verify(dest, expected)
    print(f"  Verifikasi: {note}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Unduh model ONNX untuk Rupaloka")
    parser.add_argument("--background", action="store_true", help="unduh model hapus latar (u2netp)")
    parser.add_argument("--all", action="store_true", help="unduh semua model")
    parser.add_argument("--check", action="store_true", help="hanya verifikasi checksum")
    parser.add_argument("--force", action="store_true", help="unduh ulang walau sudah ada")
    args = parser.parse_args()

    if args.check:
        exit_code = 0
        for name, _url, expected in MODELS.values():
            dest = MODEL_DIR / name
            ok, note = verify(dest, expected)
            print(f"{name}: {'OK' if ok else 'GAGAL'} — {note}")
            if not ok and expected:
                exit_code = 1
        return exit_code

    targets = ["superres"]
    if args.all:
        targets = list(MODELS)
    elif args.background:
        targets.append("background")

    exit_code = 0
    for key in targets:
        exit_code |= ensure(key, force=args.force)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
