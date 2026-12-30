<div align="center">

<img src="app/static/logo.svg" alt="Logo Rupaloka" width="96" height="96" />

# Rupaloka

**Studio rupa lokal** — enhance, edit, dan generate gambar tanpa upload ke pihak ketiga.

</div>

`Rupa` (bentuk/gambar) + `loka` (dunia) — "dunia gambar".

Aplikasi web untuk **mengedit dan meningkatkan kualitas gambar**: backend **FastAPI**,
antarmuka **Tailwind CSS**, dan model ONNX **Sub-Pixel CNN** (super-resolution-10) untuk
*enhance 3×*, plus **U²-Net** untuk menghapus latar belakang.

Semua proses berjalan di server Anda sendiri — gambar tidak dikirim ke layanan pihak ketiga.

Model super-resolution mengikuti referensi resmi:
[onnx/models — super_resolution/sub_pixel_cnn_2016](https://github.com/onnx/models/tree/main/validated/vision/super_resolution/sub_pixel_cnn_2016).

---

## ✨ Fitur

| Kategori | Fitur |
|---|---|
| **Generate AI** | **Latih model dari contoh gambar yang Anda unggah**, lalu bangkitkan gambar baru (batch ZIP, prompt warna, seed) |
| **Enhance AI** | Upscale 3× (Sub-Pixel CNN), opsional *sharpen* setelah upscale |
| **Enhance dasar** | Kecerahan, kontras, saturasi, ketajaman, auto-levels |
| **Kualitas** | Auto white balance (gray-world), denoise (median + blur ringan) |
| **Edit** | Grayscale, mirror, putar 90°, rotasi bebas, blur, sharpen, resize, crop |
| **Alat** | Watermark teks/logo, konversi JPEG/PNG/WEBP + kualitas, hapus latar (U²-Net) |
| **Batch** | Proses hingga 50 gambar sekaligus → unduh **ZIP**, progres via **SSE** |
| **Pipeline** | Rantai operasi JSON + **preset** tersimpan (SQLite) |
| **Analisis** | Skor ketajaman, perbandingan **PSNR & SSIM** terhadap asli |
| **Berbagi** | Tautan `/s/{token}` dengan masa berlaku, halaman galeri publik |
| **UI** | Menu **Editor** & **Generate**, slider sebelum/sesudah, mode berdampingan, **undo/redo**, **crop interaktif**, **tema 3 mode (sistem/terang/gelap)**, pintasan keyboard, **PWA** |
| **CLI** | `rupaloka enhance/edit/bgremove/pipeline/info/batch` (paket Python `rupaloka`) |
| **Ops** | Docker, docker-compose, CI GitHub Actions, ruff, logging JSON + metrik, token API & rate limit |

---

## 🎨 Identitas & logo

| Aset | Berkas | Pemakaian |
|---|---|---|
| Logo utama | [`app/static/logo.svg`](app/static/logo.svg) | Header aplikasi, og:image, ikon |
| Favicon | [`app/static/favicon.svg`](app/static/favicon.svg) | Ikon tab peramban (disederhanakan agar tajam di 16px) |
| Maskable | [`app/static/icons/maskable.svg`](app/static/icons/maskable.svg) | Ikon PWA (latar penuh, aman untuk launcher) |
| Lockup | [`app/static/logo-lockup.svg`](app/static/logo-lockup.svg) | Logo + wordmark untuk dokumen/presentasi |

**Makna logo:** lingkaran putih = *lensa* (rupa/gambar), titik di tengah = *fokus*, dan
kilau empat sudut = *enhance & generate* (kualitas yang meningkat). Gradasi indigo→violet
melambangkan kreativitas. Ikon dibuat murni SVG (tanpa teks/emoji) sehingga tajam di
segala ukuran dan ringan (di bawah 1 KB).

Warna merek: `#6366f1` (indigo) · `#8b5cf6` (violet) · `#8b93fb` (indigo terang).

---

## 🗂️ Struktur proyek

```
ai-image-tools/
├── app/
│   ├── main.py              # Aplikasi FastAPI, middleware, lifespan, rute berbagi
│   ├── config.py            # Semua pengaturan via environment variable (RUPALOKA_*)
│   ├── deps.py              # Validasi unggahan & respons gambar
│   ├── security.py          # Token API opsional, rate limiter, sanitasi nama file
│   ├── logging_setup.py     # Log JSON terstruktur + metrik in-process
│   ├── routers/
│   │   ├── images.py        # upscale, enhance, edit, convert, crop, watermark,
│   │   │                    # remove-background, pipeline, batch, analyze
│   │   ├── generate.py      # dataset, latih model, generate, warna codebook
│   │   └── system.py        # health, metrics, benchmark, jobs+SSE, presets, store
│   ├── services/
│   │   ├── superres.py      # Upscale 3× (tiling, YCbCr, cache sesi, GPU fallback)
│   │   ├── image_ops.py     # Operasi Pillow + watermark + encoding
│   │   ├── quality.py       # PSNR, SSIM, white balance, denoise, unsharp
│   │   ├── bgremove.py      # U²-Net (u2netp) hapus latar
│   │   ├── jobs.py          # JobStore + thread pool untuk batch
│   │   ├── pipeline.py      # Rantai operasi & validasi preset
│   │   ├── generate.py      # Model generatif (codebook + prior tata letak)
│   │   └── storage.py       # SQLite: hasil berbagi, preset, dataset & model
│   └── static/              # index.html, share.html, js/app.js, css/app.css, sw.js
├── rupaloka/             # CLI (rupaloka)
├── scripts/
│   ├── download_model.py    # Unduh model + verifikasi SHA-256
│   └── dev.sh               # setup / run / test / lint / css
├── tests/                   # 215 tes pytest
├── Dockerfile · docker-compose.yml · .github/workflows/ci.yml
├── requirements.txt · requirements-dev.txt · pyproject.toml
└── src/input.css · tailwind.config.js · package.json
```

---

## 🚀 Menjalankan

### Cara cepat (lokal)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_model.py --all   # super-resolution + u2netp (± 5 MB)
uvicorn app.main:app --reload
```

Buka **http://127.0.0.1:8000** · dokumentasi API di **/docs**.

Atau lewat helper: `scripts/dev.sh setup` lalu `scripts/dev.sh run`.

### Build ulang CSS Tailwind (opsional)

`app/static/css/app.css` sudah tersedia. Build ulang hanya bila Anda mengubah kelas
Tailwind di `index.html`/`app.js` atau `src/input.css`:

```bash
npm install
npm run build:css      # sekali
npm run watch:css      # otomatis saat menyunting
```

### Docker

```bash
python scripts/download_model.py --all    # model di ./models (di-mount, tidak di-bake)
docker compose up --build
```

---

## ⚙️ Konfigurasi (environment variable)

| Variabel | Default | Keterangan |
|---|---|---|
| `RUPALOKA_HOST` / `RUPALOKA_PORT` | `127.0.0.1` / `8000` | Alamat bind |
| `RUPALOKA_MAX_UPLOAD_MB` | `25` | Batas ukuran unggahan |
| `RUPALOKA_MAX_PIXELS` | `40000000` | Batas resolusi (proteksi decompression bomb) |
| `RUPALOKA_API_TOKEN` | *(kosong)* | Bila diisi, API butuh header `X-API-Token` (atau `Authorization: Bearer`) |
| `RUPALOKA_RATE_LIMIT_PER_MIN` | `60` | Kuota permintaan API per IP per menit (`0` = mati) |
| `RUPALOKA_MODEL_DIR` | `./models` | Lokasi model ONNX |
| `RUPALOKA_ONNX_THREADS` | `0` | Jumlah thread ORT (`0` = otomatis) |
| `RUPALOKA_PREFER_GPU` | `true` | Pakai CUDA/DirectML/CoreML bila tersedia, fallback CPU |
| `RUPALOKA_OUTPUT_FORMAT` / `_QUALITY` | `PNG` / `90` | Format & kualitas keluaran default |
| `RUPALOKA_STORAGE_PATH` | `./data/store.db` | SQLite untuk tautan berbagi & preset |
| `RUPALOKA_JOB_WORKERS` | `2` | Worker thread untuk batch |
| `RUPALOKA_LOG_JSON` / `RUPALOKA_LOG_LEVEL` | `true` / `INFO` | Format & level log |

Halaman UI dan aset statis (`/`, `/static/*`, `/s/*`) selalu terbuka meski token aktif.

---

## 🔌 Ringkasan API

**Gambar**

| Endpoint | Keterangan |
|---|---|
| `POST /api/upscale` | Enhance 3× (`format`, `quality`, `sharpen`, `denoise`, `white_balance`) |
| `POST /api/enhance` | Penyesuaian dasar + `auto_levels`, `white_balance`, `denoise` |
| `POST /api/edit` | `grayscale`, `flip`, `rotate`, `rotate_free`, `blur`, `sharpen`, `resize`, `crop` |
| `POST /api/convert` | JPEG / PNG / WEBP + `quality` |
| `POST /api/watermark` | Watermark `text` atau file `logo` |
| `POST /api/remove-background` | U²-Net; `background` kosong = transparan |
| `POST /api/analyze` | Dimensi, skor ketajaman, saran denoise |
| `POST /api/compare-quality` | PSNR & SSIM (`file` vs `reference`) |
| `POST /api/pipeline` | `steps` JSON (mis. `[{"op":"upscale"},{"op":"sharpen","value":1.5}]`) |
| `POST /api/batch` | Banyak `files` → job ZIP (maks 50) |

**Sistem**

`GET /api/health` · `GET /api/metrics` · `POST /api/benchmark` ·
`GET /api/jobs` · `GET /api/jobs/{id}` · `GET /api/jobs/{id}/result` · `GET /api/jobs/{id}/events` (SSE) ·
`GET|POST /api/presets` · `DELETE /api/presets/{id}` ·
`POST /api/store` · `GET /api/store/stats` · `DELETE /api/store/{token}` · `GET /api/share/{token}` · `GET /raw/{token}`

### Contoh

```bash
# Enhance 3x (AI)
curl -X POST http://127.0.0.1:8000/api/upscale -F "file=@foto.jpg" -o hasil.png

# Crop lalu jadikan WEBP
curl -X POST http://127.0.0.1:8000/api/edit \
     -F "file=@foto.jpg" -F "operation=crop" \
     -F "left=100" -F "top=50" -F "right=900" -F "bottom=650" \
     -F "format=WEBP" -F "quality=85" -o crop.webp

# Pipeline: upscale + watermark
curl -X POST http://127.0.0.1:8000/api/pipeline \
     -F "file=@foto.jpg" \
     -F 'steps=[{"op":"upscale"},{"op":"watermark","text":"© Saya"}]' -o hasil.png

# Hapus latar (transparan)
curl -X POST http://127.0.0.1:8000/api/remove-background -F "file=@foto.jpg" -o nobg.png
```

---

## ⌨️ Pintasan & tema

| Tombol | Aksi |
|---|---|
| `U` | Enhance 3× (AI) |
| `E` | Terapkan enhance dasar |
| `Ctrl`+`Z` / `Ctrl`+`Y` | Undo / redo |
| `Ctrl`+`S` | Unduh hasil |
| `T` | Putar mode tema: **sistem → terang → gelap** |
| `?` | Bantuan · `Esc` menutup dialog / membatalkan crop |

Default tema adalah **mengikuti sistem** (`prefers-color-scheme`). Pilihan tersimpan di
`localStorage` dan ikut berubah otomatis saat pengaturan sistem berubah.

## 💻 CLI

```bash
python -m rupaloka enhance foto.jpg --upscale          # -> foto-upscaled.png
python -m rupaloka enhance foto.jpg --brightness 1.2 --auto-levels --denoise 1
python -m rupaloka edit foto.jpg --op crop --crop 10,10,400,300
python -m rupaloka edit foto.jpg --op resize --width 800 --format WEBP
python -m rupaloka bgremove foto.jpg --background 255,255,255
python -m rupaloka pipeline foto.jpg --steps '[{"op":"grayscale"},{"op":"sharpen","value":2}]'
python -m rupaloka info foto.jpg
python -m rupaloka batch *.jpg -o hasil --upscale --format WEBP
```

Setelah `pip install -e .`, perintah `rupaloka` tersedia langsung.

---

## ✨ Cara kerja *Generate* (fitur yang dapat dilatih)

Tab **Generate** melatih model generatif dari **contoh gambar yang Anda unggah**, lalu
membangkitkan gambar baru — semuanya di CPU, tanpa unduhan model pihak ketiga.

**Pelatihan** (`app/services/generate.py`):

1. Setiap contoh dicacah menjadi **sel** (default 16×16 px), lalu tiap sel direduksi
   menjadi warna rata-ratanya.
2. Semua warna sel diklaster dengan **k-means** menjadi *codebook* (default 16 warna) —
   inilah "kosakata warna" khas dari contoh Anda.
3. Setiap sel dipetakan ke indeks codebook → matriks token.
4. Model menyimpan **prior tata letak**: probabilitas token global, token yang sah per
   baris/kolom, dan **transisi Markov** antar sel tetangga, plus statistik **tekstur**
   (residual detail halus di dalam sel).

**Generasi**: sel dibangkitkan kiri→kanan, atas→bawah. Token berikutnya diambil dari
campuran prior posisi, transisi dari sel kiri/atas, dan distribusi global, lalu didorong
oleh **prompt warna** (`#87ceeb`) bila diisi. Hasil disusun kembali dari codebook,
opsional dihaluskan dan diberi tekstur.

Kontrol yang tersedia di UI:

| Kontrol | Efek |
|---|---|
| **Jumlah warna** | Ukuran codebook (4–64). Lebih tinggi = lebih kaya warna |
| **Ukuran sel** | Detail per sel (8–64 px). Lebih kecil = lebih rinci, latihan lebih lama |
| **Kreativitas** | 0 = patuh pada tata letak contoh, 1 = lebih bebas/bervariasi |
| **Tekstur** | Kekuatan grain halus hasil generasi |
| **Prompt** | Warna hex untuk mendorong hasil (mis. `#87ceeb #2e8b57`) |
| **Seed** | Angka tetap = hasil identik; kosong = acak |
| **Lebar/Tinggi** | 0 = mengikuti ukuran latih |

Klik chip warna pada panel untuk menambahkannya ke prompt. Hasil dapat diunduh,
digenerate 4× sebagai ZIP, atau **dibuka langsung di Editor** untuk diedit lanjut.

> Catatan jujur: ini **bukan** model difusi. Kualitasnya terbaik untuk pola, palet,
> dan komposisi yang mirip contoh (mis. tekstur, gradien, pola berulang, gaya warna).

### API generasi

| Endpoint | Keterangan |
|---|---|
| `POST /api/generate/datasets` | Unggah contoh (`files`, `name`) → dataset tersimpan |
| `GET` / `DELETE /api/generate/datasets[/{id}]` | Daftar / hapus dataset |
| `POST /api/generate/train` | Latih dari dataset: `{dataset_id, name, colors, cell}` |
| `POST /api/generate/train-upload` | Latih langsung dari unggahan (`files`, `name`, `colors`, `cell`, `save_dataset`) |
| `GET /api/generate/models` · `GET/DELETE /api/generate/models/{id}` | Kelola model |
| `GET /api/generate/colors?model_id=…` | Palet codebook, perplexity, info grid |
| `POST /api/generate/preview` | Satu gambar (header `X-Generate-Seed`) |
| `POST /api/generate/batch` | `count` gambar (maks 16) → ZIP |

```bash
# Latih dari beberapa contoh lalu bangkitkan
curl -X POST http://127.0.0.1:8000/api/generate/train-upload \
     -F "files=@contoh1.png" -F "files=@contoh2.png" -F "files=@contoh3.png" \
     -F "name=Model saya" -F "colors=16" -F "cell=16"

curl -X POST http://127.0.0.1:8000/api/generate/preview \
     -F "model_id=<id>" -F "prompt=#87ceeb #2e8b57" -F "creativity=0.4" -o hasil.png
```

## 🧠 Cara kerja *Enhance 3×*

Model `super-resolution-10.onnx` hanya memproses **satu kanal** dengan bentuk
masukan `[N, 1, 224, 224]` dan keluaran `[N, 1, 672, 672]`:

1. Gambar diubah ke **YCbCr**; kanal **Y** (kecerahan) dipisahkan.
2. Kanal Y dipotong menjadi **tile 224×224** (overlap 16 px) agar ukuran apa pun aman.
3. Tiap tile di-inferensi → 672×672 (skala **3×**), ditempel ke kanvas dengan membuang overlap.
4. Kanal **Cb/Cr** diperbesar bilinear ke ukuran hasil.
5. Ketiga kanal digabung kembali menjadi **RGB**.

Karena model hanya melihat kanal Y, detail warna tidak "dikarang" — warna tetap setia
pada aslinya. Inferensi berjalan di **thread pool** sehingga event loop FastAPI tidak
terblokir, dan sesi ONNX di-cache per konfigurasi thread.

---

## 🧪 Pengujian & kualitas kode

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 215 tes
ruff check .                 # lint
ruff format --check .        # format
```

Cakupan tes: semua endpoint, gambar ekstrem (1×1 dan 2000×1500), orientasi EXIF,
mode RGBA/16-bit/palet, format keluaran, crop (termasuk clamp), pipeline, batch+SSE,
rate limit & token, SQLite/berbagi, metrik PSNR/SSIM, dan verifikasi checksum model.

---

## 📌 Batasan yang diketahui

- Batch memakai thread pool di proses yang sama (bukan antrean terdistribusi).
- Hasil berbagi disimpan di SQLite lokal; belum ada penyimpanan objek (MinIO/S3).
- Hapus latar memakai U²-Net *kecil* (u2netp) demi kecepatan di CPU.
- Watermark logo menerima PNG transparan; penempatan memakai lima titik tetap.
- Tautan berbagi belum memiliki halaman galeri/riwayat.

Lihat [TODO.md](TODO.md) untuk rencana berikutnya.
