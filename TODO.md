# TODO — Rupaloka

Status: **v0.4.0 selesai.** Rencana v0.1–v0.3 tuntas; aplikasi kini bermerek **Rupaloka** dengan logo SVG & favicon.

Legenda: `[x]` selesai · `[ ]` belum · `[~]` sebagian

---

## ✅ Selesai v0.1.0 (fondasi)

- [x] Struktur proyek FastAPI + service layer
- [x] `GET /api/health` (status + kesiapan model)
- [x] `POST /api/upscale` — enhance 3× dengan ONNX Sub-Pixel CNN
- [x] Tiling 224×224 dengan overlap 16 px
- [x] Pipeline YCbCr (kanal Y via model, Cb/Cr bilinear)
- [x] `POST /api/enhance` — kecerahan, kontras, saturasi, ketajaman
- [x] `POST /api/edit` — grayscale, flip, rotate, blur, resize
- [x] `POST /api/convert` — JPEG / PNG / WEBP + kualitas
- [x] Validasi unggahan (tipe file, maks 25 MB, maks 40 MP)
- [x] Antarmuka Tailwind: drag & drop, slider pembanding, panel tab
- [x] Build Tailwind lokal (tanpa CDN)
- [x] `scripts/download_model.py`
- [x] Tes pytest, README, TODO

## ✅ Selesai v0.2.0 (item yang diminta)

### Performa & backend
- [x] Inferensi di thread pool (`run_in_executor`) — event loop tidak terblokir
- [x] Antrean pekerjaan + progres (`/api/jobs/{id}`, SSE `/api/jobs/{id}/events`)
- [x] Cache sesi ONNX per jumlah thread (`intra_op_num_threads`) + `POST /api/benchmark`
- [x] Dukungan GPU (CUDA/DirectML/CoreML) dengan fallback CPU otomatis
- [x] Mode batch (maks 50 gambar) → ZIP
- [x] Format keluaran dapat dipilih (PNG/JPEG/WEBP) di semua endpoint

### Kualitas gambar
- [x] Opsi *sharpen setelah upscale* + perbandingan **PSNR/SSIM** (`/api/compare-quality`)
- [x] Denoise & auto white balance sebelum upscale
- [x] Auto-levels dan unsharp mask
- [x] Watermark teks & logo (`/api/watermark`)
- [x] Mode hapus latar belakang (U²-Net / u2netp) — `/api/remove-background`
- [~] Skala 2× dan 4× — **hanya 3×** (model Sub-Pixel CNN berskala tetap 3×; skala lain butuh model berbeda, lihat rencana di bawah)
- [~] Mode *face enhancement* — belum ada (butuh model khusus wajah)

### Frontend
- [x] Crop interaktif (tarik kotak, ubah ukuran, rasio 1:1 / 16:9 / 3:4)
- [x] Rotasi bebas dengan slider sudut
- [x] Undo/redo riwayat edit
- [x] Tema gelap/terang tersimpan di localStorage
- [x] Pintasan keyboard (`U`, `E`, `Ctrl+Z/Y/S`, `T`, `?`, `Esc`)
- [x] Mode perbandingan *split* & *berdampingan* + tampilan hasil saja
- [x] Drag & drop banyak file + galeri thumbnail
- [x] PWA (manifest + service worker offline shell) dan tata letak mobile

### Kualitas kode & operasional
- [x] `ruff` (lint + format) dan konfigurasi di `pyproject.toml`
- [x] CI GitHub Actions (Python 3.11 & 3.12, lint, format, tes)
- [x] `Dockerfile` + `docker-compose.yml` (non-root, healthcheck, volume model/data)
- [x] Konfigurasi via environment variable (`RUPALOKA_*`)
- [x] Logging terstruktur JSON + metrik (`/api/metrics`, `X-Process-Time-Ms`)
- [x] Tes tambahan: 1×1, 2000×1500, EXIF orientation, RGBA, 16-bit, P-mode
- [x] Pemeriksaan integritas model (SHA-256 di unduh & `/api/health`)
- [x] `scripts/dev.sh` (setup/run/test/lint/css)

### Keamanan
- [x] Autentikasi token opsional (`RUPALOKA_API_TOKEN`, `X-API-Token` / Bearer)
- [x] Rate limiting per IP (middleware, 429 + `Retry-After`)
- [x] Sanitasi nama file (`safe_filename`) dan validasi ketat parameter

### Ide jangka panjang
- [x] REST + CLI (`rupaloka`) berbagi kode service yang sama
- [x] Plugin pipeline: rantai operasi yang dapat disimpan sebagai preset
- [x] Penyimpanan hasil opsional (SQLite) + tautan berbagi `/s/{token}`
- [~] Editor kanvas penuh (layer, teks, stiker) — belum; saat ini crop/rotate/watermark saja
- [ ] Hapus latar via model lain — sudah ada U²-Net; alternatif belum

---

## ✅ Selesai v0.4.0 (identitas merek)

- [x] Nama baru **Rupaloka** (rupa + loka) menggantikan seluruh rujukan lama
- [x] Logo SVG utama, favicon SVG yang disederhanakan, ikon maskable PWA, dan lockup logo
- [x] Favicon dipasang di `index.html` & `share.html`; manifest PWA memakai ikon baru
- [x] Paket CLI di-rename `rupaloka` (perintah `rupaloka` / `python -m rupaloka`)
- [x] Env var `RUPALOKA_*`, localStorage `rupaloka-theme`, nama unduhan berawalan `rupaloka-`
- [x] 17 tes baru untuk aset merek (total 253 tes); README/TODO diperbarui

---

## ✅ Selesai v0.3.0 (generasi gambar + tema)

- [x] Model generatif **yang dapat dilatih** dari contoh gambar unggahan
      (`app/services/generate.py`: k-means codebook, prior posisi baris/kolom,
      transisi Markov, tekstur residual)
- [x] Unggah dataset contoh, latih dari dataset, atau latih langsung dari unggahan
- [x] Generate satu gambar (`/api/generate/preview`) dan batch ZIP (`/api/generate/batch`)
- [x] Kontrol: jumlah warna, ukuran sel, kreativitas, tekstur, prompt warna hex,
      seed tetap, ukuran keluaran, haluskan
- [x] Kelola model tersimpan: daftar, cari, pilih, hapus, pratinjau palet codebook
- [x] Menu baru **Editor / Generate** di header; hasil generate dapat dibuka di Editor
- [x] **Toggle tema 3 mode**: sistem (default, ikut `prefers-color-scheme`), terang, gelap
- [x] Pintasan `T` memutar ketiga mode; pilihan tersimpan di `localStorage`
- [x] 22 tes baru untuk fitur generasi (total 237 tes)

---

## 🔜 Berikutnya (v0.4)

- [ ] Skala 2× dan 4× dengan model tambahan (Real-ESRGAN / SwinIR ONNX) + pemilih model
- [ ] Editor kanvas penuh (layer, teks, stiker, kuas)
- [ ] Riwayat & galeri hasil tersimpan di UI (bukan hanya tautan berbagi)
- [ ] Antrean terdistribusi (Celery/RQ + Redis) untuk batch besar
- [ ] Penyimpanan objek (S3/MinIO) sebagai alternatif SQLite
- [ ] Batch: pilih preset pipeline langsung dari UI
- [ ] Perbandingan metrik kualitas otomatis setelah setiap operasi
- [ ] Tes browser otomatis (Playwright) di CI
- [ ] Dukungan HEIC/AVIF dan metadata EXIF/XMP saat ekspor
- [ ] i18n (Indonesia/Inggris) pada antarmuka

### Rencana fitur generasi lanjutan
- [ ] Model difusi/transformer terlatih penuh (butuh PyTorch + GPU) sebagai opsi kualitas tinggi
- [ ] Image-to-image: mulai dari sketsa/gambar acuan, bukan hanya noise
- [ ] Pelatihan bertahap (fine-tune) dan penggabungan beberapa model
- [ ] Pratinjau langsung saat slider digeser (debounce) tanpa menekan Generate
- [ ] Riwayat generasi dengan metadata seed & prompt, bisa dibuka ulang
- [ ] Ekspor/impor model (unduh `.json` model untuk dipakai di mesin lain)
