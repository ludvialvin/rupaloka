# syntax=docker/dockerfile:1
#
# Rupaloka - image produksi
#
# Build:
#   docker build -t rupaloka .
#
# Model ONNX TIDAK di-bake ke dalam image secara bawaan. Unduh sekali ke volume
# yang di-mount di /app/models (lihat docker-compose.yml), misalnya:
#
#   docker run --rm -v "$(pwd)/models:/app/models" rupaloka \
#       python scripts/download_model.py --all
#
# atau langsung dari host: python scripts/download_model.py --all
#
# Jalankan:
#   docker run -p 8000:8000 -v "$(pwd)/models:/app/models" \
#       -v "$(pwd)/data:/app/data" rupaloka
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependensi sistem: Pillow (libjpeg, zlib) dan onnxruntime (libgl1, libglib).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libjpeg62-turbo \
        zlib1g \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY rupaloka ./rupaloka
COPY scripts ./scripts
COPY pyproject.toml README.md ./

# Model diunduh ke /app/models lewat: python scripts/download_model.py --all
# (atau mount volume ./models:/app/models). Tidak di-bake ke image.
RUN useradd --create-home --uid 10001 rupaloka \
    && mkdir -p /app/models /app/data \
    && chown -R rupaloka:rupaloka /app

USER rupaloka

ENV RUPALOKA_HOST=0.0.0.0 \
    RUPALOKA_PORT=8000 \
    RUPALOKA_MODEL_DIR=/app/models \
    RUPALOKA_STORAGE_PATH=/app/data/store.db \
    RUPALOKA_LOG_JSON=true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${RUPALOKA_PORT:-8000}/api/health" >/dev/null || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
