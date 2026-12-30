#!/usr/bin/env bash
# Helper pengembangan untuk Rupaloka.
#
# Pemakaian:
#   scripts/dev.sh setup   # buat .venv, pasang dependensi, unduh model, build CSS
#   scripts/dev.sh run     # jalankan server uvicorn dengan reload
#   scripts/dev.sh test    # jalankan pytest
#   scripts/dev.sh lint    # ruff check + ruff format --check
#   scripts/dev.sh css     # build Tailwind CSS sekali
set -euo pipefail

python_bin="${PYTHON:-python3}"
cd "$(dirname "$0")/.."

usage() {
  cat <<'EOF'
Pemakaian: scripts/dev.sh <perintah>

  setup   buat .venv, pasang requirements-dev, unduh model, npm install, build CSS
  run     jalankan uvicorn app.main:app --reload
  test    jalankan pytest
  lint    jalankan ruff check dan ruff format --check
  css     jalankan npm run build:css
EOF
}

cmd_setup() {
  if [ ! -d .venv ]; then
    "$python_bin" -m venv .venv
  fi
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements-dev.txt
  .venv/bin/python scripts/download_model.py || echo "peringatan: unduh model gagal (lewati)" >&2
  if command -v npm >/dev/null 2>&1; then
    npm install
    npm run build:css
  else
    echo "peringatan: npm tidak ditemukan; lewati build CSS" >&2
  fi
}

cmd_run() {
  local py=".venv/bin/python"
  [ -x "$py" ] || py="$python_bin"
  "$py" -m uvicorn app.main:app --reload
}

cmd_test() {
  local py=".venv/bin/python"
  [ -x "$py" ] || py="$python_bin"
  "$py" -m pytest -q
}

cmd_lint() {
  local ruff=".venv/bin/ruff"
  if [ ! -x "$ruff" ]; then
    ruff="ruff"
  fi
  "$ruff" check .
  "$ruff" format --check .
}

cmd_css() {
  npm run build:css
}

case "${1:-}" in
  setup) cmd_setup ;;
  run) cmd_run ;;
  test) cmd_test ;;
  lint) cmd_lint ;;
  css) cmd_css ;;
  ""|-h|--help|help) usage ;;
  *)
    echo "peringatan: perintah tidak dikenal: $1" >&2
    usage >&2
    exit 2
    ;;
esac
