#!/usr/bin/env bash
# Mini ANPR - Linux/macOS installer. Usage: ./install.sh [--gpu]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -c "import sys; assert sys.version_info >= (3,9)" || { echo "Python 3.9+ required"; exit 1; }
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
if [ "${1:-}" = "--gpu" ]; then
  pip install torch torchvision                      # default PyPI wheels include CUDA on Linux
elif [ "$(uname)" = "Darwin" ]; then
  pip install torch torchvision                      # macOS wheels (MPS used when available)
else
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt
pip uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true
pip install opencv-python-headless
[ -f config.json ] || cp config.example.json config.json
python scripts/download_models.py || echo "WARNING: model download failed - models will be fetched on first start."
echo; echo "Done. Start with ./run.sh and open http://localhost:8000"
