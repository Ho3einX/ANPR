#!/usr/bin/env bash
# Mini ANPR - start the dashboard. Example: ./run.sh --host 0.0.0.0 --port 8080
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./install.sh first."; exit 1; }
exec .venv/bin/python -m anpr "$@"
