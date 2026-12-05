"""Download all model weights into ./models (run by the install scripts).

    python scripts/download_models.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anpr.config import load_settings  # noqa: E402
from anpr.models import ModelRegistry  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    s = load_settings()
    reg = ModelRegistry.get(s)
    reg.vehicle_detector()
    plate = reg.plate_detector()
    reg.ocr()
    print(f"OK - device={reg.device} plate_detector={plate.name} models in {s.models_dir}")
    if plate.name == "classical":
        print("NOTE: plate YOLO weight could not be downloaded; the classical OpenCV plate localiser will be used.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
