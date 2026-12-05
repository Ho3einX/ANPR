"""Model registry: every heavy model is loaded exactly once per process.

Inference on a shared model is serialised with a lock, which also bounds CPU
use when several cameras run at once (they take turns instead of
oversubscribing the cores).
"""
from __future__ import annotations

import logging
import threading
import urllib.request
from pathlib import Path

from .config import Settings

log = logging.getLogger(__name__)


def detect_device(pref: str = "auto") -> str:
    """Return the torch device string: CUDA if available, then Apple MPS, else CPU."""
    if pref and pref != "auto":
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # torch missing or broken -> CPU
        pass
    return "cpu"


def ensure_file(path: Path, url: str | None) -> Path | None:
    if path.exists() and path.stat().st_size > 0:
        return path
    if not url:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url, path)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
        return path
    except Exception as e:  # offline etc.
        log.warning("Download failed (%s): %s", url, e)
        tmp.unlink(missing_ok=True)
        return None


class ModelRegistry:
    _instance: "ModelRegistry | None" = None
    _cls_lock = threading.Lock()

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = detect_device(settings.device)
        self._lock = threading.Lock()
        self._vehicle = None
        self._plate = None
        self._ocr = None
        log.info("Inference device: %s", self.device)

    @classmethod
    def get(cls, settings: Settings | None = None) -> "ModelRegistry":
        with cls._cls_lock:
            if cls._instance is None:
                if settings is None:
                    raise RuntimeError("ModelRegistry not initialised")
                cls._instance = cls(settings)
            return cls._instance

    @classmethod
    def reset(cls):
        with cls._cls_lock:
            cls._instance = None

    @property
    def use_gpu(self) -> bool:
        return self.device.startswith("cuda")

    def vehicle_detector(self):
        with self._lock:
            if self._vehicle is None:
                from .detection.vehicle import VehicleDetector

                self._vehicle = VehicleDetector(self.settings, self.device)
            return self._vehicle

    def plate_detector(self):
        with self._lock:
            if self._plate is None:
                from .detection.plate import build_plate_detector

                self._plate = build_plate_detector(self.settings, self.device)
            return self._plate

    def ocr(self):
        with self._lock:
            if self._ocr is None:
                from .ocr.engine import OCREngine

                s = self.settings
                self._ocr = OCREngine(s.ocr_languages, self.use_gpu, s.ocr_allowlist,
                                      str(Path(s.models_dir) / "easyocr"))
            return self._ocr

    def status(self) -> dict:
        return {
            "device": self.device,
            "vehicle_model": self.settings.vehicle_model if self._vehicle else None,
            "plate_detector": getattr(self._plate, "name", None),
            "ocr": "easyocr" if self._ocr else None,
        }
