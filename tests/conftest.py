"""Shared fixtures. Unit tests use light fakes for the neural models so they run
in seconds; the real models are exercised by the end-to-end video run
(scripts/e2e_video.py) and by tests marked ``models``."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from anpr.config import load_settings  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "models: needs the real downloaded YOLO/EasyOCR models (slow)")


@pytest.fixture
def settings(tmp_path):
    return load_settings(path=tmp_path / "none.json", data_dir=str(tmp_path / "data"),
                         models_dir=str(ROOT / "models"), backup_interval_hours=0)


class FakeVehicleDetector:
    """Finds bright/colourful rectangles (the synthetic vehicles) by contour analysis,
    or returns scripted boxes when ``script`` is set (callable ts->array)."""

    def __init__(self):
        self.script = None
        self.ts = 0.0

    def detect(self, frame):
        if self.script is not None:
            return self.script(self)
        hsv_v = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(hsv_v, 55)
        _, th = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w > 120 and h > 80:
                out.append([x, y, x + w, y + h, 0.9, 2])
        return np.array(out, np.float32).reshape(-1, 6)


class FakePlateDetector:
    name = "fake"

    def detect_many(self, crops):
        res = []
        for c in crops:
            h, w = c.shape[:2]
            if h < 80:
                res.append([])
                continue
            # synthetic plate sits 70px above the bottom, 30px from the left, 140x36
            res.append([(30, max(0, h - 70), min(w, 170), max(1, h - 34), 0.9)])
        return res


class FakeOCR:
    def __init__(self, text="AB12CDE", conf=0.9):
        self.text, self.conf = text, conf

    def read(self, img):
        return (self.text, self.conf) if img is not None and img.size else ("", 0.0)


class ColorOCR:
    """Identifies which synthetic vehicle a plate crop belongs to from the vehicle
    colour visible in the crop's top padding rows; returns "" when unsure."""

    def __init__(self):
        from make_synthetic_video import VEHICLES

        self.table = [(np.array(col, float), plate) for plate, col, *_ in VEHICLES]

    def read(self, img):
        if img is None or img.size == 0:
            return "", 0.0
        top = img[:2].reshape(-1, 3).mean(axis=0) if img.ndim == 3 else None
        if top is None:
            return "", 0.0
        d, plate = min((np.linalg.norm(top - c), p) for c, p in self.table)
        return (plate, 0.9) if d < 60 else ("", 0.0)


class FakeModels:
    def __init__(self, ocr_text="AB12CDE", ocr=None):
        self._v, self._p = FakeVehicleDetector(), FakePlateDetector()
        self._o = ocr or FakeOCR(ocr_text)
        self.device = "cpu"

    def vehicle_detector(self):
        return self._v

    def plate_detector(self):
        return self._p

    def ocr(self):
        return self._o

    def status(self):
        return {"device": "cpu", "vehicle_model": "fake", "plate_detector": "fake", "ocr": "fake"}


@pytest.fixture
def fake_models():
    return FakeModels()


@pytest.fixture
def color_models():
    return FakeModels(ocr=ColorOCR())


@pytest.fixture
def synthetic_video(tmp_path):
    from make_synthetic_video import render

    p = tmp_path / "synthetic.mp4"
    truth = render(str(p), seconds=5, fps=20)
    return p, truth
