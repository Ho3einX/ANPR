"""Smoke tests with the real downloaded models on a real traffic frame.
Skipped automatically when the models or the test video are not present
(the video is not committed: see reports/TEST_REPORT.md for its source)."""
from pathlib import Path

import cv2
import pytest

from anpr.config import load_settings
from anpr.models import ModelRegistry

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "videos" / "traffic_4k_20s.mp4"
MODELS = ROOT / "models"

pytestmark = [pytest.mark.models,
              pytest.mark.skipif(not VIDEO.exists() or not (MODELS / "yolov8n.pt").exists()
                                 or not (MODELS / "license-plate-finetune-v1n.pt").exists(),
                                 reason="real models / test video not available")]


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    ModelRegistry.reset()
    s = load_settings(path=tmp_path_factory.mktemp("c") / "none.json",
                      data_dir=str(tmp_path_factory.mktemp("d")), models_dir=str(MODELS))
    reg = ModelRegistry.get(s)
    yield reg
    ModelRegistry.reset()


@pytest.fixture(scope="module")
def frame():
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
    ok, f = cap.read()
    cap.release()
    assert ok
    return f


def test_singleton_models(registry):
    assert registry.vehicle_detector() is registry.vehicle_detector()
    assert registry.plate_detector().name.startswith("yolo:")
    assert registry.device in ("cpu", "cuda:0", "mps")


def test_vehicle_and_plate_detection_and_ocr_on_real_frame(registry, frame):
    dets = registry.vehicle_detector().detect(frame)
    assert len(dets) >= 8  # busy dual carriageway
    big = sorted(dets, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]), reverse=True)[:5]
    crops = [frame[int(d[1]):int(d[3]), int(d[0]):int(d[2])] for d in big]
    plates = registry.plate_detector().detect_many(crops)
    assert sum(1 for p in plates if p) >= 2
    texts = []
    for crop, boxes in zip(crops, plates):
        if boxes:
            x1, y1, x2, y2, _ = boxes[0]
            texts.append(registry.ocr().read(crop[y1:y2, x1:x2])[0])
    assert any(len(t) >= 4 for t in texts), texts
