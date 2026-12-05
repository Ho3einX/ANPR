"""Classical (weight-free) plate localiser fallback and detector factory."""
import cv2
import numpy as np

from anpr.detection.plate import ClassicalPlateDetector, build_plate_detector


def vehicle_crop_with_plate(plate_xy=(110, 200), text="AB12 CDE"):
    rng = np.random.default_rng(3)
    img = np.full((320, 400, 3), 90, np.uint8)
    img = cv2.add(img, rng.integers(0, 12, img.shape, dtype=np.uint8))
    cv2.rectangle(img, (40, 60), (360, 150), (140, 140, 150), -1)  # windscreen
    x, y = plate_xy
    cv2.rectangle(img, (x, y), (x + 180, y + 42), (235, 235, 235), -1)
    cv2.putText(img, text, (x + 8, y + 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2)
    return img


def test_classical_detector_finds_plate():
    img = vehicle_crop_with_plate()
    boxes = ClassicalPlateDetector().detect(img)
    assert boxes, "no plate candidate found"
    x1, y1, x2, y2, score = boxes[0]
    # overlaps the true plate rectangle (110,200)-(290,242)
    ix = max(0, min(x2, 290) - max(x1, 110))
    iy = max(0, min(y2, 242) - max(y1, 200))
    assert ix * iy > 0.4 * 180 * 42 and score > 0


def test_classical_detector_empty_input():
    assert ClassicalPlateDetector().detect(np.zeros((0, 0, 3), np.uint8)) == []
    assert ClassicalPlateDetector().detect(np.full((200, 300, 3), 128, np.uint8)) == []


def test_factory_falls_back_to_classical_without_weight(settings, tmp_path):
    settings.plate_detector = "auto"
    settings.plate_model = str(tmp_path / "missing.pt")
    settings.plate_model_url = ""  # offline
    assert build_plate_detector(settings, "cpu").name == "classical"
    settings.plate_detector = "classical"
    assert build_plate_detector(settings, "cpu").name == "classical"
