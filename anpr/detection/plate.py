"""Licence-plate localisation inside vehicle crops (pluggable).

Two implementations share the ``PlateDetector`` interface:

* ``YoloPlateDetector`` – a YOLO model fine-tuned for licence plates
  (default weight: morsetechlab/yolov11-license-plate-detection, "v1n",
  AGPL-3.0, downloaded from Hugging Face on first run).
* ``ClassicalPlateDetector`` – an OpenCV morphology/edge based localiser used
  automatically when the weight is unavailable (offline install) or when
  ``plate_detector = "classical"``.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from ..models import ensure_file

log = logging.getLogger(__name__)

Box = tuple[int, int, int, int, float]  # x1, y1, x2, y2, conf (crop coordinates)


class PlateDetector:
    name = "base"

    def detect(self, crop: np.ndarray) -> list[Box]:
        raise NotImplementedError

    def detect_many(self, crops: list[np.ndarray]) -> list[list[Box]]:
        return [self.detect(c) for c in crops]


class YoloPlateDetector(PlateDetector):
    name = "yolo"

    def __init__(self, weight: Path, device: str, conf: float, imgsz: int):
        from ultralytics import YOLO

        self.model = YOLO(str(weight))
        self.device, self.conf, self.imgsz = device, conf, imgsz
        self.half = device.startswith("cuda")
        self._lock = threading.Lock()
        self.name = f"yolo:{weight.name}"

    def detect_many(self, crops: list[np.ndarray]) -> list[list[Box]]:
        crops = [c for c in crops]
        if not crops:
            return []
        with self._lock:
            results = self.model.predict(crops, imgsz=self.imgsz, conf=self.conf,
                                         device=self.device, verbose=False, **({'half': True} if self.half else {}))
        out: list[list[Box]] = []
        for r in results:
            boxes: list[Box] = []
            if r.boxes is not None:
                for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    boxes.append((int(x1), int(y1), int(x2), int(y2), float(c)))
            boxes.sort(key=lambda b: b[4], reverse=True)
            out.append(boxes)
        return out

    def detect(self, crop: np.ndarray) -> list[Box]:
        return self.detect_many([crop])[0]


class ClassicalPlateDetector(PlateDetector):
    """Finds high-contrast rectangular regions with plate-like aspect ratio
    containing several character-sized blobs."""

    name = "classical"

    def __init__(self, min_aspect: float = 1.8, max_aspect: float = 7.0):
        self.min_aspect, self.max_aspect = min_aspect, max_aspect

    def detect(self, crop: np.ndarray) -> list[Box]:
        if crop is None or crop.size == 0:
            return []
        H, W = crop.shape[:2]
        scale = 1.0
        if W < 300:
            scale = 300.0 / W
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            H, W = crop.shape[:2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.bilateralFilter(gray, 7, 50, 50)
        kw = max(9, int(W * 0.06)) | 1
        rect = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, max(3, kw // 3)))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect)  # dark chars on light plate
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect)  # light chars on dark plate
        cands: list[Box] = []
        for feat in (blackhat, tophat):
            gx = cv2.Sobel(feat, cv2.CV_32F, 1, 0, ksize=3)
            gx = np.abs(gx)
            gx = (255 * (gx - gx.min()) / (gx.max() - gx.min() + 1e-6)).astype(np.uint8)
            gx = cv2.GaussianBlur(gx, (5, 5), 0)
            gx = cv2.morphologyEx(gx, cv2.MORPH_CLOSE, rect)
            _, th = cv2.threshold(gx, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            th = cv2.erode(th, None, iterations=2)
            th = cv2.dilate(th, None, iterations=2)
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                x, y, w, h = cv2.boundingRect(c)
                if h == 0:
                    continue
                # the response covers the character band; grow it to the plate border
                py, px = int(h * 0.35), int(w * 0.05)
                x, y = max(0, x - px), max(0, y - py)
                w, h = min(W - x, w + 2 * px), min(H - y, h + 2 * py)
                ar = w / h
                if not (self.min_aspect <= ar <= self.max_aspect):
                    continue
                if w < 0.08 * W or w > 0.9 * W or h < 8:
                    continue
                score = self._score(gray[y:y + h, x:x + w], y / H)
                if score > 0:
                    cands.append((x, y, x + w, y + h, score))
        cands = _nms(cands, 0.3)
        return [(int(a / scale), int(b / scale), int(c / scale), int(d / scale), s) for a, b, c, d, s in cands[:3]]

    @staticmethod
    def _score(region: np.ndarray, rel_y: float) -> float:
        if region.size == 0:
            return 0.0
        _, bw = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        best = 0
        for img in (bw, 255 - bw):
            n, _, stats, _ = cv2.connectedComponentsWithStats(img)
            h = region.shape[0]
            chars = [s for s in stats[1:] if 0.35 * h <= s[3] <= 0.95 * h and s[2] < 0.6 * h * 1.2 and s[4] > 10]
            best = max(best, len(chars))
        if best < 3:
            return 0.0
        pos = 1.0 if rel_y > 0.3 else 0.6  # plates rarely sit in the top of the vehicle
        return float(min(best, 9) / 9.0 * pos * 0.9)


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _nms(boxes: list[Box], thr: float) -> list[Box]:
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    keep: list[Box] = []
    for b in boxes:
        if all(_iou(b, k) < thr for k in keep):
            keep.append(b)
    return keep


def build_plate_detector(settings: Settings, device: str) -> PlateDetector:
    mode = settings.plate_detector
    if mode in ("auto", "yolo"):
        p = Path(settings.plate_model)
        if not p.is_absolute():
            p = Path(settings.models_dir) / p
        weight = ensure_file(p, settings.plate_model_url)
        if weight is not None:
            try:
                det = YoloPlateDetector(weight, device, settings.plate_conf, settings.plate_imgsz)
                log.info("Plate detector: %s", det.name)
                return det
            except Exception as e:
                log.warning("YOLO plate model failed to load (%s); using classical", e)
        elif mode == "yolo":
            log.warning("Plate weight unavailable; falling back to classical detector")
    log.info("Plate detector: classical OpenCV")
    return ClassicalPlateDetector()
