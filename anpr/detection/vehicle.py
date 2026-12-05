"""Vehicle detection with an Ultralytics YOLO COCO model."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from ..config import Settings
from ..models import ensure_file

log = logging.getLogger(__name__)

# COCO class ids -> our categories
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CATEGORY_IDS = {v: k for k, v in VEHICLE_CLASSES.items()}
ULTRALYTICS_ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"


class VehicleDetector:
    def __init__(self, settings: Settings, device: str):
        from ultralytics import YOLO

        self.settings = settings
        self.device = device
        name = settings.vehicle_model
        path = Path(name) if Path(name).is_absolute() else Path(settings.models_dir) / name
        got = ensure_file(path, ULTRALYTICS_ASSETS + Path(name).name)
        self.model = YOLO(str(got or name))
        self.half = device.startswith("cuda")
        self._lock = threading.Lock()
        log.info("Vehicle model loaded: %s on %s", got or name, device)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an (N, 6) float array: x1, y1, x2, y2, conf, coco_class."""
        with self._lock:
            res = self.model.predict(frame, imgsz=self.settings.vehicle_imgsz,
                                     conf=self.settings.vehicle_conf,
                                     classes=list(VEHICLE_CLASSES), device=self.device,
                                     verbose=False, **({'half': True} if self.half else {}))[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                               b.cls.cpu().numpy()[:, None]], axis=1).astype(np.float32)
