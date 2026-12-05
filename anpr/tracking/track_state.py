"""Per-track memory: box history, category votes, plate candidates and OCR reads."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from ..enhancement.enhance import BestFrameSelector


@dataclass
class TrackState:
    track_id: int
    first_ts: float
    last_ts: float
    box: tuple[float, float, float, float] = (0, 0, 0, 0)
    conf: float = 0.0
    class_votes: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    ground: deque = field(default_factory=lambda: deque(maxlen=400))  # (ts, x_px, y_px)
    plates: BestFrameSelector = field(default_factory=lambda: BestFrameSelector(4))
    ocr_reads: list[tuple[str, float]] = field(default_factory=list)
    last_ocr_quality: float = 0.0
    frames_since_ocr: int = 99
    best_vehicle: np.ndarray | None = None
    best_vehicle_area: float = 0.0
    plate_box: tuple[int, int, int, int] | None = None  # last plate box in frame coords
    provisional: dict | None = None  # current vote result (for overlays)
    live_speed: dict | None = None
    events: list[str] = field(default_factory=list)
    crossing_ts: float | None = None
    hits: int = 0

    def update(self, ts: float, box, conf: float, cls: int) -> None:
        self.last_ts = ts
        self.box = tuple(float(v) for v in box)
        self.conf = conf
        self.class_votes[int(cls)] += conf
        x1, y1, x2, y2 = self.box
        self.ground.append((ts, (x1 + x2) / 2.0, y2))
        self.hits += 1
        self.frames_since_ocr += 1

    @property
    def coco_class(self) -> int:
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0] if self.class_votes else -1
