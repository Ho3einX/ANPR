"""Speed estimation.

Single camera: track ground-contact points (bottom-centre of the vehicle box)
are projected to road-plane metres with the calibration homography while the
vehicle is inside the measurement zone. Speed is the magnitude of the
least-squares velocity fit of X(t) and Y(t), which is robust to per-frame box
jitter. Without calibration only a pixel speed is computed and the result is
explicitly marked ``uncalibrated``/unreliable (no km/h is reported).

Dual camera: average speed = configured distance / time between the plate
being seen at camera A and at camera B.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration, image_to_world


@dataclass
class SpeedResult:
    speed_kmh: float | None
    pixel_speed: float | None
    method: str  # single | dual | uncalibrated
    confidence: float
    reliable: bool
    samples: int = 0
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def fit_velocity(ts: np.ndarray, xy: np.ndarray) -> tuple[float, float]:
    """Return (speed units/s, r2) from a least-squares linear fit of position vs time."""
    t = ts - ts.mean()
    denom = float((t ** 2).sum())
    if denom <= 0:
        return 0.0, 0.0
    vx = float((t * (xy[:, 0] - xy[:, 0].mean())).sum() / denom)
    vy = float((t * (xy[:, 1] - xy[:, 1].mean())).sum() / denom)
    pred = np.outer(t, [vx, vy]) + xy.mean(axis=0)
    ss_res = float(((xy - pred) ** 2).sum())
    ss_tot = float(((xy - xy.mean(axis=0)) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(np.hypot(vx, vy)), r2


class SingleCameraSpeed:
    def __init__(self, calibration: Calibration | None, min_duration_s: float = 0.4, min_samples: int = 4):
        self.cal = calibration
        self.min_duration = min_duration_s
        self.min_samples = min_samples
        self._H_cache: dict[tuple[int, int], np.ndarray] = {}

    def _H(self, w: int, h: int) -> np.ndarray:
        if (w, h) not in self._H_cache:
            self._H_cache[(w, h)] = self.cal.homography(w, h)
        return self._H_cache[(w, h)]

    def estimate(self, samples: list[tuple[float, float, float]], frame_w: int, frame_h: int) -> SpeedResult | None:
        """samples: (timestamp_s, x_px, y_px) ground points of one track."""
        if len(samples) < 2:
            return None
        arr = np.asarray(samples, dtype=np.float64)
        if self.cal is None:
            arr_ok = arr
            if len(arr_ok) < self.min_samples or arr_ok[-1, 0] - arr_ok[0, 0] < self.min_duration:
                return None
            v, r2 = fit_velocity(arr_ok[:, 0], arr_ok[:, 1:3])
            return SpeedResult(None, round(v, 2), "uncalibrated", 0.0, False, len(arr_ok),
                               float(arr_ok[-1, 0] - arr_ok[0, 0]))
        norm = arr[:, 1:3] / np.array([frame_w, frame_h])
        mask = np.array([self.cal.in_zone((p[0], p[1])) for p in norm])
        sel = arr[mask]
        if len(sel) < self.min_samples:
            return None
        dur = float(sel[-1, 0] - sel[0, 0])
        if dur < self.min_duration:
            return None
        world = image_to_world(self._H(frame_w, frame_h), sel[:, 1:3])
        v, r2 = fit_velocity(sel[:, 0], world)
        pv, _ = fit_velocity(sel[:, 0], sel[:, 1:3])
        kmh = v * 3.6
        # confidence: sample count, duration and linearity of the motion
        conf = min(1.0, len(sel) / 10.0) * min(1.0, dur / 1.0) * max(0.0, r2)
        return SpeedResult(round(kmh, 1), round(pv, 2), "single", round(conf, 3), conf >= 0.3,
                           len(sel), dur)


def dual_camera_speed(distance_m: float, ts_a: float, ts_b: float, plate_conf_a: float, plate_conf_b: float,
                      max_travel_s: float = 600.0) -> SpeedResult | None:
    dt = ts_b - ts_a
    if dt <= 0 or dt > max_travel_s or distance_m <= 0:
        return None
    kmh = distance_m / dt * 3.6
    conf = float(min(plate_conf_a, plate_conf_b))
    return SpeedResult(round(kmh, 1), None, "dual", round(conf, 3), conf >= 0.5, 2, dt)
