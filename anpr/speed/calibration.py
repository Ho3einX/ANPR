"""Perspective calibration: image points <-> road-plane metres via homography.

The user marks four points on the road in a camera snapshot (e.g. the corners
of a lane segment) and enters their real-world coordinates in metres (e.g.
lane width 3.5 m, dash spacing 12 m). Image coordinates are stored normalised
(0..1) and scaled to the actual frame size at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..events.zones import point_in_polygon


@dataclass
class Calibration:
    image_points: np.ndarray  # (4, 2) normalised 0..1
    world_points: np.ndarray  # (4, 2) metres
    zone: list[tuple[float, float]] | None = None  # measurement polygon (normalised); default = the 4 points

    @classmethod
    def from_dict(cls, d: dict | None) -> "Calibration | None":
        if not d or len(d.get("image_points") or []) != 4 or len(d.get("world_points") or []) != 4:
            return None
        cal = cls(np.asarray(d["image_points"], dtype=np.float64), np.asarray(d["world_points"], dtype=np.float64),
                  [tuple(p) for p in d["zone"]] if d.get("zone") else None)
        cal.validate()
        return cal

    def validate(self) -> None:
        for pts, what in ((self.image_points, "image"), (self.world_points, "world")):
            area = cv2.contourArea(pts.astype(np.float32))
            if area <= 1e-9:
                raise ValueError(f"calibration {what} points are degenerate (collinear or repeated)")

    def homography(self, frame_w: int = 1, frame_h: int = 1) -> np.ndarray:
        src = self.image_points * np.array([frame_w, frame_h])
        H, _ = cv2.findHomography(src.astype(np.float32), self.world_points.astype(np.float32), 0)
        if H is None:
            raise ValueError("homography could not be computed")
        return H

    def measurement_zone(self) -> list[tuple[float, float]]:
        if self.zone:
            return self.zone
        return order_polygon([tuple(p) for p in self.image_points])

    def in_zone(self, pt_norm: tuple[float, float]) -> bool:
        return point_in_polygon(pt_norm, self.measurement_zone())


def order_polygon(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    c = np.mean(pts, axis=0)
    return sorted(pts, key=lambda p: np.arctan2(p[1] - c[1], p[0] - c[0]))


def image_to_world(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)
