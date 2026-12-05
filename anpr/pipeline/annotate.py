"""Draws boxes, plates, speeds, lines and zones onto frames for the live view."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = {"car": (255, 191, 0), "motorcycle": (0, 215, 255), "bus": (180, 105, 255), "truck": (80, 200, 120)}


def _pt(p, w, h):
    return int(p[0] * w), int(p[1] * h)


def draw_config(img: np.ndarray, lines: list[dict], zones: list[dict], calib_zone=None) -> None:
    h, w = img.shape[:2]
    for z in zones:
        pts = np.array([_pt(p, w, h) for p in z["points"]], np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (90, 60, 20))
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
        cv2.polylines(img, [pts], True, (255, 170, 60), 2)
        cv2.putText(img, z.get("name") or z.get("id", "zone"), pts[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 170, 60), 2)
    for ln in lines:
        a, b = _pt(ln["p1"], w, h), _pt(ln["p2"], w, h)
        cv2.line(img, a, b, (60, 220, 255), 3)
        # arrow showing the "entry" direction (normal pointing to positive side if forward)
        mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = np.array([-dy, dx], float)
        n = n / (np.linalg.norm(n) + 1e-9) * 40
        if ln.get("entry_direction", "forward") == "backward":
            n = -n
        cv2.arrowedLine(img, (mx, my), (int(mx + n[0]), int(my + n[1])), (60, 255, 120), 2, tipLength=0.4)
        cv2.putText(img, (ln.get("name") or ln.get("id", "line")) + " (entry ->)", (a[0], a[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 220, 255), 2)
    if calib_zone:
        pts = np.array([_pt(p, w, h) for p in calib_zone], np.int32)
        cv2.polylines(img, [pts], True, (200, 120, 255), 1, cv2.LINE_AA)


def draw_track(img: np.ndarray, box, tid: int, category: str, plate: dict | None, speed: dict | None,
               plate_box=None) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    col = COLORS.get(category, (200, 200, 200))
    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
    label = f"#{tid} {category}"
    if speed:
        if speed.get("speed_kmh") is not None:
            label += f" {speed['speed_kmh']:.0f} km/h" + ("" if speed.get("reliable") else "?")
        else:
            label += " speed: uncalibrated"
    _tag(img, label, (x1, y1 - 4), col)
    if plate_box is not None:
        px1, py1, px2, py2 = plate_box
        cv2.rectangle(img, (px1, py1), (px2, py2), (0, 255, 255), 2)
    if plate and plate.get("text"):
        txt = plate["text"] + (" ?" if plate.get("needs_review") else "")
        _tag(img, txt, (x1, y2 + 22), (0, 200, 255) if plate.get("needs_review") else (0, 230, 120), scale=0.75)


def _tag(img, text, org, col, scale=0.55):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = max(0, org[0]), max(th + 4, org[1])
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + 4), (20, 20, 20), -1)
    cv2.putText(img, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def draw_hud(img: np.ndarray, text: str) -> None:
    _tag(img, text, (8, 24), (230, 230, 230), 0.6)
