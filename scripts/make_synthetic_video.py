"""Render a synthetic traffic video: vehicle-like boxes with real rendered plate
text moving at known pixel speeds. Used by the API tests (fake detector) and as
a fallback demo clip when no real footage is available.

    python scripts/make_synthetic_video.py out.mp4 --seconds 6
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

VEHICLES = [  # plate, colour (BGR), lane x, start y, speed px/s, start time s
    ("AB12CDE", (230, 230, 230), 300, -200, 160, 0.0),
    ("XY65ZZT", (200, 120, 40), 760, -200, 220, 0.8),
    ("LM07ABC", (60, 60, 200), 520, -200, 190, 2.0),
]


def render(path: str, seconds: float = 6.0, fps: float = 20.0, size=(1280, 720)) -> list[dict]:
    w, h = size
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    truth = []
    for i in range(int(seconds * fps)):
        t = i / fps
        img = np.full((h, w, 3), 70, np.uint8)
        cv2.rectangle(img, (200, 0), (1080, h), (55, 55, 55), -1)
        for lx in (420, 640, 860):
            for y in range(-40 + int(t * 200) % 80, h, 80):
                cv2.line(img, (lx, y), (lx, y + 40), (220, 220, 220), 3)
        for plate, col, x, y0, v, ts in VEHICLES:
            if t < ts:
                continue
            y = int(y0 + (t - ts) * v)
            if y > h + 50:
                continue
            bw, bh = 200, 260
            cv2.rectangle(img, (x, y), (x + bw, y + bh), col, -1)
            px1, py1 = x + 30, y + bh - 70
            cv2.rectangle(img, (px1, py1), (px1 + 140, py1 + 36), (245, 245, 245), -1)
            cv2.putText(img, plate, (px1 + 6, py1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
            truth.append({"t": t, "plate": plate, "box": [x, y, x + bw, y + bh]})
        out.write(img)
    out.release()
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--fps", type=float, default=20)
    a = ap.parse_args()
    render(a.out, a.seconds, a.fps)
    print("wrote", a.out)
