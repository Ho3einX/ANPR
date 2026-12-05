"""Plate image enhancement and quality scoring.

All functions are pure (numpy in, numpy out) so they are easy to unit test.
The enhancement never changes the geometry of the crop and never "draws"
characters: it only adjusts contrast/brightness/noise so OCR has a better
chance; unreadable characters stay unreadable.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: low values mean blurry (motion or focus blur)."""
    if img is None or img.size == 0:
        return 0.0
    return float(cv2.Laplacian(to_gray(img), cv2.CV_64F).var())


def is_blurry(img: np.ndarray, threshold: float = 30.0) -> bool:
    return sharpness(img) < threshold


def mean_brightness(img: np.ndarray) -> float:
    return float(to_gray(img).mean()) if img.size else 0.0


def overexposed_ratio(img: np.ndarray, level: int = 245) -> float:
    g = to_gray(img)
    return float((g >= level).mean()) if g.size else 0.0


def is_night(img: np.ndarray, threshold: float = 70.0) -> bool:
    """Heuristic night/low-light detection from mean brightness."""
    return mean_brightness(img) < threshold


def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    """gamma < 1 brightens, gamma > 1 darkens."""
    gamma = max(gamma, 0.05)
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).clip(0, 255).astype("uint8")
    return cv2.LUT(img, table)


def auto_gamma(img: np.ndarray, target: float = 0.5) -> float:
    """Gamma that maps the current mean brightness to ``target`` (0..1)."""
    m = max(mean_brightness(img) / 255.0, 1e-3)
    m = min(m, 0.999)
    return float(np.clip(np.log(target) / np.log(m), 0.3, 3.0))


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 4) -> np.ndarray:
    c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    if img.ndim == 2:
        return c.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = c.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def reduce_glare(img: np.ndarray, level: int = 240) -> np.ndarray:
    """Compress highlights (headlight glare / reflective plates).

    Saturated pixels are inpainted from their neighbourhood when the saturated
    area is small; otherwise highlights are compressed with a soft knee.
    """
    g = to_gray(img)
    mask = (g >= level).astype(np.uint8) * 255
    ratio = mask.mean() / 255.0
    if ratio == 0:
        return img
    if ratio < 0.15:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    f = img.astype(np.float32) / 255.0
    knee = 0.7
    f = np.where(f > knee, knee + (f - knee) * 0.4, f)
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def denoise(img: np.ndarray, strength: int = 5) -> np.ndarray:
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, strength, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def upscale(img: np.ndarray, min_height: int = 64) -> np.ndarray:
    h = img.shape[0]
    if h >= min_height or h == 0:
        return img
    s = min_height / h
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def unsharp(img: np.ndarray, amount: float = 0.6) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


@dataclass
class EnhanceReport:
    night: bool
    glare: bool
    blurry: bool
    sharpness: float
    brightness: float
    gamma: float


def enhance_plate(img: np.ndarray, blur_threshold: float = 30.0) -> tuple[np.ndarray, EnhanceReport]:
    """Full enhancement chain for a plate crop. Returns (enhanced_bgr, report)."""
    if img is None or img.size == 0:
        raise ValueError("empty image")
    out = upscale(img)
    night = is_night(out)
    glare = overexposed_ratio(out) > 0.02
    if glare:
        out = reduce_glare(out)
    # stronger denoise at night (sensor noise), light otherwise
    out = denoise(out, 9 if night else 4)
    # gamma only when exposure is clearly off (dark night crops or washed out)
    g = auto_gamma(out, 0.5) if (night or abs(mean_brightness(out) - 128) > 50) else 1.0
    if g != 1.0:
        out = apply_gamma(out, g)
    out = clahe(out, clip_limit=3.0 if night else 2.0)
    s = sharpness(img)
    blurry = s < blur_threshold
    if blurry:
        out = unsharp(out, 0.8)
    rep = EnhanceReport(night=night, glare=glare, blurry=blurry, sharpness=s,
                        brightness=mean_brightness(img), gamma=g)
    return out, rep


def enhance_frame_for_detection(frame: np.ndarray) -> np.ndarray:
    """Cheap whole-frame correction used only for very dark frames (night mode)."""
    if is_night(frame, 60):
        return clahe(apply_gamma(frame, auto_gamma(frame, 0.45)), 2.0, 8)
    return frame


def quality_score(img: np.ndarray, det_conf: float = 1.0) -> float:
    """Score used to pick the best plate frame for a track.

    Combines sharpness (log-scaled), size, exposure and detector confidence.
    """
    if img is None or img.size == 0:
        return 0.0
    s = np.log1p(sharpness(img))
    h, w = img.shape[:2]
    size = np.log1p(w * h) / 10.0
    b = mean_brightness(img) / 255.0
    exposure = 1.0 - abs(b - 0.5) * 1.2
    over = overexposed_ratio(img)
    return float(s * size * max(exposure, 0.1) * (1 - min(over, 0.9)) * det_conf ** 2)


class BestFrameSelector:
    """Keeps the top-k crops (by quality) seen for one track."""

    def __init__(self, k: int = 5):
        self.k = k
        self.items: list[tuple[float, np.ndarray, dict]] = []

    def offer(self, crop: np.ndarray, det_conf: float = 1.0, meta: dict | None = None) -> float:
        q = quality_score(crop, det_conf)
        self.items.append((q, crop, meta or {}))
        self.items.sort(key=lambda t: t[0], reverse=True)
        del self.items[self.k:]
        return q

    def best(self):
        return self.items[0] if self.items else None

    def __len__(self):
        return len(self.items)
