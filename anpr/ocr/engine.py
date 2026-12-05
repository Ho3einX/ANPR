"""OCR engine wrapper (EasyOCR; loaded lazily, once, through the model registry)."""
from __future__ import annotations

import logging
import threading

import numpy as np

from ..enhancement.enhance import to_gray

log = logging.getLogger(__name__)


class OCREngine:
    """Reads plate text from a (enhanced) plate crop.

    Returns a list of (text, confidence). Multi-line plates (e.g. square
    motorcycle plates) are joined top-to-bottom, left-to-right.
    """

    def __init__(self, languages: list[str], gpu: bool, allowlist: str | None, model_dir: str | None = None):
        import easyocr  # heavy import, deferred

        self.allowlist = allowlist
        self.reader = easyocr.Reader(languages, gpu=gpu, model_storage_directory=model_dir,
                                     verbose=False)
        self._lock = threading.Lock()
        log.info("EasyOCR ready (languages=%s gpu=%s)", languages, gpu)

    def read(self, img: np.ndarray) -> tuple[str, float]:
        if img is None or img.size == 0:
            return "", 0.0
        gray = to_gray(img)
        h0, w0 = gray.shape[:2]
        if w0 / max(h0, 1) >= 2.6:
            # single-line plate: it is already localised, so skip CRAFT text detection
            with self._lock:
                res = self.reader.recognize(gray, allowlist=self.allowlist, detail=1, decoder="greedy")
            text = "".join(r[1] for r in res if r[1].strip())
            if res and text:
                conf = float(np.mean([r[2] for r in res if r[1].strip()]))
                if conf >= 0.3:
                    return text, conf
        with self._lock:
            res = self.reader.readtext(gray, allowlist=self.allowlist, detail=1,
                                       paragraph=False, decoder="greedy")
        if not res:
            return "", 0.0
        h = img.shape[0]
        # drop tiny fragments (bolts, borders) relative to the plate height
        items = []
        for box, text, conf in res:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            bh = max(ys) - min(ys)
            if bh < 0.25 * h or not text.strip():
                continue
            items.append((min(ys), min(xs), bh, text, float(conf)))
        if not items:
            return "", 0.0
        # group into lines
        items.sort(key=lambda t: t[0])
        lines: list[list] = []
        for it in items:
            if lines and abs(it[0] - lines[-1][0][0]) < 0.5 * it[2]:
                lines[-1].append(it)
            else:
                lines.append([it])
        text, confs, lens = "", [], []
        for ln in lines:
            for it in sorted(ln, key=lambda t: t[1]):
                text += it[3]
                confs.append(it[4])
                lens.append(len(it[3]))
        conf = float(np.average(confs, weights=np.maximum(lens, 1)))
        return text, conf
