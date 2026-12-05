"""Multi-object tracking (ByteTrack) – one tracker instance per camera.

Uses Ultralytics' ByteTrack implementation fed directly with our detection
arrays, so the (shared, singleton) YOLO model never holds per-camera tracker
state. A simple IoU tracker is used only if Ultralytics' tracker cannot be
imported.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

log = logging.getLogger(__name__)


class _Dets:
    """Minimal Results-like view over an (N, 6) [x1,y1,x2,y2,conf,cls] array."""

    def __init__(self, arr: np.ndarray):
        self.arr = arr.reshape(-1, 6).astype(np.float32)

    @property
    def conf(self):
        return self.arr[:, 4]

    @property
    def cls(self):
        return self.arr[:, 5]

    @property
    def xyxy(self):
        return self.arr[:, :4]

    @property
    def xywh(self):
        a = self.arr
        w, h = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
        return np.stack([a[:, 0] + w / 2, a[:, 1] + h / 2, w, h], axis=1)

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, idx):
        return _Dets(self.arr[idx])


class Tracker:
    """update(dets) -> (M, 7) array: x1, y1, x2, y2, track_id, conf, cls."""

    def __init__(self, fps: float = 10.0, lost_seconds: float = 2.0, high: float = 0.3,
                 low: float = 0.1, new: float = 0.35, match: float = 0.8):
        buffer = max(5, int(round(fps * lost_seconds)))
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker

            args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=high,
                                   track_low_thresh=low, new_track_thresh=new,
                                   track_buffer=buffer, match_thresh=match, fuse_score=True)
            try:
                self._bt = BYTETracker(args)
            except TypeError:  # older ultralytics signature
                self._bt = BYTETracker(args, frame_rate=int(fps))
            self.backend = "bytetrack"
        except Exception as e:  # pragma: no cover - fallback path
            log.warning("ByteTrack unavailable (%s); using IoU tracker", e)
            self._bt = None
            self._iou = IoUTracker(max_lost=buffer)
            self.backend = "iou"

    def update(self, dets: np.ndarray, frame: np.ndarray | None = None) -> np.ndarray:
        if self._bt is None:
            return self._iou.update(dets)
        out = self._bt.update(_Dets(dets), frame)
        if out is None or len(out) == 0:
            return np.zeros((0, 7), dtype=np.float32)
        out = np.asarray(out, dtype=np.float32)
        # Use the raw detection box (column 7 = detection index) instead of the
        # Kalman-smoothed box: under perspective the box size changes non-linearly
        # and the smoothed box biases ground-point positions (and thus speed).
        if out.shape[1] >= 8 and len(dets):
            idx = out[:, 7].astype(int)
            ok = (idx >= 0) & (idx < len(dets))
            out[ok, :4] = dets.reshape(-1, 6)[idx[ok], :4]
        return out[:, :7]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


class IoUTracker:
    """Greedy IoU tracker (fallback only)."""

    def __init__(self, iou_thr: float = 0.3, max_lost: int = 20):
        self.iou_thr, self.max_lost = iou_thr, max_lost
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def update(self, dets: np.ndarray) -> np.ndarray:
        dets = dets.reshape(-1, 6)
        ids = list(self.tracks)
        tb = np.array([self.tracks[i]["box"] for i in ids]).reshape(-1, 4)
        m = iou_matrix(tb, dets[:, :4])
        assigned, used = {}, set()
        for ti, di in sorted(np.ndindex(*m.shape), key=lambda p: -m[p]) if m.size else []:
            if m[ti, di] < self.iou_thr or ti in assigned or di in used:
                continue
            assigned[ti] = di
            used.add(di)
        out = []
        for ti, tid in enumerate(ids):
            if ti in assigned:
                d = dets[assigned[ti]]
                self.tracks[tid].update(box=d[:4], lost=0)
                out.append([*d[:4], tid, d[4], d[5]])
            else:
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost:
                    del self.tracks[tid]
        for di, d in enumerate(dets):
            if di not in used:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"box": d[:4], "lost": 0}
                out.append([*d[:4], tid, d[4], d[5]])
        return np.array(out, dtype=np.float32).reshape(-1, 7)
