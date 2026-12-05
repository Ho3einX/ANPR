"""Video sources: USB/laptop webcams, RTSP/HTTP IP cameras and video files."""
from __future__ import annotations

import logging
import os
import platform
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray
    ts: float  # epoch seconds (files: start time + media position, so speeds use media time)
    index: int
    pos_s: float | None = None  # media position for files


def open_capture(source_type: str, source: str) -> cv2.VideoCapture:
    if source_type == "webcam":
        idx = int(source)
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # faster open, fewer MSMF issues
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    if source_type in ("rtsp", "http"):
        # TCP is far more reliable than UDP for RTSP over Wi-Fi / the internet
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    if source_type == "file":
        return cv2.VideoCapture(source)
    raise ValueError(f"unknown source type {source_type!r}")


class VideoSource:
    """Wraps cv2.VideoCapture with reconnect (live) and loop (file) handling."""

    def __init__(self, source_type: str, source: str, loop: bool = False, reconnect_delay: float = 3.0):
        self.source_type, self.source, self.loop = source_type, str(source), loop
        self.reconnect_delay = reconnect_delay
        self.cap: cv2.VideoCapture | None = None
        self.index = 0
        self.is_file = source_type == "file"
        self.fps = 0.0
        self.width = self.height = 0
        self.frame_count = 0
        self._t0 = time.time()
        self.ended = False

    def open(self) -> bool:
        self.release()
        self.cap = open_capture(self.source_type, self.source)
        if not self.cap.isOpened():
            log.warning("Could not open %s source %s", self.source_type, self.source)
            return False
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (0 < self.fps < 240):
            self.fps = 25.0 if self.is_file else 0.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.is_file else 0
        self._t0 = time.time()
        self.index = 0
        return True

    @property
    def opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def grab_skip(self, n: int) -> None:
        """Discard n frames cheaply (no decode to BGR for most backends)."""
        for _ in range(n):
            if self.cap is None or not self.cap.grab():
                return
            self.index += 1

    def grab(self) -> bool:
        """Advance one frame without converting it (cheap); pair with retrieve()."""
        if self.cap is None:
            return False
        if self.cap.grab():
            self.index += 1
            return True
        if self.is_file and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._t0 = time.time()
            self.index = 0
            if self.cap.grab():
                self.index += 1
                return True
            return False
        if self.is_file:
            self.ended = True
        return False

    def retrieve(self) -> Frame | None:
        """Decode/convert the frame last grabbed."""
        if self.cap is None:
            return None
        ok, img = self.cap.retrieve()
        if not ok or img is None:
            return None
        if self.is_file:
            pos = (self.index - 1) / self.fps
            return Frame(img, self._t0 + pos, self.index, pos)
        return Frame(img, time.time(), self.index)

    def read(self) -> Frame | None:
        if self.cap is None:
            return None
        ok, img = self.cap.read()
        if not ok or img is None:
            if self.is_file and self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._t0 = time.time()
                self.index = 0
                ok, img = self.cap.read()
                if not ok:
                    return None
            else:
                if self.is_file:
                    self.ended = True
                return None
        self.index += 1
        if self.is_file:
            pos = (self.index - 1) / self.fps
            return Frame(img, self._t0 + pos, self.index, pos)
        return Frame(img, time.time(), self.index)

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def probe_webcams(max_index: int = 5) -> list[dict]:
    """List webcam indices that open and deliver a frame."""
    found = []
    for i in range(max_index):
        cap = open_capture("webcam", str(i))
        try:
            if cap.isOpened():
                ok, img = cap.read()
                if ok and img is not None:
                    found.append({"index": i, "width": img.shape[1], "height": img.shape[0]})
        finally:
            cap.release()
    return found


def snapshot(source_type: str, source: str, timeout_s: float = 8.0) -> np.ndarray | None:
    cap = open_capture(source_type, source)
    try:
        if not cap.isOpened():
            return None
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            ok, img = cap.read()
            if ok and img is not None:
                return img
        return None
    finally:
        cap.release()
