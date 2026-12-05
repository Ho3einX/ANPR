"""Camera workers: one capture thread + one processing thread per running camera,
connected by a small bounded queue so memory never grows with backlog.

Live sources (webcam/RTSP/HTTP, or files in "realtime" mode) keep only the
newest frames: older frames are dropped when processing falls behind. Files
in analysis mode are processed deterministically (every k-th frame of media
time, k from processing FPS and frame skip) and the capture thread waits for
the processor instead of dropping.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import cv2
import numpy as np

from ..config import Settings
from ..db.database import Database
from ..pipeline.processor import CameraProcessor
from .sources import Frame, VideoSource

log = logging.getLogger(__name__)


class CameraWorker:
    def __init__(self, camera: dict, settings: Settings, db: Database, models,
                 emit: Callable[[dict], None]):
        self.cam = camera
        self.id = camera["id"]
        self.s = settings
        self.db = db
        self.models = models
        self.emit = emit
        self.fps = float(camera.get("processing_fps") or settings.processing_fps)
        self.skip = int(camera.get("frame_skip") if camera.get("frame_skip") is not None else settings.frame_skip)
        self.source = VideoSource(camera["source_type"], camera["source"], loop=bool(camera.get("loop")))
        self.live = camera["source_type"] != "file" or bool(camera.get("realtime"))
        self.q: queue.Queue[Frame | None] = queue.Queue(maxsize=max(1, settings.queue_size))
        self._stop = threading.Event()
        self.processing = threading.Event()  # start/stop analysis while staying connected
        self.processor: CameraProcessor | None = None
        self.state = "disconnected"
        self.error: str | None = None
        self.latest_jpeg: bytes | None = None
        self.latest_raw: np.ndarray | None = None
        self.frame_seq = 0
        self.in_fps = 0.0
        self.proc_fps = 0.0
        self.dropped = 0
        self.progress: float | None = None
        self._threads: list[threading.Thread] = []
        self._jpeg_cond = threading.Condition()

    # ------------------------------------------------------------ control
    def connect(self) -> None:
        if self._threads and any(t.is_alive() for t in self._threads):
            return
        self._stop.clear()
        self.state = "connecting"
        self._threads = [threading.Thread(target=self._capture_loop, name=f"cap-{self.id}", daemon=True),
                         threading.Thread(target=self._process_loop, name=f"proc-{self.id}", daemon=True)]
        for t in self._threads:
            t.start()

    def start(self) -> None:
        self.connect()
        self.processing.set()

    def stop(self) -> None:
        """Stop analysis (stream stays connected)."""
        self.processing.clear()
        if self.processor is not None:
            self.processor.finalize_all()

    def disconnect(self, wait: bool = True) -> None:
        self.processing.clear()
        self._stop.set()
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        if wait:
            for t in self._threads:
                t.join(timeout=10)
        self._threads = []
        self.source.release()
        if self.processor is not None:
            self.processor.finalize_all()
            self.processor = None
        self.state = "disconnected"

    def reload(self, camera: dict) -> None:
        self.cam = camera
        if self.processor is not None:
            self.processor.reload_config(camera)

    def wait_finished(self, timeout: float | None = None) -> bool:
        """For file sources: block until the file has been fully processed."""
        t0 = time.time()
        while any(t.is_alive() for t in self._threads):
            if timeout is not None and time.time() - t0 > timeout:
                return False
            time.sleep(0.2)
        return True

    # ------------------------------------------------------------ loops
    def _capture_loop(self) -> None:
        attempts = 0
        while not self._stop.is_set():
            if not self.source.opened:
                if not self.source.open():
                    attempts += 1
                    self.state = "error"
                    self.error = f"cannot open {self.cam['source_type']} source"
                    if self.source.is_file:
                        self._stop.set()
                        break
                    self._stop.wait(min(30, 2 * attempts))
                    continue
                attempts = 0
                self.state = "connected"
                self.error = None
            src_fps = self.source.fps or 25.0
            if self.live:
                # grab every frame (keeps the stream drained / latency low) but only
                # convert the frames we actually preview or analyse
                if not self.source.grab():
                    if self.source.is_file and self.source.ended:
                        break
                    self.state = "reconnecting"
                    self.source.release()
                    continue
                if self.source.is_file:  # realtime pacing for files
                    time.sleep(1.0 / src_fps)
                self._count_in()
                now = time.time()
                if not self.processing.is_set():
                    # connected, not analysing: plain preview at <= 10 fps
                    if now - getattr(self, "_last_prev", 0) >= 0.1:
                        fr = self.source.retrieve()
                        if fr is not None:
                            self._last_prev = now
                            self.latest_raw = fr.image
                            self._publish(fr.image)
                    continue
                # throttle to processing fps: only enqueue frames at the target interval
                if now - getattr(self, "_last_enq", 0) < 1.0 / self.fps:
                    continue
                fr = self.source.retrieve()
                if fr is None:
                    continue
                self._last_enq = now
                self.latest_raw = fr.image
                if self.skip:
                    self.source.grab_skip(self.skip)
                self._put_latest(fr)
            else:
                step = max(1, int(round(src_fps / self.fps))) + self.skip
                if not self.processing.is_set():
                    # connected but not analysing: show a paused preview of the file
                    fr = self.source.read() if self.latest_raw is None else None
                    if fr is not None:
                        self.latest_raw = fr.image
                        self._publish(fr.image)
                    self._stop.wait(0.2)
                    continue
                fr = self.source.read()
                if fr is None:
                    break
                self._count_in()
                self.latest_raw = fr.image
                if self.source.frame_count:
                    self.progress = round(min(1.0, fr.index / self.source.frame_count), 4)
                while not self._stop.is_set():
                    try:
                        self.q.put(fr, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                self.source.grab_skip(step - 1)
        # end of stream / stop
        # end of stream / stop: tell the processor (it marks the camera "finished"
        # only after the last frame and all open tracks have been processed)
        while True:
            try:
                self.q.put(None, timeout=0.5)
                break
            except queue.Full:
                if self._stop.is_set():
                    break

    def _put_latest(self, fr: Frame) -> None:
        while True:
            try:
                self.q.put_nowait(fr)
                return
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def _process_loop(self) -> None:
        t_last, n = time.time(), 0
        while True:
            try:
                fr = self.q.get(timeout=0.5)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if fr is None:
                break
            if not self.processing.is_set():
                self._publish(fr.image)
                continue
            if self.processor is None:
                self.processor = CameraProcessor(self.cam, self.s, self.db, self.models, self.emit, self.fps)
            try:
                img = self.processor.process(fr.image, fr.ts)
                self._publish(img)
            except Exception as e:
                log.exception("camera %s processing error", self.id)
                self.error = str(e)
            n += 1
            if time.time() - t_last >= 2:
                self.proc_fps = round(n / (time.time() - t_last), 2)
                t_last, n = time.time(), 0
                self.emit({"type": "camera_status", "camera": self.status()})
        if self.processor is not None:
            self.processor.finalize_all()
        if self.source.is_file and self.source.ended:
            self.state = "finished"
            self.processing.clear()
            self.emit({"type": "camera_status", "camera": self.status()})

    def _count_in(self) -> None:
        now = time.time()
        if not hasattr(self, "_in_t"):
            self._in_t, self._in_n = now, 0
        self._in_n += 1
        if now - self._in_t >= 2:
            self.in_fps = round(self._in_n / (now - self._in_t), 2)
            self._in_t, self._in_n = now, 0

    def _publish(self, img: np.ndarray) -> None:
        if img is None:
            return
        mw = self.s.stream_max_width
        if img.shape[1] > mw:
            sc = mw / img.shape[1]
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.s.stream_jpeg_quality])
        if ok:
            with self._jpeg_cond:
                self.latest_jpeg = buf.tobytes()
                self.frame_seq += 1
                self._jpeg_cond.notify_all()

    def wait_jpeg(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._jpeg_cond:
            if self.frame_seq == last_seq:
                self._jpeg_cond.wait(timeout)
            return self.frame_seq, self.latest_jpeg

    def status(self) -> dict:
        p = self.processor
        return {"id": self.id, "name": self.cam.get("name"), "state": self.state,
                "processing": self.processing.is_set(), "error": self.error, "input_fps": self.in_fps,
                "processing_fps": self.proc_fps, "target_fps": self.fps, "frame_skip": self.skip,
                "dropped_frames": self.dropped, "progress": self.progress,
                "resolution": [self.source.width, self.source.height],
                "stats": p.stats if p else None, "session": p.session if p else None,
                "live_tracks": len(p.tracks) if p else 0}


class CameraManager:
    def __init__(self, settings: Settings, db: Database, models, emit: Callable[[dict], None]):
        self.s, self.db, self.models, self.emit = settings, db, models, emit
        self.workers: dict[int, CameraWorker] = {}
        self._lock = threading.Lock()

    def _worker(self, cam_id: int, create: bool = True) -> CameraWorker | None:
        with self._lock:
            w = self.workers.get(cam_id)
            if w is None and create:
                cam = self.db.get_camera(cam_id)
                if cam is None:
                    raise KeyError(cam_id)
                active = [x for x in self.workers.values() if x.state not in ("disconnected", "finished", "error")]
                if len(active) >= self.s.max_cameras:
                    raise RuntimeError(f"maximum of {self.s.max_cameras} running cameras reached")
                w = self.workers[cam_id] = CameraWorker(cam, self.s, self.db, self.models, self.emit)
            return w

    def connect(self, cam_id: int) -> dict:
        w = self._worker(cam_id)
        if w.state in ("finished", "error"):
            self.remove_worker(cam_id)
            w = self._worker(cam_id)
        w.connect()
        return w.status()

    def start(self, cam_id: int) -> dict:
        w = self._worker(cam_id)
        if w.state in ("finished", "error"):
            self.remove_worker(cam_id)
            w = self._worker(cam_id)
        w.start()
        return w.status()

    def stop(self, cam_id: int) -> dict:
        w = self._worker(cam_id, create=False)
        if w:
            w.stop()
            return w.status()
        return {"id": cam_id, "state": "disconnected", "processing": False}

    def disconnect(self, cam_id: int) -> dict:
        self.remove_worker(cam_id)
        return {"id": cam_id, "state": "disconnected", "processing": False}

    def remove_worker(self, cam_id: int) -> None:
        with self._lock:
            w = self.workers.pop(cam_id, None)
        if w:
            w.disconnect()

    def reload(self, cam_id: int) -> None:
        w = self.workers.get(cam_id)
        cam = self.db.get_camera(cam_id)
        if w and cam:
            w.reload(cam)

    def get(self, cam_id: int) -> CameraWorker | None:
        return self.workers.get(cam_id)

    def status(self) -> list[dict]:
        return [w.status() for w in list(self.workers.values())]

    def shutdown(self) -> None:
        for cid in list(self.workers):
            self.remove_worker(cid)
