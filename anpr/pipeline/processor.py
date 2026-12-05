"""Per-camera frame processor: detection -> tracking -> plates -> OCR -> events -> speed.

One ``CameraProcessor`` exists per running camera; the heavy models it uses
come from the shared ``ModelRegistry`` singleton.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..config import Settings
from ..db.database import Database
from ..detection.vehicle import VEHICLE_CLASSES
from ..enhancement.enhance import enhance_frame_for_detection, enhance_plate, sharpness
from ..events.entry_exit import EntryExitDetector
from ..events.records import RecordKeeper
from ..ocr.validation import PlateValidator
from ..ocr.voting import vote
from ..speed.calibration import Calibration
from ..speed.dual import DualCameraMatcher
from ..speed.estimator import SingleCameraSpeed
from ..tracking.track_state import TrackState
from ..tracking.tracker import Tracker
from . import annotate

log = logging.getLogger(__name__)

MAX_OCR_PER_FRAME = 3


class CameraProcessor:
    def __init__(self, camera: dict, settings: Settings, db: Database, models,
                 emit: Callable[[dict], None] | None = None, processing_fps: float | None = None):
        self.cam = camera
        self.cam_id = camera["id"]
        self.s = settings
        self.db = db
        self.models = models
        self.emit = emit or (lambda e: None)
        self.session = uuid.uuid4().hex[:10]
        fps = processing_fps or camera.get("processing_fps") or settings.processing_fps
        self.tracker = Tracker(fps=fps, lost_seconds=settings.track_lost_seconds)
        self.records = RecordKeeper(db)
        self.dual = DualCameraMatcher(db)
        self.validator = PlateValidator(settings.plate_patterns)
        self.reload_config(camera)
        self.tracks: dict[int, TrackState] = {}
        self.stats = {"frames": 0, "vehicles": 0, "plates_read": 0, "events": 0, "proc_ms": 0.0}
        self.frame_size = (0, 0)

    def reload_config(self, camera: dict) -> None:
        self.cam = camera
        self.lines = camera.get("lines") or []
        self.zones = camera.get("zones") or []
        old = getattr(self, "entry_exit", None)
        self.entry_exit = EntryExitDetector(self.lines, self.zones)
        if old is not None:  # keep track memory so a config edit does not re-trigger events
            self.entry_exit.mem = old.mem
        try:
            self.calibration = Calibration.from_dict(camera.get("calibration"))
        except ValueError as e:
            log.warning("Camera %s calibration invalid: %s", self.cam_id, e)
            self.calibration = None
        self.speed = SingleCameraSpeed(self.calibration, self.s.min_speed_track_seconds)

    # ------------------------------------------------------------------ main step
    def process(self, frame: np.ndarray, ts: float, annotate_out: bool = True) -> np.ndarray | None:
        t0 = time.perf_counter()
        if frame.shape[1] > self.s.max_frame_width:
            sc = self.s.max_frame_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        self.frame_size = (w, h)
        det_frame = enhance_frame_for_detection(frame)
        dets = self.models.vehicle_detector().detect(det_frame)
        tracks = self.tracker.update(dets, det_frame)
        self.stats["frames"] += 1

        active: list[TrackState] = []
        for x1, y1, x2, y2, tid, conf, cls in tracks:
            tid = int(tid)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
            st = self.tracks.get(tid)
            if st is None:
                st = self.tracks[tid] = TrackState(tid, ts, ts)
                self.stats["vehicles"] += 1
            st.update(ts, (x1, y1, x2, y2), float(conf), int(cls))
            active.append(st)
            area = (x2 - x1) * (y2 - y1)
            if area > st.best_vehicle_area and area > 0:
                st.best_vehicle_area = area
                st.best_vehicle = frame[int(y1):int(y2), int(x1):int(x2)].copy()
            if self.calibration is not None or st.hits % 3 == 0:
                st.live_speed = self._speed_for(st)
            # entry / exit
            foot = ((x1 + x2) / 2.0 / w, y2 / h)
            for ev in self.entry_exit.update(tid, foot, ts):
                self._on_crossing(st, ev)

        self._plates(frame, active)
        self._finalize_lost(ts)
        self.entry_exit.gc(ts)
        self.stats["proc_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if not annotate_out:
            return None
        return self._draw(frame, active)

    # ------------------------------------------------------------------ plates
    def _plates(self, frame: np.ndarray, active: list[TrackState]) -> None:
        h, w = frame.shape[:2]
        want = [st for st in active if len(st.ocr_reads) < self.s.ocr_reads_per_track
                and (st.box[2] - st.box[0]) >= 60]
        if not want:
            return
        crops, offs = [], []
        for st in want:
            x1, y1, x2, y2 = (int(v) for v in st.box)
            crops.append(frame[y1:y2, x1:x2])
            offs.append((x1, y1))
        results = self.models.plate_detector().detect_many(crops)
        ocr_queue = []
        for st, (ox, oy), boxes, vcrop in zip(want, offs, results, crops):
            st.plate_box = None
            if not boxes:
                continue
            bx1, by1, bx2, by2, pconf = boxes[0]
            pw, ph = bx2 - bx1, by2 - by1
            if pw <= 0 or ph <= 0 or not (1.1 <= pw / ph <= 7.0):
                continue  # not plate-shaped
            # small padding so OCR sees the whole plate border
            px, py = int(pw * 0.02), int(ph * 0.10)
            X1, Y1 = max(0, ox + bx1 - px), max(0, oy + by1 - py)
            X2, Y2 = min(w, ox + bx2 + px), min(h, oy + by2 + py)
            crop = frame[Y1:Y2, X1:X2].copy()
            if crop.size == 0:
                continue
            st.plate_box = (X1, Y1, X2, Y2)
            q = st.plates.offer(crop, pconf, {"ts": st.last_ts, "vehicle": vcrop.copy()})
            if (X2 - X1) < self.s.min_plate_width_px or sharpness(crop) < self.s.ocr_min_sharpness:
                continue
            # OCR only crops that are better than anything read so far for this track
            # (vehicles approaching the camera get larger and sharper)
            if q > st.last_ocr_quality * 1.05:
                ocr_queue.append((q, st, crop))
        ocr_queue.sort(key=lambda t: t[0], reverse=True)
        for q, st, crop in ocr_queue[:MAX_OCR_PER_FRAME]:
            self._ocr(st, crop, q)

    def _ocr(self, st: TrackState, crop: np.ndarray, q: float) -> None:
        ocr = self.models.ocr()
        enhanced, _ = enhance_plate(crop, self.s.ocr_min_sharpness)
        text, conf = ocr.read(enhanced)
        if conf < 0.5:  # enhancement can hurt clean crops: also read the original
            t2, c2 = ocr.read(crop)
            if t2:
                st.ocr_reads.append((t2, c2, q))
        if text:
            st.ocr_reads.append((text, conf, q))
        st.last_ocr_quality = q
        st.frames_since_ocr = 0
        st.provisional = self._vote(st)

    def _vote(self, st: TrackState) -> dict | None:
        qmax = max((r[2] for r in st.ocr_reads), default=1.0) or 1.0
        reads = [(t, c, q / qmax) for t, c, q in st.ocr_reads]  # sharper/larger crops weigh more
        r = vote(reads, self.validator, self.s.vote_min_agreement, self.s.ocr_min_confidence,
                 self.s.require_format_match)
        return r.__dict__.copy() if r else None

    # ------------------------------------------------------------------ events
    def _on_crossing(self, st: TrackState, ev) -> None:
        category = VEHICLE_CLASSES.get(st.coco_class, "vehicle")
        st.crossing_ts = st.crossing_ts or ev.ts
        images = {}
        if st.best_vehicle is not None:
            images["vehicle_image"] = self._save(st.best_vehicle, st.track_id, "vehicle")
        row = self.records.on_crossing(self.cam_id, self.session, st.track_id, ev.type, ev.direction,
                                       ev.source_id, ev.ts, category, st.provisional, images)
        st.events.append(ev.type)
        self.stats["events"] += 1
        self.emit({"type": "event", "camera_id": self.cam_id, "camera_name": self.cam.get("name"),
                   "event": row, "plate_provisional": (st.provisional or {}).get("text"),
                   "plate_needs_review": bool((st.provisional or {}).get("needs_review", True)),
                   "vehicle_image": images.get("vehicle_image")})

    def _speed_for(self, st: TrackState) -> dict | None:
        w, h = self.frame_size
        r = self.speed.estimate(list(st.ground), w, h)
        return r.to_dict() if r else None

    def _finalize_lost(self, now: float, force: bool = False) -> None:
        for tid in list(self.tracks):
            st = self.tracks[tid]
            if force or now - st.last_ts > self.s.track_lost_seconds:
                try:
                    self._finalize(st)
                except Exception:
                    log.exception("Finalising track %s failed", tid)
                del self.tracks[tid]
                self.entry_exit.forget(tid)

    def finalize_all(self) -> None:
        self._finalize_lost(0, force=True)

    def _finalize(self, st: TrackState) -> None:
        if st.hits < 3:  # spurious detections
            return
        category = VEHICLE_CLASSES.get(st.coco_class, "vehicle")
        plate = self._vote(st)
        images: dict[str, str] = {}
        best = st.plates.best()
        if best is not None:
            _, crop, meta = best
            images["plate_image"] = self._save(crop, st.track_id, "plate")
            enhanced, _ = enhance_plate(crop, self.s.ocr_min_sharpness)
            images["plate_image_enhanced"] = self._save(enhanced, st.track_id, "plate_enh")
            if meta.get("vehicle") is not None and meta["vehicle"].size:
                images["vehicle_image"] = self._save(meta["vehicle"], st.track_id, "vehicle")
        if "vehicle_image" not in images and st.best_vehicle is not None:
            images["vehicle_image"] = self._save(st.best_vehicle, st.track_id, "vehicle")
        pass_ts = st.crossing_ts or (st.first_ts + st.last_ts) / 2.0
        det = {
            "camera_id": self.cam_id, "track_id": st.track_id, "session": self.session, "category": category,
            "first_seen": st.first_ts, "last_seen": st.last_ts, "pass_ts": pass_ts,
            "plate": plate["text"] if plate else None, "plate_raw": plate["raw_text"] if plate else None,
            "plate_confidence": plate["confidence"] if plate else None,
            "plate_pattern": plate["pattern"] if plate else None,
            "needs_review": int(plate["needs_review"]) if plate else 1,
            "review_reasons": ",".join(plate["reasons"]) if plate else "no_plate_read",
            "ocr_reads": json.dumps([[t, round(c, 3), round(q, 2)] for t, c, q in st.ocr_reads]),
            "vehicle_confidence": round(max(st.class_votes.values()) / max(st.hits, 1), 3),
            **images,
        }
        det_id = self.db.insert("detections", det)
        if plate:
            self.stats["plates_read"] += 1
        self.records.on_plate_final(self.cam_id, self.session, st.track_id, plate, category, images)

        speed = self._speed_for(st)
        if speed:
            row = {"camera_id": self.cam_id, "track_id": st.track_id, "session": self.session,
                   "plate": det["plate"], "ts": pass_ts, "speed_kmh": speed["speed_kmh"],
                   "pixel_speed": speed["pixel_speed"], "method": speed["method"],
                   "confidence": speed["confidence"], "reliable": int(speed["reliable"])}
            row["id"] = self.db.insert("speeds", row)
            if speed["method"] == "single":
                self.records.set_speed(self.cam_id, self.session, st.track_id, speed["speed_kmh"], speed["reliable"])
            self.emit({"type": "speed", "camera_id": self.cam_id, "speed": row})
        if plate and plate["valid"] and not plate["needs_review"]:
            for row, res in self.dual.on_detection(self.cam_id, plate["text"], pass_ts, plate["confidence"],
                                                   self.session, st.track_id):
                self.records.set_speed(self.cam_id, self.session, st.track_id, res.speed_kmh, res.reliable)
                self.emit({"type": "speed", "camera_id": self.cam_id, "speed": row})
        self.emit({"type": "detection", "camera_id": self.cam_id, "detection": {**det, "id": det_id,
                   "ocr_reads": st.ocr_reads}, "speed": speed})

    # ------------------------------------------------------------------ io
    def _save(self, img: np.ndarray, tid: int, kind: str) -> str:
        day = datetime.now().strftime("%Y-%m-%d")
        rel = Path(day) / f"cam{self.cam_id}_{self.session}_{tid}_{kind}.jpg"
        p = self.s.images_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return rel.as_posix()

    def _draw(self, frame: np.ndarray, active: list[TrackState]) -> np.ndarray:
        """Annotate a downscaled copy (cheaper than drawing on a 4K frame)."""
        sc = min(1.0, self.s.stream_max_width / frame.shape[1])
        img = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else frame.copy()
        calib_zone = self.calibration.measurement_zone() if self.calibration else None
        annotate.draw_config(img, self.lines, self.zones, calib_zone)
        for st in active:
            pb = tuple(int(v * sc) for v in st.plate_box) if st.plate_box else None
            annotate.draw_track(img, [v * sc for v in st.box], st.track_id,
                                VEHICLE_CLASSES.get(st.coco_class, "vehicle"), st.provisional, st.live_speed, pb)
        annotate.draw_hud(img, f"{self.cam.get('name', '')}  tracks:{len(active)}  {self.stats['proc_ms']:.0f} ms/frame")
        return img
