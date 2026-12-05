"""Dual-camera average speed: match plates between two cameras a known distance apart."""
from __future__ import annotations

from ..db.database import Database
from .estimator import SpeedResult, dual_camera_speed


class DualCameraMatcher:
    def __init__(self, db: Database):
        self.db = db

    def on_detection(self, camera_id: int, plate: str, pass_ts: float, plate_conf: float,
                     session: str | None = None, track_id: int | None = None) -> list[tuple[dict, SpeedResult]]:
        """Called when a track with a valid plate is finalised. Returns stored measurements."""
        out = []
        pairs = self.db.query("SELECT * FROM camera_pairs WHERE camera_a=? OR camera_b=?", (camera_id, camera_id))
        for pair in pairs:
            other = pair["camera_b"] if pair["camera_a"] == camera_id else pair["camera_a"]
            prev = self.db.one(
                "SELECT * FROM detections WHERE camera_id=? AND plate=? AND needs_review=0 AND pass_ts IS NOT NULL "
                "AND pass_ts < ? AND pass_ts >= ? ORDER BY pass_ts DESC LIMIT 1",
                (other, plate, pass_ts, pass_ts - pair["max_travel_s"]))
            if prev is None:
                continue
            res = dual_camera_speed(pair["distance_m"], prev["pass_ts"], pass_ts,
                                    prev["plate_confidence"] or 0.0, plate_conf, pair["max_travel_s"])
            if res is None:
                continue
            row = {"camera_id": other, "camera_b_id": camera_id, "track_id": track_id, "session": session,
                   "plate": plate, "ts": pass_ts, "speed_kmh": res.speed_kmh, "pixel_speed": None,
                   "method": "dual", "confidence": res.confidence, "reliable": int(res.reliable)}
            row["id"] = self.db.insert("speeds", row)
            out.append((row, res))
        return out
