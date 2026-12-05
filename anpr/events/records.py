"""Traffic records: pairs entry and exit crossings into visits.

* An entry crossing opens a record (vehicle is "currently inside").
* An exit crossing closes the most recent open record with the same plate;
  if the plate is not known yet (OCR still voting), an exit-only record is
  created and merged when the track's plate is finalised.
* Duplicates caused by tracker ID switches are merged by plate within
  ``dedup_window_s`` on the same camera.
"""
from __future__ import annotations

import logging

from ..db.database import Database

log = logging.getLogger(__name__)


class RecordKeeper:
    def __init__(self, db: Database, dedup_window_s: float = 60.0):
        self.db = db
        self.window = dedup_window_s

    # ------------------------------------------------------------------
    def on_crossing(self, camera_id: int, session: str, track_id: int, etype: str, direction: str,
                    line_id: str, ts: float, category: str | None, plate: dict | None,
                    images: dict | None) -> dict:
        """Store the event and update/create the traffic record. Returns the event row dict."""
        plate_text = plate["text"] if plate and plate.get("valid") else None
        record_id = None
        if etype == "entry":
            dup = None
            if plate_text:
                dup = self.db.one("SELECT * FROM records WHERE plate=? AND camera_id=? AND exit_ts IS NULL "
                                  "AND entry_ts >= ?", (plate_text, camera_id, ts - self.window))
            if dup:
                # same vehicle re-identified (tracker ID switch): not a new entry, nothing stored
                log.info("Duplicate entry for %s ignored (record %s)", plate_text, dup["id"])
                return {"camera_id": camera_id, "track_id": track_id, "session": session, "type": etype,
                        "direction": direction, "line_id": line_id, "ts": ts, "plate": plate_text,
                        "category": category, "record_id": dup["id"], "duplicate": True}
            else:
                record_id = self.db.insert("records", {
                    "plate": plate_text, "plate_confidence": plate.get("confidence") if plate else None,
                    "needs_review": int(plate["needs_review"]) if plate else 1, "category": category,
                    "camera_id": camera_id, "track_id": track_id, "session": session, "direction": direction,
                    "entry_ts": ts, "confidence": plate.get("confidence") if plate else None,
                    **self._img(images)})
        else:
            open_rec = self.db.open_record_for_plate(plate_text) if plate_text else None
            if open_rec is None:
                # same track entered earlier (e.g. crossed the entry line then the exit zone)
                open_rec = self.db.one("SELECT * FROM records WHERE camera_id=? AND session=? AND track_id=? "
                                       "AND exit_ts IS NULL", (camera_id, session, track_id))
            if open_rec is not None:
                record_id = open_rec["id"]
                self.db.update("records", record_id, {"exit_ts": ts, "exit_camera_id": camera_id,
                                                      "exit_track_id": track_id, "exit_session": session})
            else:
                record_id = self.db.insert("records", {
                    "plate": plate_text, "plate_confidence": plate.get("confidence") if plate else None,
                    "needs_review": int(plate["needs_review"]) if plate else 1, "category": category,
                    "exit_camera_id": camera_id, "exit_track_id": track_id, "exit_session": session,
                    "direction": direction, "exit_ts": ts, "confidence": plate.get("confidence") if plate else None,
                    **self._img(images)})
        ev = {"camera_id": camera_id, "track_id": track_id, "session": session, "type": etype,
              "direction": direction, "line_id": line_id, "ts": ts, "plate": plate_text,
              "category": category, "record_id": record_id}
        ev["id"] = self.db.insert("events", ev)
        return ev

    # ------------------------------------------------------------------
    def on_plate_final(self, camera_id: int, session: str, track_id: int, plate: dict | None,
                       category: str | None, images: dict | None) -> None:
        """Attach the final plate/images to the records and events of a track, then merge."""
        text = plate["text"] if plate and plate.get("valid") else (plate["text"] if plate else None)
        upd = {"category": category, **self._img(images)}
        if plate:
            upd.update({"plate": text, "plate_confidence": plate["confidence"],
                        "confidence": plate["confidence"], "needs_review": int(plate["needs_review"])})
        for kind in ("entry", "exit"):
            rec = self.db.record_for_track(camera_id, session, track_id, kind)
            if rec is None:
                continue
            data = dict(upd)
            if kind == "exit" and rec.get("entry_ts") is not None:
                # record opened by another track: keep its entry images / plate unless missing
                data = {k: v for k, v in data.items() if rec.get(k) in (None, "")}
            self.db.update("records", rec["id"], {k: v for k, v in data.items() if v is not None})
        if text:
            self.db.execute("UPDATE events SET plate=?, category=COALESCE(category, ?) "
                            "WHERE camera_id=? AND session=? AND track_id=?",
                            (text, category, camera_id, session, track_id))
        if plate and plate.get("valid"):
            self._merge(camera_id, session, track_id, text)

    def _merge(self, camera_id, session, track_id, plate_text):
        # 1) exit-only record of this track -> close the matching open entry record
        ex = self.db.one("SELECT * FROM records WHERE exit_camera_id=? AND exit_session=? AND exit_track_id=? "
                         "AND entry_ts IS NULL", (camera_id, session, track_id))
        if ex:
            open_rec = self.db.open_record_for_plate(plate_text, exclude_id=ex["id"])
            if open_rec and open_rec["entry_ts"] <= ex["exit_ts"]:
                self.db.update("records", open_rec["id"], {
                    "exit_ts": ex["exit_ts"], "exit_camera_id": camera_id,
                    "exit_track_id": track_id, "exit_session": session})
                self.db.execute("UPDATE events SET record_id=? WHERE record_id=?", (open_rec["id"], ex["id"]))
                self.db.execute("DELETE FROM records WHERE id=?", (ex["id"],))
        # 2) duplicate entry (tracker ID switch) on the same camera within the window
        en = self.db.record_for_track(camera_id, session, track_id, "entry")
        if en and en["entry_ts"] is not None:
            older = self.db.one("SELECT * FROM records WHERE plate=? AND camera_id=? AND id<>? AND exit_ts IS NULL "
                                "AND entry_ts IS NOT NULL AND entry_ts BETWEEN ? AND ? ORDER BY entry_ts LIMIT 1",
                                (plate_text, camera_id, en["id"], en["entry_ts"] - self.window, en["entry_ts"]))
            if older:
                self.db.execute("UPDATE events SET record_id=? WHERE record_id=?", (older["id"], en["id"]))
                if en["exit_ts"] is not None:
                    self.db.update("records", older["id"], {"exit_ts": en["exit_ts"],
                                                            "exit_camera_id": en["exit_camera_id"],
                                                            "exit_track_id": en["exit_track_id"],
                                                            "exit_session": en["exit_session"]})
                self.db.execute("DELETE FROM records WHERE id=?", (en["id"],))
                # the duplicate entry event should not count twice in statistics
                self.db.execute("DELETE FROM events WHERE camera_id=? AND session=? AND track_id=? AND type='entry'",
                                (camera_id, session, track_id))

    def set_speed(self, camera_id: int, session: str, track_id: int, speed_kmh: float | None, reliable: bool):
        for kind in ("entry", "exit"):
            rec = self.db.record_for_track(camera_id, session, track_id, kind)
            if rec:
                self.db.update("records", rec["id"], {"speed_kmh": speed_kmh, "speed_reliable": int(reliable)})

    @staticmethod
    def _img(images: dict | None) -> dict:
        if not images:
            return {}
        return {k: images.get(k) for k in ("vehicle_image", "plate_image", "plate_image_enhanced") if images.get(k)}
