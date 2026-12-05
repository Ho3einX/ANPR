"""SQLite storage: schema auto-init, repository helpers and backups."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source_type TEXT NOT NULL,           -- webcam | rtsp | http | file
    source TEXT NOT NULL,                -- index, url or file path
    enabled INTEGER NOT NULL DEFAULT 1,
    processing_fps REAL,
    frame_skip INTEGER,
    loop INTEGER NOT NULL DEFAULT 0,     -- files: restart at end
    realtime INTEGER NOT NULL DEFAULT 0, -- files: pace at native fps (drop frames) instead of analysing every frame
    lines TEXT NOT NULL DEFAULT '[]',     -- JSON, normalised 0..1 coordinates
    zones TEXT NOT NULL DEFAULT '[]',
    calibration TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS detections (      -- one row per finished vehicle track
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    session TEXT NOT NULL,
    category TEXT,
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    pass_ts REAL,                            -- line crossing time (or mid-track) used for dual-camera speed
    plate TEXT,
    plate_raw TEXT,
    plate_confidence REAL,
    plate_pattern TEXT,
    needs_review INTEGER NOT NULL DEFAULT 1,
    review_reasons TEXT,
    ocr_reads TEXT,
    vehicle_image TEXT,
    plate_image TEXT,
    plate_image_enhanced TEXT,
    vehicle_confidence REAL
);
CREATE INDEX IF NOT EXISTS ix_det_plate ON detections(plate);
CREATE INDEX IF NOT EXISTS ix_det_time ON detections(first_seen);
CREATE TABLE IF NOT EXISTS events (          -- individual line/zone crossings
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    session TEXT NOT NULL,
    type TEXT NOT NULL,                      -- entry | exit
    direction TEXT,
    line_id TEXT,
    ts REAL NOT NULL,
    plate TEXT,
    category TEXT,
    record_id INTEGER
);
CREATE INDEX IF NOT EXISTS ix_ev_time ON events(ts);
CREATE TABLE IF NOT EXISTS records (         -- traffic records (one visit: entry and/or exit)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plate TEXT,
    plate_confidence REAL,
    needs_review INTEGER NOT NULL DEFAULT 1,
    category TEXT,
    camera_id INTEGER,
    exit_camera_id INTEGER,
    track_id INTEGER,
    exit_track_id INTEGER,
    session TEXT,
    exit_session TEXT,
    direction TEXT,
    entry_ts REAL,
    exit_ts REAL,
    vehicle_image TEXT,
    plate_image TEXT,
    plate_image_enhanced TEXT,
    confidence REAL,
    speed_kmh REAL,
    speed_reliable INTEGER
);
CREATE INDEX IF NOT EXISTS ix_rec_plate ON records(plate);
CREATE INDEX IF NOT EXISTS ix_rec_entry ON records(entry_ts);
CREATE INDEX IF NOT EXISTS ix_rec_exit ON records(exit_ts);
CREATE TABLE IF NOT EXISTS speeds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id INTEGER,
    camera_b_id INTEGER,
    track_id INTEGER,
    session TEXT,
    plate TEXT,
    ts REAL NOT NULL,
    speed_kmh REAL,                          -- NULL when uncalibrated
    pixel_speed REAL,                        -- px/s, informative only
    method TEXT NOT NULL,                    -- single | dual | uncalibrated
    confidence REAL,
    reliable INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_sp_time ON speeds(ts);
CREATE TABLE IF NOT EXISTS camera_pairs (    -- dual-camera average-speed sections
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_a INTEGER NOT NULL,
    camera_b INTEGER NOT NULL,
    distance_m REAL NOT NULL,
    max_travel_s REAL NOT NULL DEFAULT 600
);
CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT);
"""

JSON_COLS = ("lines", "zones", "calibration")


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ------------------------------------------------------------ helpers
    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def query(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | dict = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def insert(self, table: str, data: dict) -> int:
        cols = ",".join(data)
        qs = ",".join("?" for _ in data)
        return self.execute(f"INSERT INTO {table} ({cols}) VALUES ({qs})", tuple(data.values())).lastrowid

    def update(self, table: str, row_id: int, data: dict) -> None:
        if not data:
            return
        sets = ",".join(f"{k}=?" for k in data)
        self.execute(f"UPDATE {table} SET {sets} WHERE id=?", (*data.values(), row_id))

    def close(self):
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------ settings
    def get_setting(self, key: str, default: Any = None) -> Any:
        r = self.one("SELECT value FROM app_settings WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def set_setting(self, key: str, value: Any) -> None:
        self.execute("INSERT INTO app_settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (key, json.dumps(value)))

    # ------------------------------------------------------------ cameras
    @staticmethod
    def _cam(row: dict | None) -> dict | None:
        if row is None:
            return None
        for c in JSON_COLS:
            row[c] = json.loads(row[c] or ("{}" if c == "calibration" else "[]"))
        row["enabled"], row["loop"], row["realtime"] = bool(row["enabled"]), bool(row["loop"]), bool(row["realtime"])
        return row

    def add_camera(self, name: str, source_type: str, source: str, **kw) -> int:
        data = {"name": name, "source_type": source_type, "source": str(source), "created_at": time.time()}
        for k in ("processing_fps", "frame_skip", "enabled", "loop", "realtime"):
            if kw.get(k) is not None:
                data[k] = int(kw[k]) if isinstance(kw[k], bool) else kw[k]
        for c in JSON_COLS:
            if kw.get(c) is not None:
                data[c] = json.dumps(kw[c])
        return self.insert("cameras", data)

    def update_camera(self, cam_id: int, **kw) -> None:
        data = {}
        for k, v in kw.items():
            if v is None:
                continue
            data[k] = json.dumps(v) if k in JSON_COLS else (int(v) if isinstance(v, bool) else v)
        self.update("cameras", cam_id, data)

    def get_camera(self, cam_id: int) -> dict | None:
        return self._cam(self.one("SELECT * FROM cameras WHERE id=?", (cam_id,)))

    def list_cameras(self) -> list[dict]:
        return [self._cam(r) for r in self.query("SELECT * FROM cameras ORDER BY id")]

    def delete_camera(self, cam_id: int) -> None:
        self.execute("DELETE FROM cameras WHERE id=?", (cam_id,))
        self.execute("DELETE FROM camera_pairs WHERE camera_a=? OR camera_b=?", (cam_id, cam_id))

    # ------------------------------------------------------------ records
    def open_record_for_plate(self, plate: str, exclude_id: int | None = None) -> dict | None:
        return self.one("SELECT * FROM records WHERE plate=? AND entry_ts IS NOT NULL AND exit_ts IS NULL"
                        " AND id != ? ORDER BY entry_ts DESC LIMIT 1", (plate, exclude_id or -1))

    def record_for_track(self, camera_id: int, session: str, track_id: int, kind: str) -> dict | None:
        if kind == "entry":
            return self.one("SELECT * FROM records WHERE camera_id=? AND session=? AND track_id=?",
                            (camera_id, session, track_id))
        return self.one("SELECT * FROM records WHERE exit_camera_id=? AND exit_session=? AND exit_track_id=?",
                        (camera_id, session, track_id))

    def search_records(self, plate: str | None = None, camera_id: int | None = None,
                       date_from: float | None = None, date_to: float | None = None,
                       status: str | None = None, review: bool | None = None,
                       limit: int = 100, offset: int = 0) -> dict:
        where, p = [], []
        if plate:
            where.append("REPLACE(UPPER(IFNULL(r.plate,'')),' ','') LIKE ?")
            p.append("%" + plate.upper().replace(" ", "") + "%")
        if camera_id:
            where.append("(r.camera_id=? OR r.exit_camera_id=?)")
            p += [camera_id, camera_id]
        if date_from is not None:
            where.append("COALESCE(r.entry_ts, r.exit_ts) >= ?")
            p.append(date_from)
        if date_to is not None:
            where.append("COALESCE(r.entry_ts, r.exit_ts) < ?")
            p.append(date_to)
        if status == "inside":
            where.append("r.entry_ts IS NOT NULL AND r.exit_ts IS NULL")
        elif status == "exited":
            where.append("r.exit_ts IS NOT NULL")
        if review is not None:
            where.append("r.needs_review=?")
            p.append(int(review))
        w = ("WHERE " + " AND ".join(where)) if where else ""
        total = self.one(f"SELECT COUNT(*) n FROM records r {w}", tuple(p))["n"]
        rows = self.query(f"SELECT r.*, c.name camera_name FROM records r "
                          f"LEFT JOIN cameras c ON c.id=COALESCE(r.camera_id, r.exit_camera_id) {w}"
                          " ORDER BY COALESCE(r.exit_ts, r.entry_ts) DESC LIMIT ? OFFSET ?", (*p, limit, offset))
        return {"total": total, "items": rows}

    def currently_inside(self, timeout_s: float = 0) -> list[dict]:
        q = "SELECT r.*, c.name camera_name FROM records r LEFT JOIN cameras c ON c.id=r.camera_id " \
            "WHERE r.entry_ts IS NOT NULL AND r.exit_ts IS NULL"
        p: tuple = ()
        if timeout_s > 0:
            q += " AND r.entry_ts >= ?"
            p = (time.time() - timeout_s,)
        return self.query(q + " ORDER BY r.entry_ts DESC", p)

    # ------------------------------------------------------------ stats
    def stats(self, day_start: float, day_end: float, speed_limit: float, timeout_s: float = 0) -> dict:
        ev = self.one("SELECT SUM(type='entry') entries, SUM(type='exit') exits FROM events WHERE ts>=? AND ts<?",
                      (day_start, day_end))
        det = self.one("SELECT COUNT(*) n, COUNT(DISTINCT plate) plates FROM detections WHERE first_seen>=? AND first_seen<?",
                       (day_start, day_end))
        sp = self.one("SELECT AVG(speed_kmh) avg, MAX(speed_kmh) mx, COUNT(*) n, SUM(speed_kmh > ?) over "
                      "FROM speeds WHERE reliable=1 AND speed_kmh IS NOT NULL AND ts>=? AND ts<?",
                      (speed_limit, day_start, day_end))
        unc = self.one("SELECT COUNT(*) n FROM speeds WHERE reliable=0 AND ts>=? AND ts<?", (day_start, day_end))
        return {
            "total_vehicles": det["n"] or 0,
            "unique_plates": det["plates"] or 0,
            "entries": ev["entries"] or 0,
            "exits": ev["exits"] or 0,
            "present": len(self.currently_inside(timeout_s)),
            "avg_speed_kmh": round(sp["avg"], 1) if sp["avg"] is not None else None,
            "max_speed_kmh": round(sp["mx"], 1) if sp["mx"] is not None else None,
            "speed_measurements": sp["n"] or 0,
            "unreliable_speed_measurements": unc["n"] or 0,
            "over_limit": sp["over"] or 0,
            "speed_limit_kmh": speed_limit,
        }

    def hourly(self, day_start: float) -> list[int]:
        rows = self.query("SELECT CAST((first_seen-?)/3600 AS INT) h, COUNT(*) n FROM detections "
                          "WHERE first_seen>=? AND first_seen<? GROUP BY h", (day_start, day_start, day_start + 86400))
        out = [0] * 24
        for r in rows:
            if 0 <= r["h"] < 24:
                out[r["h"]] = r["n"]
        return out

    # ------------------------------------------------------------ backup
    def backup(self, backup_dir: str | Path, keep: int = 7) -> Path:
        d = Path(backup_dir)
        d.mkdir(parents=True, exist_ok=True)
        dest = d / f"anpr-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.db"
        with self._lock:
            target = sqlite3.connect(str(dest))
            self.conn.backup(target)
            target.close()
        backups = sorted(d.glob("anpr-*.db"))
        for old in backups[:-keep] if keep > 0 else []:
            old.unlink(missing_ok=True)
        log.info("Database backup written: %s", dest)
        return dest


class BackupScheduler:
    """Background thread writing a backup every ``interval_hours``."""

    def __init__(self, db: Database, backup_dir: Path, interval_hours: float, keep: int):
        self.db, self.dir, self.interval, self.keep = db, backup_dir, interval_hours * 3600, keep
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def start(self):
        if self.interval <= 0:
            return
        self._t = threading.Thread(target=self._run, name="db-backup", daemon=True)
        self._t.start()

    def _run(self):
        last = self.db.get_setting("last_backup", 0) or 0
        while not self._stop.is_set():
            if time.time() - last >= self.interval:
                try:
                    self.db.backup(self.dir, self.keep)
                    last = time.time()
                    self.db.set_setting("last_backup", last)
                except Exception as e:
                    log.error("Backup failed: %s", e)
            self._stop.wait(min(self.interval, 600))

    def stop(self):
        self._stop.set()
