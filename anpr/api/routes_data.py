"""Records, statistics, settings, camera pairs and backup endpoints."""
from __future__ import annotations

import json
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..ocr.validation import PlateValidator, normalize

router = APIRouter(prefix="/api")


def S(request: Request):
    return request.app.state.anpr


def _day_bounds(date: str | None) -> tuple[float, float]:
    d = datetime.strptime(date, "%Y-%m-%d") if date else datetime.now()
    start = d.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def _ts(v: str | None) -> float | None:
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return datetime.fromisoformat(v).timestamp()


@router.get("/records")
def records(request: Request, plate: str | None = None, camera_id: int | None = None,
            date_from: str | None = None, date_to: str | None = None, status: str | None = None,
            review: bool | None = None, limit: int = 50, offset: int = 0):
    st = S(request)
    limit = max(1, min(limit, 500))
    df, dt = _ts(date_from), _ts(date_to)
    if date_to and len(date_to) == 10:  # whole day inclusive
        dt = dt + 86400
    return st.db.search_records(plate, camera_id, df, dt, status, review, limit, offset)


@router.get("/records/inside")
def inside(request: Request):
    st = S(request)
    return st.db.currently_inside(st.settings.presence_timeout_minutes * 60)


class RecordPatch(BaseModel):
    plate: str | None = None
    needs_review: bool | None = None
    mark_exited: bool | None = None


@router.patch("/records/{rec_id}")
def patch_record(rec_id: int, body: RecordPatch, request: Request):
    """Manual review: correct a plate, clear the review flag, or close a stale visit."""
    st = S(request)
    rec = st.db.one("SELECT * FROM records WHERE id=?", (rec_id,))
    if rec is None:
        raise HTTPException(404, "record not found")
    upd = {}
    if body.plate is not None:
        p = normalize(body.plate)
        if not p:
            raise HTTPException(400, "plate must contain letters or digits")
        upd["plate"] = p
    if body.needs_review is not None:
        upd["needs_review"] = int(body.needs_review)
    if body.mark_exited and rec["exit_ts"] is None:
        import time

        upd["exit_ts"] = time.time()
    st.db.update("records", rec_id, upd)
    return st.db.one("SELECT * FROM records WHERE id=?", (rec_id,))


@router.get("/events/recent")
def recent_events(request: Request, limit: int = 30, camera_id: int | None = None):
    st = S(request)
    q = "SELECT e.*, c.name camera_name, r.vehicle_image, r.plate_image, r.needs_review FROM events e " \
        "LEFT JOIN cameras c ON c.id=e.camera_id LEFT JOIN records r ON r.id=e.record_id"
    p: tuple = ()
    if camera_id:
        q += " WHERE e.camera_id=?"
        p = (camera_id,)
    return st.db.query(q + " ORDER BY e.ts DESC LIMIT ?", (*p, min(limit, 200)))


@router.get("/detections/recent")
def recent_detections(request: Request, limit: int = 30, camera_id: int | None = None):
    st = S(request)
    q = "SELECT * FROM detections"
    p: tuple = ()
    if camera_id:
        q += " WHERE camera_id=?"
        p = (camera_id,)
    rows = st.db.query(q + " ORDER BY last_seen DESC LIMIT ?", (*p, min(limit, 200)))
    for r in rows:
        r["ocr_reads"] = json.loads(r["ocr_reads"] or "[]")
    return rows


@router.get("/speeds/recent")
def recent_speeds(request: Request, limit: int = 30):
    st = S(request)
    return st.db.query("SELECT s.*, c.name camera_name FROM speeds s LEFT JOIN cameras c ON c.id=s.camera_id "
                       "ORDER BY s.ts DESC LIMIT ?", (min(limit, 200),))


@router.get("/stats")
def stats(request: Request, date: str | None = None):
    st = S(request)
    a, b = _day_bounds(date)
    out = st.db.stats(a, b, st.settings.speed_limit_kmh, st.settings.presence_timeout_minutes * 60)
    out["hourly"] = st.db.hourly(a)
    out["date"] = datetime.fromtimestamp(a).strftime("%Y-%m-%d")
    out["by_category"] = st.db.query("SELECT IFNULL(category,'vehicle') category, COUNT(*) n FROM detections "
                                     "WHERE first_seen>=? AND first_seen<? GROUP BY category", (a, b))
    return out


class SettingsIn(BaseModel):
    speed_limit_kmh: float | None = Field(default=None, gt=0, le=400)


@router.get("/settings")
def get_settings(request: Request):
    st = S(request)
    s = st.settings
    return {"speed_limit_kmh": s.speed_limit_kmh, "processing_fps": s.processing_fps, "frame_skip": s.frame_skip,
            "max_cameras": s.max_cameras, "plate_patterns": [p.__dict__ for p in s.plate_patterns],
            "ocr_languages": s.ocr_languages, "backup_interval_hours": s.backup_interval_hours,
            "models": st.models.status()}


@router.put("/settings")
def put_settings(body: SettingsIn, request: Request):
    st = S(request)
    if body.speed_limit_kmh is not None:
        st.settings.speed_limit_kmh = body.speed_limit_kmh
        st.db.set_setting("speed_limit_kmh", body.speed_limit_kmh)
    return get_settings(request)


class PlateCheck(BaseModel):
    text: str


@router.post("/plates/validate")
def validate_plate(body: PlateCheck, request: Request):
    v = PlateValidator(S(request).settings.plate_patterns).validate(body.text)
    return {"normalized": normalize(body.text), "valid": v.valid, "pattern": v.pattern}


class PairIn(BaseModel):
    camera_a: int
    camera_b: int
    distance_m: float = Field(gt=0)
    max_travel_s: float = Field(default=600, gt=0)


@router.get("/camera-pairs")
def pairs(request: Request):
    return S(request).db.query("SELECT * FROM camera_pairs ORDER BY id")


@router.post("/camera-pairs", status_code=201)
def add_pair(body: PairIn, request: Request):
    st = S(request)
    if body.camera_a == body.camera_b:
        raise HTTPException(400, "choose two different cameras")
    for cid in (body.camera_a, body.camera_b):
        if st.db.get_camera(cid) is None:
            raise HTTPException(404, f"camera {cid} not found")
    pid = st.db.insert("camera_pairs", body.model_dump())
    return st.db.one("SELECT * FROM camera_pairs WHERE id=?", (pid,))


@router.delete("/camera-pairs/{pair_id}")
def del_pair(pair_id: int, request: Request):
    S(request).db.execute("DELETE FROM camera_pairs WHERE id=?", (pair_id,))
    return {"ok": True}


@router.post("/backup")
def backup_now(request: Request):
    st = S(request)
    p = st.db.backup(st.settings.resolved_backup_dir(), st.settings.backup_keep)
    return {"path": str(p), "size": p.stat().st_size}


@router.get("/backups")
def list_backups(request: Request):
    d = S(request).settings.resolved_backup_dir()
    return [{"name": p.name, "size": p.stat().st_size, "mtime": p.stat().st_mtime}
            for p in sorted(d.glob("anpr-*.db"), reverse=True)]
