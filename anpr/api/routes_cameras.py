"""Camera management, streaming, zones and calibration endpoints."""
from __future__ import annotations

import asyncio
import re
import shutil
import time
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ..camera.sources import probe_webcams, snapshot
from ..speed.calibration import Calibration, image_to_world

router = APIRouter(prefix="/api")

SourceType = Literal["webcam", "rtsp", "http", "file"]


def S(request: Request):
    return request.app.state.anpr


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    source_type: SourceType
    source: str = Field(min_length=1)
    processing_fps: float | None = Field(default=None, gt=0, le=60)
    frame_skip: int | None = Field(default=None, ge=0, le=100)
    loop: bool = False
    realtime: bool = False

    @field_validator("source")
    @classmethod
    def _check(cls, v, info):
        st = info.data.get("source_type")
        if st == "webcam" and not v.strip().isdigit():
            raise ValueError("webcam source must be a device index such as 0")
        if st == "rtsp" and not v.startswith(("rtsp://", "rtsps://")):
            raise ValueError("RTSP URL must start with rtsp://")
        if st == "http" and not v.startswith(("http://", "https://")):
            raise ValueError("HTTP stream URL must start with http:// or https://")
        return v.strip()


class CameraUpdate(BaseModel):
    name: str | None = None
    source: str | None = None
    processing_fps: float | None = Field(default=None, gt=0, le=60)
    frame_skip: int | None = Field(default=None, ge=0, le=100)
    loop: bool | None = None
    realtime: bool | None = None
    enabled: bool | None = None


class LineIn(BaseModel):
    id: str
    name: str = ""
    p1: tuple[float, float]
    p2: tuple[float, float]
    entry_direction: Literal["forward", "backward"] = "forward"
    mode: Literal["both", "entry", "exit"] = "both"


class ZoneIn(BaseModel):
    id: str
    name: str = ""
    points: list[tuple[float, float]] = Field(min_length=3)


class ZonesIn(BaseModel):
    lines: list[LineIn] = []
    zones: list[ZoneIn] = []


class CalibrationIn(BaseModel):
    image_points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    world_points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    zone: list[tuple[float, float]] | None = None


class MeasureIn(BaseModel):
    calibration: CalibrationIn
    a: tuple[float, float]
    b: tuple[float, float]


def _cam_or_404(st, cam_id: int) -> dict:
    cam = st.db.get_camera(cam_id)
    if cam is None:
        raise HTTPException(404, "camera not found")
    return cam


def _with_status(st, cam: dict) -> dict:
    w = st.cameras.get(cam["id"])
    cam = dict(cam)
    cam["status"] = w.status() if w else {"state": "disconnected", "processing": False}
    return cam


@router.get("/cameras")
def list_cameras(request: Request):
    st = S(request)
    return [_with_status(st, c) for c in st.db.list_cameras()]


@router.post("/cameras", status_code=201)
def add_camera(body: CameraIn, request: Request):
    st = S(request)
    if body.source_type == "file" and not Path(body.source).exists():
        raise HTTPException(400, "video file not found on the server")
    cid = st.db.add_camera(**body.model_dump())
    return _with_status(st, st.db.get_camera(cid))


@router.post("/cameras/upload", status_code=201)
async def upload_video(request: Request, file: UploadFile = File(...), name: str = Form(""),
                       processing_fps: float | None = Form(None), realtime: bool = Form(False),
                       loop: bool = Form(False)):
    st = S(request)
    fname = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename or "video.mp4").name)
    if not fname.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm")):
        raise HTTPException(400, "unsupported video type (use mp4/avi/mov/mkv/webm)")
    dest = st.settings.uploads_dir / f"{int(time.time())}_{fname}"
    with dest.open("wb") as f:
        await asyncio.to_thread(shutil.copyfileobj, file.file, f, 1024 * 1024)
    cap = cv2.VideoCapture(str(dest))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "file could not be decoded as video")
    cid = st.db.add_camera(name or fname, "file", str(dest), processing_fps=processing_fps,
                           realtime=realtime, loop=loop)
    return _with_status(st, st.db.get_camera(cid))


@router.put("/cameras/{cam_id}")
def update_camera(cam_id: int, body: CameraUpdate, request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)
    st.db.update_camera(cam_id, **body.model_dump(exclude_none=True))
    st.cameras.reload(cam_id)
    return _with_status(st, st.db.get_camera(cam_id))


@router.delete("/cameras/{cam_id}")
def delete_camera(cam_id: int, request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)
    st.cameras.remove_worker(cam_id)
    st.db.delete_camera(cam_id)
    return {"ok": True}


@router.post("/cameras/{cam_id}/{action}")
def camera_action(cam_id: int, action: Literal["connect", "start", "stop", "disconnect"], request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)
    try:
        return getattr(st.cameras, action)(cam_id)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@router.get("/cameras/{cam_id}/status")
def camera_status(cam_id: int, request: Request):
    st = S(request)
    return _with_status(st, _cam_or_404(st, cam_id))["status"]


@router.get("/cameras/{cam_id}/snapshot")
async def camera_snapshot(cam_id: int, request: Request):
    st = S(request)
    cam = _cam_or_404(st, cam_id)
    w = st.cameras.get(cam_id)
    img = w.latest_raw if w is not None and w.latest_raw is not None else None
    if img is None:
        img = await asyncio.to_thread(snapshot, cam["source_type"], cam["source"])
    if img is None:
        raise HTTPException(503, "could not grab a frame from this source")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store",
                    "X-Frame-Width": str(img.shape[1]), "X-Frame-Height": str(img.shape[0])})


@router.put("/cameras/{cam_id}/zones")
def set_zones(cam_id: int, body: ZonesIn, request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)
    for item in [*body.lines, *body.zones]:
        pts = [item.p1, item.p2] if isinstance(item, LineIn) else item.points
        if any(not (0 <= c <= 1) for p in pts for c in p):
            raise HTTPException(400, "coordinates must be normalised to 0..1")
    st.db.update_camera(cam_id, lines=[l.model_dump() for l in body.lines],
                        zones=[z.model_dump() for z in body.zones])
    st.cameras.reload(cam_id)
    return st.db.get_camera(cam_id)


@router.put("/cameras/{cam_id}/calibration")
def set_calibration(cam_id: int, body: CalibrationIn, request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)
    try:
        Calibration.from_dict(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    st.db.update_camera(cam_id, calibration=body.model_dump())
    st.cameras.reload(cam_id)
    return st.db.get_camera(cam_id)


@router.delete("/cameras/{cam_id}/calibration")
def clear_calibration(cam_id: int, request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)
    st.db.update_camera(cam_id, calibration={})
    st.cameras.reload(cam_id)
    return st.db.get_camera(cam_id)


@router.post("/calibration/measure")
def measure(body: MeasureIn):
    """Distance in metres between two image points under a calibration (to check it)."""
    try:
        cal = Calibration.from_dict(body.calibration.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))
    H = cal.homography(1, 1)
    w = image_to_world(H, np.array([body.a, body.b]))
    return {"distance_m": round(float(np.linalg.norm(w[1] - w[0])), 3), "world_a": w[0].tolist(),
            "world_b": w[1].tolist()}


@router.get("/webcams")
async def webcams():
    return await asyncio.to_thread(probe_webcams, 5)


@router.get("/stream/{cam_id}")
async def mjpeg(cam_id: int, request: Request):
    st = S(request)
    _cam_or_404(st, cam_id)

    async def gen():
        seq = -1
        idle = 0
        while not await request.is_disconnected():
            w = st.cameras.get(cam_id)
            if w is None:
                idle += 1
                if idle > 20:
                    break
                await asyncio.sleep(0.5)
                continue
            new_seq, jpg = await asyncio.to_thread(w.wait_jpeg, seq, 1.0)
            if jpg is None:
                continue
            # Browsers render an MJPEG part only when the next boundary arrives, so the
            # last frame is re-sent about once a second when the source is paused/finished.
            seq = new_seq
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + \
                b"\r\n\r\n" + jpg + b"\r\n"

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@router.get("/frame/{cam_id}")
def latest_frame(cam_id: int, request: Request):
    """Single latest annotated JPEG (fallback for clients without MJPEG)."""
    st = S(request)
    w = st.cameras.get(cam_id)
    if w is None or w.latest_jpeg is None:
        raise HTTPException(404, "no frame yet")
    return Response(w.latest_jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
