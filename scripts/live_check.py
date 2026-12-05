"""Exercise live sources through a running server: add cameras, start them together,
watch their status, then stop and disconnect. Writes a JSON report.

    python scripts/live_check.py --cam http:http://127.0.0.1:8090/video.mjpg \
        --cam rtsp:rtsp://127.0.0.1:8554/cam --seconds 90 --fps 2 --out reports/live_check.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--cam", action="append", required=True, help="type:url, e.g. rtsp:rtsp://host/x")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--line", default="0.20,0.62,0.78,0.62")
    ap.add_argument("--out", default="reports/live_check.json")
    a = ap.parse_args()
    c = httpx.Client(base_url=a.server, timeout=60, trust_env=False)
    x1, y1, x2, y2 = map(float, a.line.split(","))
    cams = []
    for spec in a.cam:
        typ, url = spec.split(":", 1)
        cam = c.post("/api/cameras", json={"name": f"Live {typ}", "source_type": typ, "source": url,
                                           "processing_fps": a.fps}).json()
        c.put(f"/api/cameras/{cam['id']}/zones", json={"lines": [{"id": "L1", "p1": [x1, y1], "p2": [x2, y2]}],
                                                       "zones": []}).raise_for_status()
        cams.append(cam["id"])
    t0 = time.time()
    for cid in cams:
        print("connect", cid, c.post(f"/api/cameras/{cid}/connect").json()["state"])
    time.sleep(5)
    snaps = {cid: c.get(f"/api/cameras/{cid}/snapshot").status_code for cid in cams}
    for cid in cams:
        print("start", cid, c.post(f"/api/cameras/{cid}/start").json()["processing"])
    timeline = []
    while time.time() - t0 < a.seconds:
        time.sleep(10)
        row = {"t": round(time.time() - t0, 1)}
        for cid in cams:
            s = c.get(f"/api/cameras/{cid}/status").json()
            row[cid] = {k: s.get(k) for k in ("state", "processing", "input_fps", "processing_fps", "dropped_frames",
                                              "error", "stats", "resolution")}
        timeline.append(row)
        print(json.dumps(row))
    frames = {}
    with c.stream("GET", f"/api/stream/{cams[0]}") as r:  # read one MJPEG part from the live stream
        buf = b""
        for chunk in r.iter_bytes():
            buf += chunk
            if buf.count(b"--frame") >= 2:
                break
        frames["mjpeg_bytes_read"] = len(buf)
        frames["mjpeg_has_jpeg"] = b"\xff\xd8" in buf
    stop = {cid: c.post(f"/api/cameras/{cid}/stop").json() for cid in cams}
    disc = {cid: c.post(f"/api/cameras/{cid}/disconnect").json() for cid in cams}
    dets = c.get("/api/detections/recent", params={"limit": 200}).json()
    evs = c.get("/api/events/recent", params={"limit": 200}).json()
    report = {"cameras": cams, "sources": a.cam, "snapshot_status": snaps, "timeline": timeline, "stream": frames,
              "after_stop": {k: v.get("processing") for k, v in stop.items()},
              "after_disconnect": {k: v.get("state") for k, v in disc.items()},
              "detections_per_camera": {cid: sum(d["camera_id"] == cid for d in dets) for cid in cams},
              "events_per_camera": {cid: sum(e["camera_id"] == cid for e in evs) for cid in cams},
              "plates_per_camera": {cid: [d["plate"] for d in dets if d["camera_id"] == cid and d["plate"]]
                                    for cid in cams}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in report if k != "timeline"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
