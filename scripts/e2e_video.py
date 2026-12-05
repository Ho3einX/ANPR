"""End-to-end run against a running server through the uploaded-MP4 path.

    python -m anpr --port 8000 &          # or run.bat / run.sh
    python scripts/e2e_video.py data/videos/traffic.mp4 --fps 6 \
        --line 0.20,0.62,0.78,0.62 --calibration calib.json --out reports/e2e.json

Uploads the video, configures lines / calibration, starts analysis, waits for
the file to finish, samples annotated frames, and writes everything the API
returns (records, detections, events, speeds, stats) to a JSON report.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--fps", type=float, default=6)
    ap.add_argument("--line", action="append", default=[],
                    help="x1,y1,x2,y2[,backward][,entry|exit] normalised; repeatable")
    ap.add_argument("--calibration", help="JSON file with image_points/world_points")
    ap.add_argument("--out", default="reports/e2e.json")
    ap.add_argument("--frames-dir", default="reports/frames")
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()

    c = httpx.Client(base_url=a.server, timeout=120, trust_env=False)  # never route localhost via a proxy
    print("health:", c.get("/api/health").json())
    t0 = time.time()
    with open(a.video, "rb") as f:
        r = c.post("/api/cameras/upload", files={"file": (Path(a.video).name, f, "video/mp4")},
                   data={"name": "E2E " + Path(a.video).name, "processing_fps": str(a.fps)})
    r.raise_for_status()
    cam = r.json()
    cid = cam["id"]
    print(f"uploaded -> camera {cid} in {time.time() - t0:.1f}s")

    lines = []
    for i, spec in enumerate(a.line):
        parts = spec.split(",")
        x1, y1, x2, y2 = map(float, parts[:4])
        flags = parts[4:]
        lines.append({"id": f"L{i + 1}", "name": f"Line {i + 1}", "p1": [x1, y1], "p2": [x2, y2],
                      "entry_direction": "backward" if "backward" in flags else "forward",
                      "mode": "entry" if "entry" in flags else "exit" if "exit" in flags else "both"})
    if lines:
        c.put(f"/api/cameras/{cid}/zones", json={"lines": lines, "zones": []}).raise_for_status()
    if a.calibration:
        cal = json.loads(Path(a.calibration).read_text())
        c.put(f"/api/cameras/{cid}/calibration",
              json={k: cal[k] for k in ("image_points", "world_points")}).raise_for_status()

    snap = c.get(f"/api/cameras/{cid}/snapshot")
    fdir = Path(a.frames_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / "snapshot.jpg").write_bytes(snap.content)

    c.post(f"/api/cameras/{cid}/start").raise_for_status()
    t_start = time.time()
    n_saved, last_save = 0, 0.0
    status = {}
    while time.time() - t_start < a.timeout:
        status = c.get(f"/api/cameras/{cid}/status").json()
        if time.time() - last_save > 15:
            fr = c.get(f"/api/frame/{cid}")
            if fr.status_code == 200:
                (fdir / f"frame_{n_saved:03d}.jpg").write_bytes(fr.content)
                n_saved += 1
                last_save = time.time()
            print(f"  t={time.time() - t_start:6.1f}s state={status.get('state')} progress={status.get('progress')} "
                  f"proc_fps={status.get('processing_fps')} stats={status.get('stats')}")
        if status.get("state") == "finished":
            break
        time.sleep(2)
    elapsed = time.time() - t_start
    time.sleep(1)
    report = {
        "video": a.video, "camera_id": cid, "processing_fps_target": a.fps, "elapsed_s": round(elapsed, 1),
        "final_status": status, "lines": lines, "calibration_file": a.calibration,
        "records": c.get("/api/records", params={"camera_id": cid, "limit": 500}).json(),
        "detections": c.get("/api/detections/recent", params={"camera_id": cid, "limit": 200}).json(),
        "events": c.get("/api/events/recent", params={"camera_id": cid, "limit": 200}).json(),
        "speeds": [s for s in c.get("/api/speeds/recent", params={"limit": 200}).json() if s["camera_id"] == cid],
        "stats_today": c.get("/api/stats").json(),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))
    dets = report["detections"]
    plates = [d for d in dets if d["plate"]]
    ok = [d for d in plates if not d["needs_review"]]
    print("\n==== E2E SUMMARY ====")
    print(f"processing time: {elapsed:.1f}s, final state: {status.get('state')}")
    print(f"vehicle tracks stored: {len(dets)}; with OCR text: {len(plates)}; validated (no review): {len(ok)}")
    for d in plates:
        print(f"  track {d['track_id']:>4} {d['category']:<10} plate={d['plate']:<10} conf={d['plate_confidence']:.2f} "
              f"review={bool(d['needs_review'])} reasons={d['review_reasons']}")
    ev = report["events"]
    print(f"events: {len(ev)} (entries={sum(e['type'] == 'entry' for e in ev)}, exits={sum(e['type'] == 'exit' for e in ev)})")
    sp = report["speeds"]
    print(f"speed rows: {len(sp)}; calibrated reliable: {sum(1 for s in sp if s['reliable'])}")
    print(f"report: {a.out}; frames: {fdir}")
    return 0 if status.get("state") == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
