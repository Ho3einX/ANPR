"""API endpoint tests (FastAPI TestClient, fake models, real camera worker threads)."""
import time

import pytest
from fastapi.testclient import TestClient

from anpr.api.app import create_app


@pytest.fixture
def client(settings, color_models):
    app = create_app(settings, models=color_models)
    with TestClient(app) as c:
        yield c


def test_index_and_static(client):
    r = client.get("/")
    assert r.status_code == 200
    for tab in ("Live Monitoring", "Traffic Records", "Camera Settings", "Statistics"):
        assert tab in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200
    assert client.get("/api/health").json()["ok"] is True


def test_camera_crud_and_validation(client):
    assert client.post("/api/cameras", json={"name": "x", "source_type": "rtsp", "source": "http://bad"}).status_code == 422
    assert client.post("/api/cameras", json={"name": "x", "source_type": "webcam", "source": "abc"}).status_code == 422
    assert client.post("/api/cameras", json={"name": "x", "source_type": "file", "source": "/nope.mp4"}).status_code == 400
    r = client.post("/api/cameras", json={"name": "Gate", "source_type": "rtsp",
                                          "source": "rtsp://user:pw@10.0.0.5:554/stream1", "processing_fps": 5})
    assert r.status_code == 201
    cid = r.json()["id"]
    assert r.json()["status"]["state"] == "disconnected"
    r = client.put(f"/api/cameras/{cid}", json={"name": "Gate 2", "frame_skip": 2})
    assert r.json()["name"] == "Gate 2" and r.json()["frame_skip"] == 2
    w = client.post("/api/cameras", json={"name": "Cam", "source_type": "webcam", "source": "0"}).json()
    assert [c["name"] for c in client.get("/api/cameras").json()] == ["Gate 2", "Cam"]
    assert client.delete(f"/api/cameras/{w['id']}").json()["ok"]
    assert client.delete("/api/cameras/999").status_code == 404


def test_zones_calibration_and_measure(client):
    cid = client.post("/api/cameras", json={"name": "c", "source_type": "rtsp", "source": "rtsp://h/s"}).json()["id"]
    body = {"lines": [{"id": "L1", "name": "Gate", "p1": [0.1, 0.5], "p2": [0.9, 0.5], "entry_direction": "backward"}],
            "zones": [{"id": "Z1", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}]}
    r = client.put(f"/api/cameras/{cid}/zones", json=body)
    assert r.status_code == 200 and r.json()["lines"][0]["entry_direction"] == "backward"
    bad = {"lines": [{"id": "L", "p1": [1.5, 0], "p2": [0, 0]}], "zones": []}
    assert client.put(f"/api/cameras/{cid}/zones", json=bad).status_code == 400
    cal = {"image_points": [[0.3, 0.9], [0.7, 0.9], [0.6, 0.4], [0.4, 0.4]],
           "world_points": [[0, 0], [3.5, 0], [3.5, 20], [0, 20]]}
    assert client.put(f"/api/cameras/{cid}/calibration", json=cal).status_code == 200
    degenerate = {"image_points": [[0, 0], [0.1, 0.1], [0.2, 0.2], [0.3, 0.3]], "world_points": cal["world_points"]}
    assert client.put(f"/api/cameras/{cid}/calibration", json=degenerate).status_code == 400
    m = client.post("/api/calibration/measure", json={"calibration": cal, "a": [0.3, 0.9], "b": [0.7, 0.9]}).json()
    assert m["distance_m"] == pytest.approx(3.5, abs=0.01)
    m = client.post("/api/calibration/measure", json={"calibration": cal, "a": [0.3, 0.9], "b": [0.4, 0.4]}).json()
    assert m["distance_m"] == pytest.approx(20.0, abs=0.05)
    assert client.delete(f"/api/cameras/{cid}/calibration").json()["calibration"] == {}


def test_upload_process_records_stats(client, synthetic_video):
    path, truth = synthetic_video
    with open(path, "rb") as f:
        r = client.post("/api/cameras/upload", files={"file": ("synthetic.mp4", f, "video/mp4")},
                        data={"name": "Synthetic", "processing_fps": "10"})
    assert r.status_code == 201, r.text
    cid = r.json()["id"]
    assert client.get(f"/api/cameras/{cid}/snapshot").headers["content-type"] == "image/jpeg"
    # vehicles drive down the image; a horizontal line at y=0.5 => forward crossing = entry
    client.put(f"/api/cameras/{cid}/zones", json={"lines": [{"id": "L1", "p1": [0.05, 0.5], "p2": [0.95, 0.5]}],
                                                  "zones": []})
    assert client.post(f"/api/cameras/{cid}/start").json()["processing"] is True
    for _ in range(300):
        st = client.get(f"/api/cameras/{cid}/status").json()
        if st["state"] == "finished":
            break
        time.sleep(0.1)
    assert st["state"] == "finished", st
    assert client.get(f"/api/frame/{cid}").headers["content-type"] == "image/jpeg"
    dets = client.get("/api/detections/recent", params={"camera_id": cid}).json()
    assert len(dets) == 3  # three synthetic vehicles
    events = client.get("/api/events/recent").json()
    assert len(events) == 3 and {e["type"] for e in events} == {"entry"}
    assert sorted(d["plate"] for d in dets) == ["AB12CDE", "LM07ABC", "XY65ZZT"]
    assert all(d["needs_review"] == 0 for d in dets)
    assert client.get("/api/records", params={"plate": "AB12"}).json()["total"] == 1
    recs = client.get("/api/records").json()
    assert recs["total"] == 3
    inside = client.get("/api/records/inside").json()
    assert len(inside) == 3
    stats = client.get("/api/stats").json()
    assert stats["entries"] == 3 and stats["total_vehicles"] == 3 and len(stats["hourly"]) == 24
    speeds = client.get("/api/speeds/recent").json()
    assert speeds and all(s["method"] == "uncalibrated" and s["speed_kmh"] is None for s in speeds)
    # manual review endpoints
    rid = recs["items"][0]["id"]
    r = client.patch(f"/api/records/{rid}", json={"plate": "ab 12 cdf", "needs_review": False, "mark_exited": True})
    assert r.json()["plate"] == "AB12CDF" and r.json()["exit_ts"] is not None
    assert client.get("/api/records", params={"status": "exited"}).json()["total"] == 1
    # image files are served
    img = recs["items"][0]["vehicle_image"]
    assert img and client.get(f"/images/{img}").status_code == 200


def test_upload_rejects_non_video(client, tmp_path):
    p = tmp_path / "x.mp4"
    p.write_bytes(b"not a video")
    with open(p, "rb") as f:
        assert client.post("/api/cameras/upload", files={"file": ("x.mp4", f, "video/mp4")}).status_code == 400
    with open(p, "rb") as f:
        assert client.post("/api/cameras/upload", files={"file": ("x.txt", f, "text/plain")}).status_code == 400


def test_start_stop_connect_disconnect_actions(client, synthetic_video):
    path, _ = synthetic_video
    cid = client.post("/api/cameras", json={"name": "f", "source_type": "file", "source": str(path),
                                            "loop": True, "realtime": True, "processing_fps": 5}).json()["id"]
    assert client.post(f"/api/cameras/{cid}/connect").json()["state"] in ("connecting", "connected")
    time.sleep(1.0)
    st = client.get(f"/api/cameras/{cid}/status").json()
    assert st["state"] == "connected" and not st["processing"]
    assert client.post(f"/api/cameras/{cid}/start").json()["processing"]
    time.sleep(1.5)
    st = client.get(f"/api/cameras/{cid}/status").json()
    assert st["stats"]["frames"] > 0
    assert client.post(f"/api/cameras/{cid}/stop").json()["processing"] is False
    assert client.post(f"/api/cameras/{cid}/disconnect").json()["state"] == "disconnected"
    assert client.post(f"/api/cameras/{cid}/explode").status_code == 422


def test_bad_live_source_reports_error(client):
    cid = client.post("/api/cameras", json={"name": "dead", "source_type": "rtsp",
                                            "source": "rtsp://127.0.0.1:1/none"}).json()["id"]
    client.post(f"/api/cameras/{cid}/connect")
    for _ in range(100):
        st = client.get(f"/api/cameras/{cid}/status").json()
        if st["state"] == "error":
            break
        time.sleep(0.1)
    assert st["state"] == "error" and st["error"]
    client.post(f"/api/cameras/{cid}/disconnect")


def test_settings_pairs_backup_validate(client):
    assert client.put("/api/settings", json={"speed_limit_kmh": 70}).json()["speed_limit_kmh"] == 70
    assert client.get("/api/stats").json()["speed_limit_kmh"] == 70
    a = client.post("/api/cameras", json={"name": "A", "source_type": "rtsp", "source": "rtsp://a/1"}).json()["id"]
    b = client.post("/api/cameras", json={"name": "B", "source_type": "rtsp", "source": "rtsp://b/1"}).json()["id"]
    assert client.post("/api/camera-pairs", json={"camera_a": a, "camera_b": a, "distance_m": 10}).status_code == 400
    p = client.post("/api/camera-pairs", json={"camera_a": a, "camera_b": b, "distance_m": 850}).json()
    assert client.get("/api/camera-pairs").json()[0]["distance_m"] == 850
    assert client.delete(f"/api/camera-pairs/{p['id']}").json()["ok"]
    bk = client.post("/api/backup").json()
    assert bk["size"] > 0 and client.get("/api/backups").json()
    v = client.post("/api/plates/validate", json={"text": "ab12 cde"}).json()
    assert v == {"normalized": "AB12CDE", "valid": True, "pattern": "uk"}


def test_websocket_hello(client):
    with client.websocket_connect("/ws") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "hello" and "cameras" in msg


def test_live_http_mjpeg_stream(client, synthetic_video):
    """Live path: an MJPEG HTTP stream served locally (stands in for an IP camera)."""
    import threading
    from http.server import ThreadingHTTPServer

    from serve_test_stream import Feed, make_handler

    path, _ = synthetic_video
    feed = Feed(str(path), 20, 1280)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(feed))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/video.mjpg"
    try:
        cid = client.post("/api/cameras", json={"name": "ipcam", "source_type": "http", "source": url,
                                                "processing_fps": 5}).json()["id"]
        client.put(f"/api/cameras/{cid}/zones", json={"lines": [{"id": "L1", "p1": [0.05, 0.5], "p2": [0.95, 0.5]}],
                                                      "zones": []})
        client.post(f"/api/cameras/{cid}/start")
        st = {}
        for _ in range(150):
            st = client.get(f"/api/cameras/{cid}/status").json()
            if st["stats"] and st["stats"]["frames"] >= 10:
                break
            time.sleep(0.1)
        assert st["state"] == "connected" and st["stats"]["frames"] >= 10, st
        assert st["input_fps"] >= 0 and st["resolution"] == [1280, 720]
        assert client.get(f"/api/cameras/{cid}/snapshot").status_code == 200
        assert client.get(f"/api/frame/{cid}").status_code == 200
        assert client.post(f"/api/cameras/{cid}/disconnect").json()["state"] == "disconnected"
    finally:
        feed.stop()
        srv.shutdown()
