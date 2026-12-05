import time

from anpr.db.database import BackupScheduler, Database
from anpr.events.records import RecordKeeper
from anpr.speed.dual import DualCameraMatcher


def test_schema_auto_init_and_camera_crud(tmp_path):
    db = Database(tmp_path / "a" / "x.db")
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"cameras", "detections", "events", "records", "speeds", "camera_pairs", "app_settings"} <= tables
    cid = db.add_camera("Gate", "rtsp", "rtsp://x/1", processing_fps=5, lines=[{"id": "L"}])
    cam = db.get_camera(cid)
    assert cam["lines"] == [{"id": "L"}] and cam["calibration"] == {} and cam["enabled"] is True
    db.update_camera(cid, name="Gate 2", calibration={"a": 1})
    assert db.get_camera(cid)["name"] == "Gate 2" and db.get_camera(cid)["calibration"] == {"a": 1}
    assert len(db.list_cameras()) == 1
    db.delete_camera(cid)
    assert db.get_camera(cid) is None


def test_settings_kv(tmp_path):
    db = Database(tmp_path / "x.db")
    assert db.get_setting("k", 5) == 5
    db.set_setting("k", 80)
    db.set_setting("k", 90)
    assert db.get_setting("k") == 90


def _plate(text, conf=0.9, review=False):
    return {"text": text, "valid": True, "confidence": conf, "needs_review": review}


def test_entry_exit_pairing_by_plate_and_inside(tmp_path):
    db = Database(tmp_path / "x.db")
    rk = RecordKeeper(db)
    rk.on_crossing(1, "s", 5, "entry", "forward", "L1", 100.0, "car", _plate("AB12CDE"), None)
    assert len(db.currently_inside()) == 1
    rk.on_crossing(2, "s2", 9, "exit", "backward", "L1", 400.0, "car", _plate("AB12CDE"), None)
    recs = db.search_records()["items"]
    assert len(recs) == 1 and recs[0]["entry_ts"] == 100 and recs[0]["exit_ts"] == 400
    assert recs[0]["exit_camera_id"] == 2 and db.currently_inside() == []


def test_exit_before_plate_known_is_merged_on_finalize(tmp_path):
    db = Database(tmp_path / "x.db")
    rk = RecordKeeper(db)
    rk.on_crossing(1, "s", 1, "entry", "forward", "L1", 10.0, "car", _plate("XY65ZZT"), None)
    rk.on_crossing(1, "s", 2, "exit", "backward", "L1", 50.0, "car", None, None)  # OCR not done yet
    assert db.search_records()["total"] == 2
    rk.on_plate_final(1, "s", 2, _plate("XY65ZZT"), "car", {"plate_image": "p.jpg"})
    recs = db.search_records()["items"]
    assert len(recs) == 1 and recs[0]["entry_ts"] == 10 and recs[0]["exit_ts"] == 50
    assert db.one("SELECT COUNT(*) n FROM events WHERE record_id=?", (recs[0]["id"],))["n"] == 2


def test_duplicate_entry_from_id_switch_is_merged(tmp_path):
    db = Database(tmp_path / "x.db")
    rk = RecordKeeper(db, dedup_window_s=60)
    rk.on_crossing(1, "s", 1, "entry", "forward", "L1", 10.0, "car", _plate("AB12CDE"), None)
    # same plate already known -> merged immediately
    rk.on_crossing(1, "s", 2, "entry", "forward", "L1", 12.0, "car", _plate("AB12CDE"), None)
    assert db.search_records()["total"] == 1
    # plate only known after finalisation -> merged then, duplicate event removed
    rk.on_crossing(1, "s", 3, "entry", "forward", "L1", 14.0, "car", None, None)
    assert db.search_records()["total"] == 2
    rk.on_plate_final(1, "s", 3, _plate("AB12CDE"), "car", None)
    assert db.search_records()["total"] == 1


def test_unread_plate_stays_flagged(tmp_path):
    db = Database(tmp_path / "x.db")
    rk = RecordKeeper(db)
    rk.on_crossing(1, "s", 1, "entry", "forward", "L1", 10.0, "car", None, {"vehicle_image": "v.jpg"})
    rk.on_plate_final(1, "s", 1, None, "car", None)
    r = db.search_records()["items"][0]
    assert r["plate"] is None and r["needs_review"] == 1 and r["vehicle_image"] == "v.jpg"


def test_search_filters_and_stats(tmp_path):
    db = Database(tmp_path / "x.db")
    rk = RecordKeeper(db)
    now = time.time()
    rk.on_crossing(1, "s", 1, "entry", "forward", "L1", now, "car", _plate("AB12CDE"), None)
    rk.on_crossing(1, "s", 2, "entry", "forward", "L1", now, "truck", _plate("ZZ99ZZZ", review=True), None)
    rk.on_crossing(1, "s", 2, "exit", "backward", "L1", now + 5, "truck", _plate("ZZ99ZZZ"), None)
    assert db.search_records(plate="ab12")["total"] == 1
    assert db.search_records(status="inside")["total"] == 1
    assert db.search_records(status="exited")["total"] == 1
    assert db.search_records(review=True)["total"] == 1
    db.insert("detections", {"camera_id": 1, "track_id": 1, "session": "s", "first_seen": now, "last_seen": now})
    db.insert("speeds", {"ts": now, "speed_kmh": 72.0, "method": "single", "reliable": 1, "confidence": 0.9})
    db.insert("speeds", {"ts": now, "speed_kmh": 40.0, "method": "single", "reliable": 1, "confidence": 0.9})
    db.insert("speeds", {"ts": now, "speed_kmh": None, "pixel_speed": 80, "method": "uncalibrated", "reliable": 0})
    day0 = now - 3600
    s = db.stats(day0, now + 3600, speed_limit=50)
    assert s["entries"] == 2 and s["exits"] == 1 and s["present"] == 1 and s["total_vehicles"] == 1
    assert s["avg_speed_kmh"] == 56.0 and s["over_limit"] == 1 and s["unreliable_speed_measurements"] == 1


def test_backup_on_demand_and_retention(tmp_path):
    db = Database(tmp_path / "x.db")
    db.add_camera("c", "webcam", "0")
    for _ in range(4):
        db.backup(tmp_path / "bk", keep=2)
    files = sorted((tmp_path / "bk").glob("anpr-*.db"))
    assert len(files) == 2
    copy = Database(files[-1])
    assert len(copy.list_cameras()) == 1


def test_backup_scheduler_writes_backup(tmp_path):
    db = Database(tmp_path / "x.db")
    sch = BackupScheduler(db, tmp_path / "bk", interval_hours=0.0001, keep=3)
    sch.start()
    for _ in range(50):
        if list((tmp_path / "bk").glob("anpr-*.db")):
            break
        time.sleep(0.1)
    sch.stop()
    assert list((tmp_path / "bk").glob("anpr-*.db"))


def test_dual_camera_matching(tmp_path):
    db = Database(tmp_path / "x.db")
    a = db.add_camera("A", "rtsp", "rtsp://a")
    b = db.add_camera("B", "rtsp", "rtsp://b")
    db.insert("camera_pairs", {"camera_a": a, "camera_b": b, "distance_m": 500.0, "max_travel_s": 600})
    db.insert("detections", {"camera_id": a, "track_id": 1, "session": "s", "first_seen": 0, "last_seen": 0,
                             "pass_ts": 1000.0, "plate": "AB12CDE", "plate_confidence": 0.9, "needs_review": 0})
    m = DualCameraMatcher(db)
    res = m.on_detection(b, "AB12CDE", 1030.0, 0.8)  # 500 m in 30 s = 60 km/h
    assert len(res) == 1 and res[0][1].speed_kmh == 60.0
    assert db.one("SELECT * FROM speeds")["method"] == "dual"
    assert m.on_detection(b, "OTHER12", 1030.0, 0.8) == []
