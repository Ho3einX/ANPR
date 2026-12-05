"""Tracking -> events -> plates -> records -> speed, through the real CameraProcessor
(with scripted detections and fake plate/OCR models)."""
import cv2
import numpy as np
import pytest

from anpr.db.database import Database
from anpr.pipeline.processor import CameraProcessor
from test_speed import CAL, H_W2I, H, W

FPS = 10.0
SPEED_KMH = 54.0


def scripted(world_y0, kmh, t_end):
    v = kmh / 3.6

    def script(det):
        t = det.ts
        if t > t_end:
            return np.zeros((0, 6), np.float32)
        p = cv2.perspectiveTransform(np.array([[[3.5, world_y0 + v * t]]], np.float32), H_W2I)[0, 0]
        x, y = float(p[0]), float(p[1])
        return np.array([[x - 110, y - 180, x + 110, y, 0.9, 2]], np.float32)

    return script


@pytest.fixture
def frame():
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, (H, W, 3), dtype=np.uint8)  # textured => sharp crops


def make_processor(tmp_path, settings, fake_models, calibration=True, lines=None):
    db = Database(tmp_path / "p.db")
    cid = db.add_camera("cam", "file", "x", lines=lines if lines is not None else
                        [{"id": "L1", "p1": [0.1, 0.7], "p2": [0.9, 0.7], "entry_direction": "backward"}],
                        calibration={"image_points": CAL.image_points.tolist(),
                                     "world_points": CAL.world_points.tolist()} if calibration else {})
    events = []
    p = CameraProcessor(db.get_camera(cid), settings, db, fake_models, emit=events.append, processing_fps=FPS)
    return p, db, events


def run(p, fake_models, frame, seconds):
    for i in range(int(seconds * FPS)):
        t = i / FPS
        fake_models._v.ts = t
        p.process(frame, 1000.0 + t)
    p.finalize_all()


def test_vehicle_driving_away_creates_entry_record_with_plate_and_speed(tmp_path, settings, fake_models, frame):
    # world y grows away from the camera => image y decreases => crossing y=0.7 upwards ("backward" = entry)
    fake_models._v.script = scripted(-6.0, SPEED_KMH, t_end=3.0)
    p, db, events = make_processor(tmp_path, settings, fake_models)
    run(p, fake_models, frame, 6.0)

    ev = db.query("SELECT * FROM events")
    assert [e["type"] for e in ev] == ["entry"]
    assert ev[0]["plate"] == "AB12CDE"
    det = db.one("SELECT * FROM detections")
    assert det["plate"] == "AB12CDE" and det["needs_review"] == 0 and det["category"] == "car"
    assert det["plate_image"] and det["plate_image_enhanced"] and det["vehicle_image"]
    for k in ("plate_image", "plate_image_enhanced", "vehicle_image"):
        assert (settings.images_dir / det[k]).exists()
    sp = db.one("SELECT * FROM speeds")
    assert sp["method"] == "single" and sp["reliable"] == 1
    assert sp["speed_kmh"] == pytest.approx(SPEED_KMH, rel=0.03)
    rec = db.one("SELECT * FROM records")
    assert rec["plate"] == "AB12CDE" and rec["entry_ts"] is not None and rec["exit_ts"] is None
    assert rec["speed_kmh"] == pytest.approx(SPEED_KMH, rel=0.03)
    assert {e["type"] for e in events} >= {"event", "detection", "speed"}


def test_uncalibrated_camera_marks_speed_unreliable(tmp_path, settings, fake_models, frame):
    fake_models._v.script = scripted(-6.0, SPEED_KMH, t_end=3.0)
    p, db, _ = make_processor(tmp_path, settings, fake_models, calibration=False)
    run(p, fake_models, frame, 6.0)
    sp = db.one("SELECT * FROM speeds")
    assert sp["method"] == "uncalibrated" and sp["speed_kmh"] is None and sp["reliable"] == 0
    assert db.one("SELECT speed_kmh FROM records")["speed_kmh"] is None


def test_unreadable_plate_is_flagged_not_invented(tmp_path, settings, fake_models, frame):
    fake_models._o.text, fake_models._o.conf = "", 0.0
    fake_models._v.script = scripted(-6.0, SPEED_KMH, t_end=3.0)
    p, db, _ = make_processor(tmp_path, settings, fake_models)
    run(p, fake_models, frame, 6.0)
    det = db.one("SELECT * FROM detections")
    assert det["plate"] is None and det["needs_review"] == 1 and det["review_reasons"] == "no_plate_read"
    rec = db.one("SELECT * FROM records")
    assert rec["plate"] is None and rec["needs_review"] == 1


def test_no_duplicate_event_while_vehicle_visible(tmp_path, settings, fake_models, frame):
    fake_models._v.script = scripted(-6.0, SPEED_KMH, t_end=3.0)
    lines = [{"id": "L1", "p1": [0.1, 0.7], "p2": [0.9, 0.7], "entry_direction": "backward"},
             {"id": "L2", "p1": [0.1, 0.6], "p2": [0.9, 0.6], "entry_direction": "backward"}]
    p, db, _ = make_processor(tmp_path, settings, fake_models, lines=lines)
    run(p, fake_models, frame, 6.0)
    assert db.one("SELECT COUNT(*) n FROM events")["n"] == 1  # two lines, one vehicle => one entry


def test_annotated_frame_is_downscaled(tmp_path, settings, fake_models, frame):
    fake_models._v.script = scripted(-6.0, SPEED_KMH, t_end=3.0)
    p, _, _ = make_processor(tmp_path, settings, fake_models)
    fake_models._v.ts = 0.5
    out = p.process(frame, 1000.5)
    assert out.shape[1] == settings.stream_max_width
