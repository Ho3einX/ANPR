"""Speed math verified against synthetic calibration data with known ground truth."""
import cv2
import numpy as np
import pytest

from anpr.speed.calibration import Calibration, image_to_world
from anpr.speed.estimator import SingleCameraSpeed, dual_camera_speed, fit_velocity

W, H = 1920, 1080
# A road segment 7 m wide and 30 m long, seen in perspective (far end narrower).
WORLD = np.array([[0, 0], [7, 0], [7, 30], [0, 30]], float)
IMAGE_PX = np.array([[560, 1000], [1360, 1000], [1060, 420], [860, 420]], float)
CAL = Calibration(IMAGE_PX / [W, H], WORLD)
H_W2I = cv2.getPerspectiveTransform(WORLD.astype(np.float32), IMAGE_PX.astype(np.float32))


def track_samples(speed_kmh, fps=10.0, lane_x=3.5, start_y=-5.0, seconds=6.0, noise_px=0.0, seed=0):
    """Ground-contact points of a vehicle driving along the road at constant speed."""
    rng = np.random.default_rng(seed)
    v = speed_kmh / 3.6
    out = []
    for i in range(int(seconds * fps)):
        t = i / fps
        world = np.array([[[lane_x, start_y + v * t]]], np.float32)
        px = cv2.perspectiveTransform(world, H_W2I)[0, 0] + rng.normal(0, noise_px, 2)
        out.append((1000.0 + t, float(px[0]), float(px[1])))
    return out


def test_homography_round_trip():
    Hm = CAL.homography(W, H)
    w = image_to_world(Hm, IMAGE_PX)
    assert np.allclose(w, WORLD, atol=1e-3)


@pytest.mark.parametrize("kmh", [20, 50, 90, 130])
def test_single_camera_exact_speeds(kmh):
    est = SingleCameraSpeed(CAL)
    r = est.estimate(track_samples(kmh), W, H)
    assert r.method == "single" and r.reliable
    assert r.speed_kmh == pytest.approx(kmh, rel=0.01)


@pytest.mark.parametrize("kmh", [30, 60, 100])
def test_single_camera_with_pixel_noise(kmh):
    est = SingleCameraSpeed(CAL)
    r = est.estimate(track_samples(kmh, noise_px=2.0, seed=kmh), W, H)
    assert r.speed_kmh == pytest.approx(kmh, rel=0.05)


def test_only_samples_inside_measurement_zone_are_used():
    est = SingleCameraSpeed(CAL)
    samples = track_samples(50, start_y=-20, seconds=8)  # starts well before the zone
    norm = [(x / W, y / H) for _, x, y in samples]
    inside = sum(CAL.in_zone(p) for p in norm)
    r = est.estimate(samples, W, H)
    assert r.samples == inside < len(samples)
    assert r.speed_kmh == pytest.approx(50, rel=0.01)


def test_too_short_track_returns_none():
    est = SingleCameraSpeed(CAL, min_duration_s=0.5)
    assert est.estimate(track_samples(50, seconds=0.3), W, H) is None


def test_uncalibrated_never_reports_kmh():
    est = SingleCameraSpeed(None)
    r = est.estimate(track_samples(50), W, H)
    assert r.method == "uncalibrated" and r.speed_kmh is None and not r.reliable
    assert r.pixel_speed > 0 and r.confidence == 0.0


def test_stationary_vehicle_is_low_confidence():
    est = SingleCameraSpeed(CAL)
    r = est.estimate(track_samples(0.0, start_y=10, noise_px=1.0), W, H)
    assert r.speed_kmh < 3 and not r.reliable


def test_degenerate_calibration_rejected():
    with pytest.raises(ValueError):
        Calibration.from_dict({"image_points": [[0, 0], [1, 1], [0.5, 0.5], [0.2, 0.2]],
                               "world_points": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    assert Calibration.from_dict({}) is None
    assert Calibration.from_dict({"image_points": [[0, 0]], "world_points": [[0, 0]]}) is None


def test_fit_velocity_linear():
    t = np.arange(10, dtype=float)
    xy = np.stack([2 * t, 0 * t], axis=1)
    v, r2 = fit_velocity(t, xy)
    assert v == pytest.approx(2.0) and r2 == pytest.approx(1.0)


def test_dual_camera_speed():
    r = dual_camera_speed(1000.0, 100.0, 160.0, 0.9, 0.8)  # 1 km in 60 s
    assert r.speed_kmh == pytest.approx(60.0) and r.method == "dual" and r.confidence == 0.8 and r.reliable
    assert dual_camera_speed(1000, 100, 90, 0.9, 0.9) is None  # wrong order
    assert dual_camera_speed(1000, 100, 100 + 9999, 0.9, 0.9, max_travel_s=600) is None
    assert not dual_camera_speed(500, 0, 30, 0.3, 0.9).reliable
