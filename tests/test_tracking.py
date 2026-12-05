import numpy as np
import pytest

from anpr.tracking.tracker import IoUTracker, Tracker, iou_matrix


def moving_boxes(n, step=8):
    for i in range(n):
        a = [100 + i * step, 100, 200 + i * step, 180, 0.9, 2]
        b = [600 - i * step, 300, 720 - i * step, 400, 0.85, 7]
        yield np.array([a, b], np.float32)


def test_bytetrack_keeps_ids_for_two_vehicles():
    tr = Tracker(fps=10)
    assert tr.backend == "bytetrack"
    ids = []
    for dets in moving_boxes(15):
        out = tr.update(dets)
        ids.append(tuple(sorted(int(t) for t in out[:, 4])))
    stable = [x for x in ids[3:] if len(x) == 2]
    assert stable and len(set(stable)) == 1  # same two IDs throughout
    out = tr.update(next(moving_boxes(1)))
    assert out.shape[1] == 7


def test_bytetrack_survives_short_occlusion():
    tr = Tracker(fps=10, lost_seconds=2)
    seen = []
    for i, dets in enumerate(moving_boxes(20)):
        d = dets[:1] if 8 <= i <= 10 else dets  # second vehicle hidden for 3 frames
        out = tr.update(d)
        seen.append({int(t[4]): int(t[6]) for t in out})
    truck_ids = {tid for frame in seen[3:8] for tid, c in frame.items() if c == 7}
    truck_ids_after = {tid for frame in seen[13:] for tid, c in frame.items() if c == 7}
    assert truck_ids and truck_ids == truck_ids_after


def test_iou_fallback_tracker():
    tr = IoUTracker()
    ids = set()
    for dets in moving_boxes(10, step=4):
        out = tr.update(dets)
        ids |= {int(t) for t in out[:, 4]}
    assert ids == {1, 2}


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], float)
    m = iou_matrix(a, b)
    assert m[0, 0] == pytest.approx(1.0) and 0.1 < m[0, 1] < 0.2 and m[0, 2] == 0
