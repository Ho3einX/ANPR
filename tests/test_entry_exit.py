from anpr.events.entry_exit import EntryExitDetector
from anpr.events.zones import point_in_polygon, segments_intersect

LINE = {"id": "L1", "p1": [0.1, 0.5], "p2": [0.9, 0.5], "entry_direction": "forward"}


def run(det, tid, ys, x=0.5, t0=0.0):
    out = []
    for i, y in enumerate(ys):
        out += det.update(tid, (x, y), t0 + i * 0.1)
    return out


def test_forward_crossing_is_entry():
    d = EntryExitDetector([LINE])
    ev = run(d, 1, [0.3, 0.4, 0.48, 0.55, 0.7])  # moving down the image
    assert [(e.type, e.direction) for e in ev] == [("entry", "forward")]


def test_backward_crossing_is_exit():
    d = EntryExitDetector([LINE])
    ev = run(d, 1, [0.8, 0.6, 0.45, 0.3])
    assert [(e.type, e.direction) for e in ev] == [("exit", "backward")]


def test_entry_direction_can_be_flipped():
    d = EntryExitDetector([{**LINE, "entry_direction": "backward"}])
    assert run(d, 1, [0.8, 0.3, 0.25])[0].type == "entry"


def test_jitter_on_line_does_not_duplicate():
    d = EntryExitDetector([LINE])
    ys = [0.3, 0.49, 0.51, 0.499, 0.502, 0.6, 0.45, 0.6, 0.4, 0.7]
    ev = run(d, 7, ys)
    assert sum(e.type == "entry" for e in ev) == 1  # dedup per track
    assert sum(e.type == "exit" for e in ev) <= 1


def test_crossing_outside_segment_ignored():
    d = EntryExitDetector([LINE])
    assert run(d, 1, [0.3, 0.7, 0.8], x=0.97) == []


def test_mode_entry_only():
    d = EntryExitDetector([{**LINE, "mode": "entry"}])
    assert run(d, 1, [0.8, 0.2, 0.15]) == []
    assert len(run(d, 2, [0.2, 0.8, 0.85])) == 1


def test_zone_in_and_out():
    z = {"id": "Z", "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}
    d = EntryExitDetector(zones=[z])
    ev = run(d, 3, [0.05, 0.1, 0.3, 0.5, 0.9, 0.95])
    assert [e.type for e in ev] == ["entry", "exit"]


def test_tracks_are_independent_and_forgettable():
    d = EntryExitDetector([LINE])
    assert len(run(d, 1, [0.3, 0.7, 0.75])) == 1
    assert len(run(d, 2, [0.3, 0.7, 0.75])) == 1
    d.forget(1)
    assert 1 not in d.mem
    d.gc(now=1000)
    assert d.mem == {}


def test_single_sample_jitter_across_line_is_ignored():
    d = EntryExitDetector([LINE], confirm_frames=2)
    # box bottom jumps across the line for one frame (occlusion) and back
    assert run(d, 1, [0.45, 0.47, 0.56, 0.46, 0.44]) == []
    ev = run(d, 1, [0.56, 0.6, 0.65], t0=1.0)
    assert [e.type for e in ev] == ["entry"] and ev[0].ts == 1.0  # timestamp of the first sample past the line


def test_geometry_helpers():
    assert segments_intersect((0, 0), (1, 1), (0, 1), (1, 0))
    assert not segments_intersect((0, 0), (1, 0), (0, 1), (1, 1))
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert point_in_polygon((0.5, 0.5), sq) and not point_in_polygon((1.5, 0.5), sq)
