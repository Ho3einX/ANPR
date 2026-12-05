"""Turns track positions into de-duplicated entry/exit events.

Per track we remember the last *confident* side of every line (points within
``hysteresis`` of a line are ignored, so jitter on the line never toggles) and
whether the track is inside each zone. A track produces at most one entry and
one exit event while it stays visible; ID re-assignments for the same plate
are handled later by the record logic (plate-based merge).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .zones import Line, Point, Zone, point_in_polygon, side_of_line


@dataclass
class CrossingEvent:
    track_id: int
    type: str  # entry | exit
    direction: str  # forward | backward | in | out
    source_id: str  # line or zone id
    ts: float
    point: Point


@dataclass
class _TrackMemory:
    sides: dict[str, int] = field(default_factory=dict)
    last_pt: Point | None = None
    in_zone: dict[str, bool] = field(default_factory=dict)
    emitted: set[str] = field(default_factory=set)  # 'entry' / 'exit'
    last_ts: float = 0.0


class EntryExitDetector:
    def __init__(self, lines: list[dict] | None = None, zones: list[dict] | None = None,
                 hysteresis: float = 0.004, forget_after_s: float = 30.0):
        self.lines = [Line.from_dict(l) for l in (lines or [])]
        self.zones = [Zone.from_dict(z) for z in (zones or [])]
        self.hyst = hysteresis
        self.forget_after = forget_after_s
        self.mem: dict[int, _TrackMemory] = {}

    @property
    def configured(self) -> bool:
        return bool(self.lines or self.zones)

    def update(self, track_id: int, pt: Point, ts: float) -> list[CrossingEvent]:
        m = self.mem.setdefault(track_id, _TrackMemory())
        events: list[CrossingEvent] = []
        for ln in self.lines:
            length = math.dist(ln.p1, ln.p2) or 1e-9
            d = side_of_line(ln.p1, ln.p2, pt) / length
            if abs(d) < self.hyst:
                continue  # too close to the line to decide
            # only count crossings within the segment's extent (projection 0..1, with margin)
            vx, vy = ln.p2[0] - ln.p1[0], ln.p2[1] - ln.p1[1]
            t = ((pt[0] - ln.p1[0]) * vx + (pt[1] - ln.p1[1]) * vy) / (length ** 2)
            s = 1 if d > 0 else -1
            prev = m.sides.get(ln.id)
            m.sides[ln.id] = s
            if prev is None or prev == s or not (-0.05 <= t <= 1.05):
                continue
            direction = "forward" if (prev < 0 < s) else "backward"
            etype = "entry" if direction == ln.entry_direction else "exit"
            if ln.mode != "both" and ln.mode != etype:
                continue
            ev = self._emit(m, track_id, etype, direction, ln.id, ts, pt)
            if ev:
                events.append(ev)
        for z in self.zones:
            inside = point_in_polygon(pt, z.points)
            prev = m.in_zone.get(z.id)
            m.in_zone[z.id] = inside
            if prev is None or prev == inside:
                continue
            etype = "entry" if inside else "exit"
            ev = self._emit(m, track_id, etype, "in" if inside else "out", z.id, ts, pt)
            if ev:
                events.append(ev)
        m.last_pt, m.last_ts = pt, ts
        return events

    @staticmethod
    def _emit(m: _TrackMemory, tid, etype, direction, src, ts, pt) -> CrossingEvent | None:
        if etype in m.emitted:
            return None  # de-duplicate: one entry and one exit per visible track
        m.emitted.add(etype)
        return CrossingEvent(tid, etype, direction, src, ts, pt)

    def forget(self, track_id: int) -> None:
        self.mem.pop(track_id, None)

    def gc(self, now: float) -> None:
        for tid in [t for t, m in self.mem.items() if now - m.last_ts > self.forget_after]:
            del self.mem[tid]
