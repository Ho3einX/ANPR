"""Geometry for entry/exit lines and zones.

Coordinates are normalised (0..1 of frame width/height) so a configuration
drawn on a snapshot keeps working if the stream resolution changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

Point = tuple[float, float]


def side_of_line(p1: Point, p2: Point, pt: Point) -> float:
    """Signed distance-like value: >0 on the left of p1->p2 (image coords, y down)."""
    return (p2[0] - p1[0]) * (pt[1] - p1[1]) - (p2[1] - p1[1]) * (pt[0] - p1[0])


def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
    d1 = side_of_line(b1, b2, a1)
    d2 = side_of_line(b1, b2, a2)
    d3 = side_of_line(a1, a2, b1)
    d4 = side_of_line(a1, a2, b2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def point_in_polygon(pt: Point, poly: list[Point]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


@dataclass
class Line:
    """A counting line. Crossing from the negative to the positive side is
    direction "forward"; ``entry_direction`` says which direction means entry
    ("forward" or "backward"). ``mode`` can restrict it to entry-only or
    exit-only lines (e.g. a gate camera that only sees vehicles coming in)."""

    id: str
    p1: Point
    p2: Point
    name: str = ""
    entry_direction: str = "forward"
    mode: str = "both"  # both | entry | exit

    @classmethod
    def from_dict(cls, d: dict) -> "Line":
        return cls(id=str(d.get("id", "L1")), p1=tuple(d["p1"]), p2=tuple(d["p2"]), name=d.get("name", ""),
                   entry_direction=d.get("entry_direction", "forward"), mode=d.get("mode", "both"))


@dataclass
class Zone:
    """A polygon representing the monitored area: moving in = entry, out = exit."""

    id: str
    points: list[Point] = field(default_factory=list)
    name: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Zone":
        return cls(id=str(d.get("id", "Z1")), points=[tuple(p) for p in d["points"]], name=d.get("name", ""))
