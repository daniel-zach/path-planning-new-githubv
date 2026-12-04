"""Vectorised version of the obstacle penalty used by the GA fitness.

The reference implementation lives in :mod:`naboo.utils` (``point_in_polygon`` and
``segment_in_polygon``, plain Python loops - the code described in the paper).  It spends
>90 % of the GA runtime, so :class:`ObstacleField` re-implements *exactly the same
predicates* with numpy broadcasting.

Equivalence contract (enforced by ``tests/test_geometry_fast.py``): for any route,

    ObstacleField(areas).count(xs, ys) ==
        sum over consecutive waypoint pairs (w1, w2) and areas A of
            point_in_polygon(w1, A) + segment_in_polygon(w1, w2, A)

The floating point expressions are written with the same operand order as the scalar code
so results are bit-identical (including the degenerate collinear / on-vertex cases).
Note that, as in the original code, the *last* waypoint is only used as the end of a
segment, never as a tested point.
"""

import numpy as np

from naboo.utils import epsilon

_INF_SLOPE = 99999999.0  # same sentinel as naboo.utils.ray_intersects_segment


def _orientation(px, py, qx, qy, rx, ry):
    """Vectorised ``naboo.utils.orientation``: 0 collinear, 1 clockwise, 2 counter-clockwise."""
    val = (qy - py) * (rx - qx) - ((qx - px) * (ry - qy))
    return np.where(val == 0, 0, np.where(val > 0, 1, 2))


def _in_bbox(qx, qy, ax, ay, bx, by):
    """Vectorised ``naboo.utils.on_segment(p=A, q=Q, r=B)`` (bounding-box test)."""
    return (
        (qx <= np.maximum(ax, bx))
        & (qx >= np.minimum(ax, bx))
        & (qy <= np.maximum(ay, by))
        & (qy >= np.minimum(ay, by))
    )


class ObstacleField:
    """Pre-computed edge arrays for a list of polygons (lists of ``CartesianPoint``)."""

    def __init__(self, polygons):
        v1x, v1y, v2x, v2y, starts = [], [], [], [], []
        n_edges = 0
        for poly in polygons:
            n = len(poly)
            if n < 3:
                raise ValueError("a polygon needs at least 3 vertices")
            starts.append(n_edges)
            for i in range(n):  # circular pairs, as naboo.utils.pairwise_circle
                a, b = poly[i], poly[(i + 1) % n]
                v1x.append(a.x)
                v1y.append(a.y)
                v2x.append(b.x)
                v2y.append(b.y)
            n_edges += n

        self.n_polygons = len(polygons)
        self.n_edges = n_edges
        self.starts = np.asarray(starts, dtype=np.intp)

        self.v1x = np.asarray(v1x, dtype=np.float64)
        self.v1y = np.asarray(v1y, dtype=np.float64)
        self.v2x = np.asarray(v2x, dtype=np.float64)
        self.v2y = np.asarray(v2y, dtype=np.float64)

        # Edge oriented bottom -> top as in point_in_polygon (ties: A=v2, B=v1)
        v1_lower = self.v1y < self.v2y
        self.ax = np.where(v1_lower, self.v1x, self.v2x)
        self.ay = np.where(v1_lower, self.v1y, self.v2y)
        self.bx = np.where(v1_lower, self.v2x, self.v1x)
        self.by = np.where(v1_lower, self.v2y, self.v1y)
        self.min_x = np.minimum(self.ax, self.bx)
        self.max_x = np.maximum(self.ax, self.bx)

        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (self.by - self.ay) / (self.bx - self.ax)
        self.m_red = np.where(self.bx != self.ax, slope, _INF_SLOPE)

    # ------------------------------------------------------------------
    def _points_inside(self, px, py):
        """(S, P) bool: is point s inside polygon p (ray casting, odd crossings)."""
        px = px[:, None]
        py = py[:, None]

        shifted = (py == self.ay) | (py == self.by)
        py = np.where(shifted, py + epsilon, py)

        outside_y = (py < self.ay) | (py > self.by)
        right_of_edge = px >= self.max_x
        left_of_edge = px < self.min_x

        den = px - self.ax
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (py - self.ay) / den
        m_blue = np.where(den != 0, slope, _INF_SLOPE)

        crosses = ~outside_y & ~right_of_edge & (left_of_edge | (m_blue >= self.m_red))
        per_polygon = np.add.reduceat(crosses.astype(np.int32), self.starts, axis=1)
        return (per_polygon & 1).astype(bool)

    def _segments_hit(self, px, py, qx, qy):
        """(S, P) bool: does segment s intersect any edge of polygon p."""
        px, py, qx, qy = (a[:, None] for a in (px, py, qx, qy))
        ex1, ey1, ex2, ey2 = self.v1x, self.v1y, self.v2x, self.v2y

        o1 = _orientation(px, py, qx, qy, ex1, ey1)
        o2 = _orientation(px, py, qx, qy, ex2, ey2)
        o3 = _orientation(ex1, ey1, ex2, ey2, px, py)
        o4 = _orientation(ex1, ey1, ex2, ey2, qx, qy)

        hit = (o1 != o2) & (o3 != o4)
        hit |= (o1 == 0) & _in_bbox(ex1, ey1, px, py, qx, qy)
        hit |= (o2 == 0) & _in_bbox(ex2, ey2, px, py, qx, qy)
        hit |= (o3 == 0) & _in_bbox(px, py, ex1, ey1, ex2, ey2)
        hit |= (o4 == 0) & _in_bbox(qx, qy, ex1, ey1, ex2, ey2)
        return np.logical_or.reduceat(hit, self.starts, axis=1)

    # ------------------------------------------------------------------
    def count(self, xs, ys):
        """Obstacle penalty of the route whose states are ``(xs[i], ys[i])``.

        Returns an ``int``: number of (waypoint-in-area) + (segment-crosses-area) events.
        """
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        if self.n_polygons == 0 or len(xs) < 2:
            return 0
        px, py, qx, qy = xs[:-1], ys[:-1], xs[1:], ys[1:]
        inside = self._points_inside(px, py)
        hits = self._segments_hit(px, py, qx, qy)
        return int(inside.sum() + hits.sum())

    def points_blocked(self, xs, ys):
        """(S,) bool: point s lies inside any area."""
        return self._points_inside(np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)).any(axis=1)

    def segments_blocked(self, px, py, qx, qy):
        """(S,) bool: segment s crosses an area edge or has an endpoint inside an area."""
        px, py, qx, qy = (np.asarray(a, dtype=np.float64) for a in (px, py, qx, qy))
        inside = self._points_inside(px, py).any(axis=1) | self._points_inside(qx, qy).any(axis=1)
        return inside | self._segments_hit(px, py, qx, qy).any(axis=1)
