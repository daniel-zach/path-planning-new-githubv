"""The vectorised obstacle counter must be *identical* to the reference ray-casting code."""

import random

import pytest

from naboo.geometry_fast import ObstacleField
from naboo.maps import N_MAPS, load_map
from naboo.model import CartesianPoint
from naboo.utils import point_in_polygon, segment_in_polygon


def reference_count(polygons, xs, ys):
    pts = [CartesianPoint(x, y) for x, y in zip(xs, ys)]
    total = 0
    for w1, w2 in zip(pts[:-1], pts[1:]):
        for poly in polygons:
            total += point_in_polygon(w1, poly)
            total += segment_in_polygon(w1, w2, poly)
    return total


def random_polygon(rng, n, lo, hi, grid):
    def coord():
        v = rng.uniform(lo, hi)
        return float(round(v)) if grid else v

    return [CartesianPoint(coord(), coord()) for _ in range(n)]


@pytest.mark.parametrize("grid", [False, True], ids=["continuous", "integer-grid-degenerate"])
def test_random_polygons_and_routes(grid):
    # integer-grid inputs make collinear / on-vertex / horizontal-edge cases frequent
    rng = random.Random(7 if grid else 11)
    for _ in range(150):
        polys = [random_polygon(rng, rng.choice([3, 4, 5, 6]), -4, 4, grid) for _ in range(rng.randint(1, 6))]
        field = ObstacleField(polys)
        n = rng.randint(2, 12)
        xs = [float(round(rng.uniform(-5, 5))) if grid else rng.uniform(-5, 5) for _ in range(n)]
        ys = [float(round(rng.uniform(-5, 5))) if grid else rng.uniform(-5, 5) for _ in range(n)]
        assert field.count(xs, ys) == reference_count(polys, xs, ys)


@pytest.mark.parametrize("map_id", range(0, N_MAPS, 7))
def test_real_maps_inflated_areas(map_id):
    rng = random.Random(map_id)
    mapa = load_map(map_id, "mission")
    field = ObstacleField(mapa.areas_n_inf)
    for _ in range(20):
        n = rng.randint(2, 26)
        xs = [rng.uniform(-3, 8) for _ in range(n)]
        ys = [rng.uniform(-14, 2) for _ in range(n)]
        assert field.count(xs, ys) == reference_count(mapa.areas_n_inf, xs, ys)


def test_empty_field_and_single_point():
    assert ObstacleField([]).count([0.0, 1.0], [0.0, 1.0]) == 0
    square = [CartesianPoint(0, 0), CartesianPoint(0, 2), CartesianPoint(2, 2), CartesianPoint(2, 0)]
    assert ObstacleField([square]).count([1.0], [1.0]) == 0  # no segment -> nothing tested


def test_last_waypoint_is_only_a_segment_end():
    # Same semantics as the original code: the final waypoint is not tested as a point.
    square = [CartesianPoint(0, 0), CartesianPoint(0, 2), CartesianPoint(2, 2), CartesianPoint(2, 0)]
    f = ObstacleField([square])
    assert f.count([5.0, 1.0], [5.0, 1.0]) == 1  # segment (5,5)->(1,1) crosses the square
    assert f.count([1.0, 1.1], [1.0, 1.1]) == 1  # first point inside, segment stays inside


def test_polygon_needs_three_vertices():
    with pytest.raises(ValueError):
        ObstacleField([[CartesianPoint(0, 0), CartesianPoint(1, 1)]])
