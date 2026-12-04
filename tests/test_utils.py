from naboo.model import CartesianPoint, Mapa
from naboo.utils import point_in_polygon, segment_in_polygon

SQUARE = [CartesianPoint(0, 0), CartesianPoint(0, 2), CartesianPoint(2, 2), CartesianPoint(2, 0)]


def test_point_in_polygon_basic():
    assert point_in_polygon(CartesianPoint(1, 1), SQUARE)
    assert not point_in_polygon(CartesianPoint(3, 1), SQUARE)
    assert not point_in_polygon(CartesianPoint(-1, 1), SQUARE)


def test_point_level_with_a_vertex_does_not_crash():
    # Regression: the original code did `P.y += epsilon` on an immutable namedtuple
    # (AttributeError) whenever the point had exactly the ordinate of a vertex.
    assert point_in_polygon(CartesianPoint(1, 2), SQUARE) in (True, False)
    assert point_in_polygon(CartesianPoint(-1, 0), SQUARE) in (True, False)


def test_point_is_not_mutated():
    p = CartesianPoint(1.0, 2.0)
    point_in_polygon(p, SQUARE)
    assert p == CartesianPoint(1.0, 2.0)


def test_segment_in_polygon():
    assert segment_in_polygon(CartesianPoint(-1, 1), CartesianPoint(3, 1), SQUARE)
    assert not segment_in_polygon(CartesianPoint(-1, 5), CartesianPoint(3, 5), SQUARE)


def test_mapa_accepts_missing_areas():
    m = Mapa(CartesianPoint(0, 0), CartesianPoint(1, 1))
    assert m.areas_n == [] and m.areas_n_inf == [] and m.areas_b == []


def test_inflation_grows_the_area():
    m = Mapa(CartesianPoint(0, 0), CartesianPoint(1, 1), [SQUARE], inflation_rate=0.1)
    xs = [p.x for p in m.areas_n_inf[0]]
    assert max(xs) - min(xs) > 2.0
