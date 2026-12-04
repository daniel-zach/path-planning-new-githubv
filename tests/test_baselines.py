import numpy as np
import pytest

from naboo import baselines
from naboo.cli import main
from naboo.geometry_fast import ObstacleField
from naboo.maps import load_map
from naboo.utils import point_in_polygon


def test_field_points_blocked_matches_reference():
    mapa = load_map(5, "mission")
    field = ObstacleField(mapa.areas_n_inf)
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-8, 8, 200), rng.uniform(-12, 3, 200)
    ref = [any(point_in_polygon(type(mapa.origin)(x, y), a) for a in mapa.areas_n_inf) for x, y in zip(xs, ys)]
    assert list(field.points_blocked(xs, ys)) == ref


def test_astar_feasible():
    pytest.importorskip("networkx")
    r = baselines.run_one(baselines.BaselineSpec("astar", 5))
    assert r["feasible"]
    assert np.hypot(r["route"][-1][0], r["route"][-1][1] + 10) <= 2.0
    assert r["length"] >= 10.0


def test_rrtstar_deterministic():
    spec = baselines.BaselineSpec("rrtstar", 5, max_checks=800)
    a, b = baselines.run_one(spec), baselines.run_one(spec)
    assert a["route"] == b["route"]
    assert a["feasible"]


def test_cli_baselines_and_compare(tmp_path):
    pytest.importorskip("networkx")
    algos = ["astar", "rrtstar"]
    out = tmp_path / "b"
    assert main(["baselines", "--maps", "5", "--checks", "500", "--algos", *algos, "--out", str(out)]) == 0
    assert main(["compare", "--baselines", str(out), "--out", str(tmp_path / "c")]) == 0
    assert (tmp_path / "c" / "comparison.md").exists()
