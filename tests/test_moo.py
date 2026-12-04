import numpy as np
import pytest

pytest.importorskip("pymoo")

from naboo import moo
from naboo.chance_constraint import chance_constraint
from naboo.cli import main
from naboo.maps import load_map
from naboo.model import CartesianPoint


def test_edge_risk_matches_reference():
    mapa = load_map(5, "mission")
    er = moo.EdgeRisk(mapa.areas_n_inf, 1.0)
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-15, 15, 40), rng.uniform(-15, 15, 40)
    ref = [sum(chance_constraint(CartesianPoint(x, y), a, 1.0) for a in mapa.areas_n_inf) for x, y in zip(xs, ys)]
    assert np.allclose(er.per_point(xs, ys), ref, atol=1e-12)


def test_decode_matches_subject():
    from naboo.genetic import Gene, Subject

    spec = moo.MooSpec(map_id=5)
    rng = np.random.default_rng(1)
    T = 7
    a, e = rng.uniform(-2, 2, 25), rng.uniform(-3, 3, 25)
    x = np.concatenate([a, e, [T]])
    s = Subject(px0=0.0, py0=0.0, dna=[Gene(a[i], e[i]) for i in range(T)])
    s.decode()
    xs, ys, Tv = moo.decode(x[None], spec, (0.0, 0.0))
    assert Tv[0] == T
    assert np.allclose(np.column_stack([xs[0, :T + 1], ys[0, :T + 1]]), s.get_route())


def test_nsga2_smoke_and_determinism():
    spec = moo.MooSpec(map_id=5, max_evaluations=1000, pop_size=50)
    a, b = moo.run_nsga2(spec), moo.run_nsga2(spec)
    assert a["front"] == b["front"]
    assert a["evaluations"] <= 1000 + spec.pop_size
    for s in a["front"]:
        assert np.hypot(s["route"][-1][0], s["route"][-1][1] + 10) <= 2.0 + 1e-9
    L = [s["length"] for s in a["front"]]
    R = [s["risk"] for s in a["front"]]
    assert L == sorted(L) and all(R[i] > R[i + 1] for i in range(len(R) - 1))


def test_cli_moo(tmp_path):
    assert main(["moo", "--maps", "5", "--evaluations", "500", "--pop-size", "25", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "summary.csv").exists()
