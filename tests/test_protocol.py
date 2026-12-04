import json
import math

import pandas as pd

from naboo import protocol
from naboo.analysis import load_results, summarize, wilson_interval, write_report
from naboo.cli import main
from naboo.experiment import RunSpec, build_specs, label_run, parse_ranges, run_batch, run_one
from naboo.model import CartesianPoint


def test_seed_is_stable_and_unique():
    # golden value: protects against accidental protocol changes (sha256 based, not hash())
    assert protocol.run_seed("C", 27, 1) == 11047201590842881765
    seeds = {protocol.run_seed(m, i, e) for m in "ACF" for i in range(50) for e in (1, 2, 3)}
    assert len(seeds) == 3 * 50 * 3


def test_protocol_constants_match_the_paper():
    assert protocol.N_MAPS == 50 and protocol.GOAL_RADIUS == 2.0 and protocol.PAPER_TIME_LIMIT_S == 180
    for mode, ref in protocol.PAPER_TABLE_II.items():
        assert math.isclose(sum(ref.values()), 100.0), mode


def test_parse_ranges():
    assert parse_ranges("0-2,7,10-11") == [0, 1, 2, 7, 10, 11]


def test_label_run():
    goal = CartesianPoint(0.0, -10.0)
    ok = [0.0, 0, 0, 0, 3, 5.0]
    assert label_run("mission", ok, (0.0, -9.0), goal) == "feasible"
    assert label_run("mission", ok, (0.0, -7.0), goal) == "infeasible_distance"
    assert label_run("mission", [0, 2, 0, 0, 3, 5.0], (0.0, -10.0), goal) == "infeasible_obstacle"
    assert label_run("emergency", [0, 0, 0, 0, 3, 5.0, 1], (9, 9), goal) == "feasible"
    assert label_run("emergency", [0, 0, 0, 0, 3, 5.0, -3], (9, 9), goal) == "infeasible_zone"


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(46, 50)  # 92 %
    assert 81 < lo < 82 and 96 < hi < 97
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_run_is_reproducible_and_json_serialisable():
    spec = RunSpec("C", 0, 1, max_evaluations=800)
    a, b = run_one(spec), run_one(spec)
    for key in ("seed", "evaluations", "label", "best"):
        assert a[key] == b[key]
    strip = lambda r: [(p["eval"], p["fitness"]) for p in r["progress"]]
    assert strip(a) == strip(b)
    json.dumps(a)
    assert a["evaluations"] == 800


def test_batch_resume_and_report(tmp_path):
    specs = build_specs(["C", "EMC"], [0, 1], [1], max_evaluations=400)
    assert run_batch(specs, tmp_path, log=lambda *_: None) == (4, 0, 0)
    assert run_batch(specs, tmp_path, log=lambda *_: None) == (0, 4, 0)  # nothing recomputed

    df = load_results(tmp_path)
    assert len(df) == 4 and set(df["mode"]) == {"C", "EMC"}
    assert set(summarize(df)["mode"]) == {"C", "EMC"}
    write_report(tmp_path)
    assert (tmp_path / "table.md").exists() and (tmp_path / "summary.csv").exists()


def test_deadline_stops_launching_runs(tmp_path):
    specs = build_specs(["C"], range(5), [1], max_evaluations=300)
    done, _, remaining = run_batch(specs, tmp_path, deadline_s=0.0, log=lambda *_: None)
    assert done == 0 and remaining == 5


def test_parallel_workers_give_identical_results(tmp_path):
    specs = build_specs(["C"], [0, 1], [1], max_evaluations=300)
    run_batch(specs, tmp_path / "seq", workers=1, log=lambda *_: None)
    run_batch(specs, tmp_path / "par", workers=2, log=lambda *_: None)
    drop = ["wall_time_s", "first_feasible_time_s"]
    a, b = load_results(tmp_path / "seq"), load_results(tmp_path / "par")
    pd.testing.assert_frame_equal(a.drop(columns=drop), b.drop(columns=drop))


def test_cli_run_and_report(tmp_path, capsys):
    out = str(tmp_path / "r")
    assert main(["run", "--modes", "C", "--maps", "0-1", "--evaluations", "300", "--out", out]) == 0
    assert main(["report", out]) == 0
    assert "| C |" in capsys.readouterr().out


def test_cli_time_limit_alone_disables_the_evaluation_budget(tmp_path):
    out = str(tmp_path / "t")
    main(["run", "--modes", "C", "--maps", "0", "--time-limit", "0.3", "--out", out])
    r = json.load(open(next((tmp_path / "t" / "C").glob("*.json"))))
    assert r["spec"]["max_evaluations"] is None and r["spec"]["max_time_s"] == 0.3
