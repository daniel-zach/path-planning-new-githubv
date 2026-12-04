"""Command line interface: ``naboo run | report | modes``  (also ``python -m naboo``)."""

import argparse
import sys
import time
from pathlib import Path

from naboo import protocol
from naboo.experiment import build_specs, parse_ranges, run_batch
from naboo.params import MODES, SCENARIO

PAPER_MODES = ["A", "C", "F", "EMC"]


def _add_run(sub):
    p = sub.add_parser("run", help="run the GA over modes x maps x executions")
    p.add_argument("--modes", nargs="+", default=PAPER_MODES, choices=sorted(MODES),
                   help="parameter sets (default: the paper's A C F + emergency EMC)")
    p.add_argument("--maps", default="0-49", help="map ids, e.g. '0-49' or '0-4,27' (default: all 50)")
    p.add_argument("--execs", default="1", help="execution ids, e.g. '1' or '1-5' (paper: 1)")
    p.add_argument("--evaluations", type=int, default=protocol.DEFAULT_EVALUATIONS,
                   help="budget per run in fitness evaluations (default %(default)s); 0 = unlimited")
    p.add_argument("--time-limit", type=float, default=None,
                   help="wall-clock limit per run in seconds (paper: 180). Implies no evaluation "
                        "budget unless --evaluations is also given explicitly")
    p.add_argument("--out", default="runs/default", help="output directory (one JSON per run)")
    p.add_argument("--workers", type=int, default=1, help="parallel processes (default 1)")
    p.add_argument("--base-seed", default=protocol.BASE_SEED)
    p.add_argument("--deadline", type=float, default=None,
                   help="stop starting new runs after this many seconds; rerun to resume")
    p.add_argument("--no-resume", action="store_true", help="recompute runs that already have a file")
    p.add_argument("--reference-geometry", action="store_true",
                   help="use the slow plain-python ray casting (identical results)")


def _add_report(sub):
    p = sub.add_parser("report", help="aggregate run files into the paper's tables")
    p.add_argument("runs", help="directory written by 'naboo run'")
    p.add_argument("--out", default=None, help="where to write summary.csv / table.md (default: runs dir)")


def _add_study(sub):
    p = sub.add_parser("study", help="paired variant studies: ablation | constraint | population")
    p.add_argument("name", choices=["ablation", "constraint", "population"])
    p.add_argument("--modes", nargs="+", default=["A", "F"], choices=sorted(MODES))
    p.add_argument("--maps", default="0-49")
    p.add_argument("--execs", default="1")
    p.add_argument("--evaluations", type=int, default=protocol.DEFAULT_EVALUATIONS)
    p.add_argument("--configs", nargs="+", default=["penalty+restart", "rules+immigrants"],
                   help="population study: configurations to sweep (see naboo.study.CONFIGS)")
    p.add_argument("--out", default=None, help="default: runs/<name>")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--deadline", type=float, default=None)
    p.add_argument("--report-only", action="store_true")


def _add_moo(sub):
    p = sub.add_parser("moo", help="NSGA-II (pymoo): minimise route length x collision risk")
    p.add_argument("--maps", default="0-49")
    p.add_argument("--execs", default="1")
    p.add_argument("--evaluations", type=int, default=protocol.DEFAULT_EVALUATIONS)
    p.add_argument("--pop-size", type=int, default=100)
    p.add_argument("--sigma", type=float, default=1.0, help="position std-dev (m) of the risk model")
    p.add_argument("--out", default="runs/moo")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--plots", action="store_true", help="save a front + routes figure per run")


def _add_baselines(sub):
    p = sub.add_parser("baselines", help="A* (networkx) and RRT* reference planners")
    p.add_argument("--algos", nargs="+", default=["astar", "rrtstar"], choices=["astar", "rrtstar"])
    p.add_argument("--maps", default="0-49")
    p.add_argument("--execs", default="1")
    p.add_argument("--resolution", type=float, default=0.25, help="A* grid step (m)")
    p.add_argument("--checks", type=int, default=protocol.DEFAULT_EVALUATIONS, help="RRT* motion-check budget")
    p.add_argument("--rrt-range", type=float, default=2.0, help="RRT* max edge length (m)")
    p.add_argument("--out", default="runs/baselines")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-resume", action="store_true")


def _add_compare(sub):
    p = sub.add_parser("compare", help="table GA vs NSGA-II vs A* vs RRT* from existing run folders")
    p.add_argument("--baselines", default="runs/baselines")
    p.add_argument("--ga", default=None, help="folder of `naboo run` (e.g. runs/default)")
    p.add_argument("--ga-modes", nargs="+", default=["C"], choices=["A", "C", "F"])
    p.add_argument("--moo", default=None, help="folder of `naboo moo`")
    p.add_argument("--out", default="runs/comparison")
    p.add_argument("--plots", action="store_true", help="route overlay PNG per map")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="naboo", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_run(sub)
    _add_report(sub)
    _add_study(sub)
    _add_moo(sub)
    _add_baselines(sub)
    _add_compare(sub)
    sub.add_parser("modes", help="list the parameter sets")
    args = parser.parse_args(argv)

    if args.cmd == "modes":
        for name, p in MODES.items():
            costs = {k: v for k, v in p.items() if k.startswith("C_") or k == "population_size"}
            print(f"{name:4} {SCENARIO[name]:9} {costs}")
        return 0

    if args.cmd == "run":
        evals = args.evaluations or None
        if args.time_limit is not None and "--evaluations" not in (argv if argv is not None else sys.argv):
            evals = None  # paper-style run: time limit only
        specs = build_specs(
            args.modes, parse_ranges(args.maps), parse_ranges(args.execs),
            max_evaluations=evals, max_time_s=args.time_limit,
            base_seed=args.base_seed, fast_geometry=not args.reference_geometry,
        )
        t0 = time.time()
        done, skipped, remaining = run_batch(
            specs, Path(args.out), workers=args.workers,
            resume=not args.no_resume, deadline_s=args.deadline,
        )
        print(f"done={done} skipped(existing)={skipped} remaining={remaining} "
              f"in {time.time() - t0:.0f}s -> {args.out}")
        return 0

    if args.cmd == "study":
        from naboo.study import run_study, study_variants, write_study_report

        out = Path(args.out or f"runs/{args.name}")
        if not args.report_only:
            variants = study_variants(args.name, tuple(args.configs))
            done, skipped, remaining = run_study(
                variants, out, args.modes, parse_ranges(args.maps), parse_ranges(args.execs),
                workers=args.workers, evaluations=args.evaluations or None, deadline_s=args.deadline)
            print(f"done={done} skipped={skipped} remaining={remaining}")
        table = write_study_report(out, args.name)
        print((out / f"{args.name}.md").read_text(encoding="utf-8"))
        return 0

    if args.cmd == "moo":
        from naboo import moo

        specs = [
            moo.MooSpec(m, e, max_evaluations=args.evaluations, pop_size=args.pop_size, sigma=args.sigma)
            for m in parse_ranges(args.maps) for e in parse_ranges(args.execs)
        ]
        out = Path(args.out)
        t0 = time.time()
        done, skipped = moo.run_batch(specs, out, workers=args.workers, resume=not args.no_resume)
        table = moo.summarize(out)
        table.to_csv(out / "summary.csv", index=False)
        if args.plots:
            moo.save_plots(out)
        print(table.describe().loc[["mean", "std", "min", "max"]].round(2).to_string())
        print(f"done={done} skipped(existing)={skipped} in {time.time() - t0:.0f}s -> {out}")
        return 0

    if args.cmd == "baselines":
        from naboo import baselines

        specs = [
            baselines.BaselineSpec(a, m, e, resolution=args.resolution, max_checks=args.checks,
                                   rrt_range=args.rrt_range)
            for a in args.algos for m in parse_ranges(args.maps) for e in parse_ranges(args.execs)
        ]
        t0 = time.time()
        done, skipped = baselines.run_batch(specs, Path(args.out), workers=args.workers, resume=not args.no_resume)
        print(f"done={done} skipped(existing)={skipped} in {time.time() - t0:.0f}s -> {args.out}")
        return 0

    if args.cmd == "compare":
        from naboo import baselines

        table = baselines.write_comparison(
            args.out, baselines_dir=args.baselines, ga_dir=args.ga, ga_modes=tuple(args.ga_modes), moo_dir=args.moo)
        print((Path(args.out) / "comparison.md").read_text(encoding="utf-8"))
        if args.plots:
            baselines.save_route_plots(Path(args.out) / "routes", args.baselines, args.ga, tuple(args.ga_modes), args.moo)
        return 0

    if args.cmd == "report":
        from naboo.analysis import write_report

        write_report(args.runs, args.out)
        print((Path(args.out or args.runs) / "table.md").read_text(encoding="utf-8"))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
