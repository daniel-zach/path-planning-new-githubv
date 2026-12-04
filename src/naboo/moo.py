"""Bi-objective path planning (route length x collision risk) solved with NSGA-II (pymoo).

Decision vector: ``[a_1..a_Tmax, e_1..e_Tmax, T]`` - the same genes as :class:`naboo.genetic.Subject`
(acceleration, angular rate) plus the horizon ``T`` (rounded), only the first ``T`` genes are used.

Objectives (both minimised): route length and chance-constraint risk, i.e. the sum over waypoints
and inflated no-fly areas of P(collision) under Gaussian position error (``naboo.chance_constraint``).
Constraints: no obstacle hit (ray casting, ``naboo.geometry_fast``) and last waypoint within
``goal_radius`` of the destination.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from naboo import protocol
from naboo.geometry_fast import ObstacleField
from naboo.maps import load_map

OBJECTIVES = ("length", "risk")
HV_REF = (200.0, 10.0)
ALGORITHM = "NSGA2"


@dataclass(frozen=True)
class MooSpec:
    map_id: int
    exec_id: int = 1
    max_evaluations: int = protocol.DEFAULT_EVALUATIONS
    pop_size: int = 100
    T_min: int = 1
    T_max: int = 25
    a_max: float = 2.0
    e_max: float = 3.0
    sigma: float = 1.0
    crossover_eta: float = 15.0
    mutation_eta: float = 20.0
    crossover_prob: float = 0.9

    def filename(self):
        return f"map_{self.map_id:02d}_exec_{self.exec_id}.json"


class EdgeRisk:
    """Vectorised ``naboo.chance_constraint.chance_constraint`` for a set of convex polygons."""

    def __init__(self, polygons, sigma):
        nx, ny, off, starts = [], [], [], []
        n = 0
        for poly in polygons:
            starts.append(n)
            for i in range(len(poly)):
                A, B = poly[i], poly[(i + 1) % len(poly)]
                dx, dy = A.x - B.x, A.y - B.y
                norm = np.hypot(dx, dy)
                ux, uy = dy / norm, -dx / norm
                nx.append(ux)
                ny.append(uy)
                off.append(ux * A.x + uy * A.y)
            n += len(poly)
        self.nx, self.ny, self.off = (np.asarray(v) for v in (nx, ny, off))
        self.starts = np.asarray(starts, dtype=np.intp)
        self.sigma = sigma

    def per_point(self, xs, ys):
        dist = np.add.outer(xs, 0.0)[..., None] * self.nx + np.add.outer(ys, 0.0)[..., None] * self.ny - self.off
        dist = np.maximum.reduceat(dist, self.starts, axis=-1)
        return ndtr(-dist / self.sigma).sum(axis=-1)


def decode(X, spec, origin):
    """Vectorised decoding of a population. Returns ``xs, ys`` of shape (P, T_max + 1) and ``T``."""
    Tm = spec.T_max
    a, e = X[:, :Tm], X[:, Tm:2 * Tm]
    T = np.clip(np.rint(X[:, -1]), spec.T_min, Tm).astype(int)
    P = len(X)
    xs = np.empty((P, Tm + 1))
    ys = np.empty((P, Tm + 1))
    px = np.full(P, origin[0], dtype=float)
    py = np.full(P, origin[1], dtype=float)
    v = np.zeros(P)
    al = np.zeros(P)
    xs[:, 0], ys[:, 0] = px, py
    for i in range(Tm):
        c, s = np.cos(al), np.sin(al)
        px = px + v * c + a[:, i] * c / 2
        py = py + v * s + a[:, i] * s / 2
        v = v + a[:, i]
        al = al + e[:, i]
        xs[:, i + 1], ys[:, i + 1] = px, py
    return xs, ys, T


def make_problem(spec, mapa, goal_radius=protocol.GOAL_RADIUS):
    from pymoo.core.problem import Problem

    field = ObstacleField(mapa.areas_n_inf)
    risk = EdgeRisk(mapa.areas_n_inf, spec.sigma)
    origin = (mapa.origin.x, mapa.origin.y)
    goal = np.array([mapa.destination.x, mapa.destination.y])
    Tm = spec.T_max

    class PathProblem(Problem):
        def __init__(self):
            xl = np.concatenate([np.full(Tm, -spec.a_max), np.full(Tm, -spec.e_max), [spec.T_min - 0.49]])
            xu = np.concatenate([np.full(Tm, spec.a_max), np.full(Tm, spec.e_max), [Tm + 0.49]])
            super().__init__(n_var=2 * Tm + 1, n_obj=2, n_ieq_constr=2, xl=xl, xu=xu)

        def _evaluate(self, X, out, *args, **kwargs):
            xs, ys, T = decode(X, spec, origin)
            P = len(X)
            idx = np.arange(Tm + 1)[None, :]
            seg_ok = (np.arange(Tm)[None, :] < T[:, None])
            pt_ok = idx <= T[:, None]

            length = (np.hypot(np.diff(xs, axis=1), np.diff(ys, axis=1)) * seg_ok).sum(axis=1)
            rsk = (risk.per_point(xs, ys) * pt_ok).sum(axis=1)

            rows = np.arange(P)
            d_goal = np.hypot(xs[rows, T] - goal[0], ys[rows, T] - goal[1])
            hits = np.array([field.count(xs[i, :T[i] + 1], ys[i, :T[i] + 1]) for i in range(P)])

            out["F"] = np.column_stack([length, rsk])
            out["G"] = np.column_stack([hits, d_goal - goal_radius])

    return PathProblem()


def route_of(x, spec, origin):
    xs, ys, T = decode(np.atleast_2d(x), spec, origin)
    return np.column_stack([xs[0, :T[0] + 1], ys[0, :T[0] + 1]])


def hypervolume(F, ref=HV_REF):
    from pymoo.indicators.hv import HV

    F = np.asarray(F)
    if len(F) == 0:
        return 0.0
    F = F[np.all(F < np.asarray(ref), axis=1)]
    return float(HV(ref_point=np.asarray(ref))(F)) if len(F) else 0.0


def run_nsga2(spec, root=None):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize

    mapa = load_map(
        spec.map_id, "mission", origin=protocol.ORIGIN, destination=protocol.DESTINATION,
        inflation_rate=protocol.INFLATION_RATE, root=root,
    )
    seed = protocol.run_seed(ALGORITHM, spec.map_id, spec.exec_id)
    problem = make_problem(spec, mapa)
    algorithm = NSGA2(
        pop_size=spec.pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=spec.crossover_prob, eta=spec.crossover_eta),
        mutation=PM(eta=spec.mutation_eta),
        eliminate_duplicates=True,
    )
    hv_trace = []

    def record(algo):
        opt = algo.opt
        feas = opt[opt.get("FEAS")[:, 0]] if opt is not None and len(opt) else []
        F = feas.get("F") if len(feas) else np.empty((0, 2))
        hv_trace.append((int(algo.evaluator.n_eval), hypervolume(F)))

    res = minimize(
        problem, algorithm, ("n_eval", spec.max_evaluations), seed=seed % (2**32), verbose=False,
        callback=_Callback(record),
    )

    origin = (mapa.origin.x, mapa.origin.y)
    pop = res.pop
    feasible = pop[pop.get("FEAS")[:, 0]]
    front = _nondominated(feasible)
    F = front.get("F") if len(front) else np.empty((0, 2))
    order = _unique_sorted(F)
    solutions = [
        {
            "length": float(F[i, 0]),
            "risk": float(F[i, 1]),
            "n_waypoints": int(len(route_of(front.get("X")[i], spec, origin)) - 1),
            "route": route_of(front.get("X")[i], spec, origin).tolist(),
            "x": front.get("X")[i].tolist(),
        }
        for i in order
    ]
    return {
        "protocol_version": protocol.PROTOCOL_VERSION,
        "algorithm": ALGORITHM,
        "spec": asdict(spec),
        "seed": seed,
        "objectives": list(OBJECTIVES),
        "evaluations": int(res.algorithm.evaluator.n_eval),
        "exec_time_s": float(res.exec_time),
        "n_feasible": int(len(feasible)),
        "front_size": len(solutions),
        "hv_ref": list(HV_REF),
        "hypervolume": hypervolume(F),
        "hv_trace": hv_trace,
        "front": solutions,
    }


def _unique_sorted(F):
    if len(F) == 0:
        return []
    _, first = np.unique(np.round(F, 6), axis=0, return_index=True)
    return first[np.argsort(F[first, 0])]


def _nondominated(pop):
    if len(pop) == 0:
        return pop
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

    return pop[NonDominatedSorting().do(pop.get("F"), only_non_dominated_front=True)]


def _Callback(fn):
    from pymoo.core.callback import Callback

    class _CB(Callback):
        def notify(self, algorithm):
            fn(algorithm)

    return _CB()


def result_path(out_dir, spec):
    return Path(out_dir) / ALGORITHM / spec.filename()


def _run_and_write(args):
    spec, out_dir = args
    result = run_nsga2(spec)
    path = result_path(out_dir, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(tmp, path)
    return spec, result


def run_batch(specs, out_dir, workers=1, resume=True, log=print):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    todo = [s for s in specs if not (resume and result_path(out_dir, s).exists())]
    done = 0

    def report(spec, r):
        log(f"[{done}/{len(todo)}] map {spec.map_id:02d} exec {spec.exec_id}: front={r['front_size']} "
            f"feasible={r['n_feasible']} hv={r['hypervolume']:.2f} ({r['exec_time_s']:.1f}s)")

    if workers <= 1:
        for s in todo:
            done += 1
            report(*_run_and_write((s, out_dir)))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for fut in as_completed([pool.submit(_run_and_write, (s, out_dir)) for s in todo]):
                done += 1
                report(*fut.result())
    return done, len(specs) - len(todo)


def load_fronts(out_dir):
    rows = {}
    for p in sorted((Path(out_dir) / ALGORITHM).glob("map_*_exec_*.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        rows[(r["spec"]["map_id"], r["spec"]["exec_id"])] = r
    return rows


def summarize(out_dir):
    import pandas as pd

    rows = []
    for (m, e), r in load_fronts(out_dir).items():
        F = np.array([[s["length"], s["risk"]] for s in r["front"]])
        rows.append({
            "map": m, "exec": e, "evaluations": r["evaluations"], "n_feasible": r["n_feasible"],
            "front_size": r["front_size"], "hypervolume": r["hypervolume"],
            "min_length": F[:, 0].min() if len(F) else np.nan,
            "min_risk": F[:, 1].min() if len(F) else np.nan,
            "time_s": r["exec_time_s"],
        })
    return pd.DataFrame(rows).sort_values(["map", "exec"]).reset_index(drop=True)


def plot_result(result, mapa=None, path=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    sols = result["front"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    if sols:
        L = [s["length"] for s in sols]
        R = [s["risk"] for s in sols]
        ax1.plot(L, R, "o-", ms=4)
    ax1.set_xlabel("length (m)")
    ax1.set_ylabel("risk")
    ax1.set_title(f"Pareto front - map {result['spec']['map_id']:02d}  HV={result['hypervolume']:.2f}")
    ax1.grid(alpha=0.3)

    if mapa is not None:
        for area in mapa.areas_n:
            ax2.add_patch(Polygon([(p.x, p.y) for p in area], closed=True, fc="navajowhite", ec="k", lw=0.5))
        ax2.plot(*mapa.origin, "go")
        ax2.plot(*mapa.destination, "r*")
    if sols:
        picks = {"min length": sols[0], "min risk": sols[-1], "knee": sols[_knee(sols)]}
        for name, s in picks.items():
            r = np.array(s["route"])
            ax2.plot(r[:, 0], r[:, 1], "-x", ms=4, label=f"{name} (L={s['length']:.1f}, R={s['risk']:.2f})")
        ax2.legend(fontsize=8)
    ax2.set_aspect("equal")
    ax2.autoscale()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def _knee(sols):
    F = np.array([[s["length"], s["risk"]] for s in sols])
    rng = np.ptp(F, axis=0)
    rng[rng == 0] = 1
    Z = (F - F.min(axis=0)) / rng
    return int(np.argmin(np.hypot(Z[:, 0], Z[:, 1])))


def save_plots(out_dir):
    for (m, e), r in load_fronts(out_dir).items():
        mapa = load_map(m, "mission", origin=protocol.ORIGIN, destination=protocol.DESTINATION,
                        inflation_rate=protocol.INFLATION_RATE)
        plot_result(r, mapa, Path(out_dir) / ALGORITHM / f"map_{m:02d}_exec_{e}.png")
