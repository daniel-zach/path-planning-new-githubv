"""Run the GA over (mode, map, execution) combinations following :mod:`naboo.protocol`.

One run -> one JSON file ``<out>/<mode>/map_NN_exec_K.json``.  Runs that already have a file are
skipped, so an interrupted batch simply continues where it stopped.
"""

import json
import os
import platform
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from naboo import __version__, protocol
from naboo.genetic import Genetic, Subject
from naboo.maps import load_map
from naboo.model import CartesianPoint
from naboo.params import SCENARIO, get_parameter
from naboo.utils import euclidean_distance


@dataclass(frozen=True)
class RunSpec:
    mode: str
    map_id: int
    exec_id: int = 1
    max_evaluations: int | None = protocol.DEFAULT_EVALUATIONS
    max_time_s: float | None = None  # paper criterion (180 s); combined with the budget if both
    base_seed: str = protocol.BASE_SEED
    fast_geometry: bool = True
    variant: str = ""  # study variant name; "" = plain protocol run
    overrides: tuple = ()  # ((param, value), ...) applied on top of the mode's parameters

    def filename(self):
        return f"map_{self.map_id:02d}_exec_{self.exec_id}.json"


def label_run(scenario, fitness_trace, last_point, goal, goal_radius=protocol.GOAL_RADIUS):
    """Paper label of a final solution.

    mission:   feasible | infeasible_obstacle | infeasible_distance   (obstacle checked first)
    emergency: feasible | infeasible_obstacle | infeasible_zone       (not inside a safe zone)
    """
    if fitness_trace[1] > 0:
        return "infeasible_obstacle"
    if scenario == "emergency":
        return "feasible" if fitness_trace[6] > 0 else "infeasible_zone"
    dist = euclidean_distance(CartesianPoint(*last_point), goal)
    return "feasible" if dist <= goal_radius else "infeasible_distance"


def run_one(spec):
    """Execute one run and return the result dictionary (JSON serialisable)."""
    scenario = SCENARIO[spec.mode]
    params = get_parameter(spec.mode)
    params.update(dict(spec.overrides))
    mapa = load_map(
        spec.map_id,
        scenario,
        origin=protocol.ORIGIN,
        destination=protocol.DESTINATION,
        inflation_rate=protocol.INFLATION_RATE,
    )
    seed = protocol.run_seed(spec.mode, spec.map_id, spec.exec_id, spec.base_seed)

    ag = Genetic(
        Subject,
        mapa,
        px0=mapa.origin.x,
        py0=mapa.origin.y,
        seed=seed,
        max_evaluations=spec.max_evaluations,
        max_exec_time=spec.max_time_s,
        goal_radius=protocol.GOAL_RADIUS,
        fast_geometry=spec.fast_geometry,
        **params,
    )
    t0 = time.time()
    best = ag.run()
    wall = time.time() - t0

    route = best.get_route()
    label = label_run(scenario, best.fitness_trace, route[-1], mapa.destination)
    return {
        "protocol_version": protocol.PROTOCOL_VERSION,
        "spec": asdict(spec),
        "scenario": scenario,
        "seed": seed,
        "params": params,
        "evaluations": ag.evaluations,
        "wall_time_s": wall,
        "label": label,
        "feasible": label == "feasible",
        "best": {
            "fitness": best.fitness,
            "fitness_trace": list(best.fitness_trace),
            "n_waypoints": len(best.dna),
            "route": route,
            "dna": [[g.a, g.e] for g in best.dna],
        },
        "first_feasible": ag.first_feasible,
        "progress": ag.progress,
        "diversity": ag.diversity_trace,
        "immigrants_injected": ag.immigrants_injected,
        "env": {
            "naboo": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }


def result_path(out_dir, spec):
    return Path(out_dir) / spec.variant / spec.mode / spec.filename()


def _run_and_write(args):
    spec, out_dir = args
    result = run_one(spec)
    path = result_path(out_dir, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(tmp, path)  # atomic: a killed run never leaves a half-written result
    return spec, result["label"], result["evaluations"], result["wall_time_s"]


def build_specs(modes, map_ids, execs, **kwargs):
    return [RunSpec(m, i, e, **kwargs) for m in modes for i in map_ids for e in execs]


def run_batch(specs, out_dir, workers=1, resume=True, deadline_s=None, log=print):
    """Run ``specs``; returns ``(done, skipped, remaining)``.

    ``deadline_s``: stop *starting* new runs after this many seconds (already started runs
    finish).  Handy for time-boxed sessions; rerun the same command to continue.
    """
    todo = [s for s in specs if not (resume and result_path(out_dir, s).exists())]
    skipped = len(specs) - len(todo)
    t_start = time.time()
    done = 0

    def out_of_time():
        return deadline_s is not None and (time.time() - t_start) >= deadline_s

    def report(res):
        spec, label, evals, wall = res
        log(f"[{done}/{len(todo)}] {spec.mode} map {spec.map_id:02d} exec {spec.exec_id}: "
            f"{label} ({evals} evals, {wall:.1f}s)")

    if workers <= 1:
        for spec in todo:
            if out_of_time():
                break
            res = _run_and_write((spec, out_dir))
            done += 1
            report(res)
    else:
        # 'spawn' keeps behaviour identical on Linux / macOS / Windows (no reliance on fork)
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            queue = list(todo)
            pending = set()
            while queue or pending:
                while queue and len(pending) < workers * 2 and not out_of_time():
                    pending.add(pool.submit(_run_and_write, (queue.pop(0), out_dir)))
                if not pending:
                    break
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    done += 1
                    report(fut.result())
                if out_of_time():
                    queue.clear()

    remaining = len(todo) - done
    return done, skipped, remaining


def parse_ranges(text):
    """'0-4,7,10-12' -> [0,1,2,3,4,7,10,11,12]"""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out
