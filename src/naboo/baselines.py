"""Reference planners for comparison with the GA: grid A* (networkx) and RRT*.

Both use :class:`naboo.geometry_fast.ObstacleField` on the inflated no-fly areas, i.e. the same
collision predicate the GA is scored with, and are labelled with the same feasibility rule
(no obstacle hit, last waypoint within ``protocol.GOAL_RADIUS`` of the destination).

Budget unit: A* is deterministic and unbudgeted (``checks`` = edge checks of the grid build).
RRT* stops after ``max_checks`` motion validity checks (default: the protocol's evaluation
budget); a check is cheaper than a GA fitness evaluation, so the budgets are only loosely comparable.
"""

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from naboo import protocol
from naboo.geometry_fast import ObstacleField
from naboo.maps import load_map

ALGORITHMS = ("astar", "rrtstar")
LABELS = {"astar": "A* (grid)", "rrtstar": "RRT*"}
MARGIN = 2.0
CHUNK = 4000


@dataclass(frozen=True)
class BaselineSpec:
    algorithm: str
    map_id: int
    exec_id: int = 1
    resolution: float = 0.25
    max_checks: int = protocol.DEFAULT_EVALUATIONS
    rrt_range: float = 2.0

    def filename(self):
        return f"map_{self.map_id:02d}_exec_{self.exec_id}.json"


def _bounds(mapa):
    pts = [(p.x, p.y) for area in mapa.areas_n_inf for p in area]
    pts += [tuple(mapa.origin), tuple(mapa.destination)]
    a = np.asarray(pts)
    return (a[:, 0].min() - MARGIN, a[:, 0].max() + MARGIN, a[:, 1].min() - MARGIN, a[:, 1].max() + MARGIN)


def plan_astar(field, origin, goal, bounds, h):
    import networkx as nx

    x0, x1, y0, y1 = bounds
    xs = origin[0] + h * np.arange(-int(np.ceil((origin[0] - x0) / h)), int(np.ceil((x1 - origin[0]) / h)) + 1)
    ys = origin[1] + h * np.arange(-int(np.ceil((origin[1] - y0) / h)), int(np.ceil((y1 - origin[1]) / h)) + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nxn, nyn = X.shape
    px, py = X.ravel(), Y.ravel()
    free = ~field.points_blocked(px, py)

    G = nx.Graph()
    checks = 0
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        i, j = np.meshgrid(np.arange(nxn), np.arange(nyn), indexing="ij")
        i, j = i.ravel(), j.ravel()
        i2, j2 = i + di, j + dj
        ok = (i2 >= 0) & (i2 < nxn) & (j2 >= 0) & (j2 < nyn)
        u = (i * nyn + j)[ok]
        v = (i2 * nyn + j2)[ok]
        ok = free[u] & free[v]
        u, v = u[ok], v[ok]
        checks += len(u)
        keep = np.empty(len(u), dtype=bool)
        for k in range(0, len(u), CHUNK):
            s = slice(k, k + CHUNK)
            keep[s] = ~field.segments_blocked(px[u[s]], py[u[s]], px[v[s]], py[v[s]])
        w = h * float(np.hypot(di, dj))
        G.add_weighted_edges_from((int(a), int(b), w) for a, b in zip(u[keep], v[keep]))

    def node(p):
        return int(round((p[0] - origin[0]) / h) + round((origin[0] - xs[0]) / h)) * nyn + \
            int(round((p[1] - origin[1]) / h) + round((origin[1] - ys[0]) / h))

    s, t = node(origin), node(goal)
    try:
        path = nx.astar_path(G, s, t, heuristic=lambda a, b: float(np.hypot(px[a] - px[b], py[a] - py[b])), weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return [list(origin)], checks
    return [[float(px[n]), float(py[n])] for n in path], checks


def plan_rrtstar(field, origin, goal, bounds, seed, max_checks, rng_range, goal_bias=0.05):
    x0, x1, y0, y1 = bounds
    rng = np.random.default_rng(seed)
    goal = np.asarray(goal, dtype=float)
    cap = max_checks + 2
    pts = np.empty((cap, 2))
    cost = np.zeros(cap)
    parent = np.full(cap, -1, dtype=np.intp)
    children = [[] for _ in range(cap)]
    pts[0] = origin
    n = 1
    checks = 0
    gamma = 2.0 * np.sqrt(1.5 * (x1 - x0) * (y1 - y0) / np.pi)

    def free(p, Q):
        P = np.broadcast_to(p, Q.shape)
        return ~field.segments_blocked(P[:, 0], P[:, 1], Q[:, 0], Q[:, 1])

    def shift(j, delta):
        stack = [j]
        while stack:
            k = stack.pop()
            cost[k] += delta
            stack.extend(children[k])

    while checks < max_checks:
        q = goal if rng.random() < goal_bias else np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        d = np.hypot(*(pts[:n] - q).T)
        i = int(np.argmin(d))
        step = min(rng_range, d[i])
        if step <= 1e-9:
            continue
        new = pts[i] + (q - pts[i]) * (step / d[i])
        checks += 1
        if not free(pts[i], new[None])[0]:
            continue

        dn = np.hypot(*(pts[:n] - new).T)
        near = np.flatnonzero(dn <= min(gamma * np.sqrt(np.log(n + 1) / (n + 1)), 2 * rng_range))
        best, best_cost = i, cost[i] + step
        if len(near):
            checks += len(near)
            ok = free(new, pts[near])
            for k, c in zip(near[ok], cost[near[ok]] + dn[near[ok]]):
                if c < best_cost:
                    best, best_cost = int(k), float(c)
        pts[n], cost[n], parent[n] = new, best_cost, best
        children[best].append(n)

        if len(near):
            cand = near[ok & (cost[near] > best_cost + dn[near] + 1e-12) & (near != best)]
            for k in cand:
                old = parent[k]
                children[old].remove(int(k))
                parent[k] = n
                children[n].append(int(k))
                shift(int(k), best_cost + dn[k] - cost[k])
        n += 1

    dg = np.hypot(*(pts[:n] - goal).T)
    cand = np.flatnonzero(dg <= rng_range)
    best, best_cost = None, np.inf
    if len(cand):
        ok = free(goal, pts[cand])
        for k, c in zip(cand[ok], cost[cand[ok]] + dg[cand[ok]]):
            if c < best_cost:
                best, best_cost = int(k), float(c)
    if best is None:
        return [list(origin)], checks
    route = [goal.tolist()]
    k = best
    while k != -1:
        route.append(pts[k].tolist())
        k = int(parent[k])
    return route[::-1], checks


def evaluate(route, field, goal, goal_radius=protocol.GOAL_RADIUS):
    r = np.asarray(route, dtype=float)
    length = float(np.hypot(*np.diff(r, axis=0).T).sum()) if len(r) > 1 else 0.0
    if field.count(r[:, 0], r[:, 1]) > 0:
        label = "infeasible_obstacle"
    elif np.hypot(r[-1, 0] - goal[0], r[-1, 1] - goal[1]) > goal_radius:
        label = "infeasible_distance"
    else:
        label = "feasible"
    return label, length


def run_one(spec, root=None):
    mapa = load_map(spec.map_id, "mission", origin=protocol.ORIGIN, destination=protocol.DESTINATION,
                    inflation_rate=protocol.INFLATION_RATE, root=root)
    field = ObstacleField(mapa.areas_n_inf)
    origin, goal = tuple(mapa.origin), tuple(mapa.destination)
    bounds = _bounds(mapa)
    seed = protocol.run_seed(spec.algorithm, spec.map_id, spec.exec_id)
    t0 = time.perf_counter()
    if spec.algorithm == "astar":
        route, checks = plan_astar(field, origin, goal, bounds, spec.resolution)
    elif spec.algorithm == "rrtstar":
        route, checks = plan_rrtstar(field, origin, goal, bounds, seed, spec.max_checks, spec.rrt_range)
    else:
        raise ValueError(f"unknown algorithm {spec.algorithm!r}; available: {ALGORITHMS}")
    wall = time.perf_counter() - t0
    label, length = evaluate(route, field, goal)
    return {
        "protocol_version": protocol.PROTOCOL_VERSION,
        "algorithm": spec.algorithm,
        "spec": asdict(spec),
        "seed": seed,
        "wall_time_s": wall,
        "checks": int(checks),
        "label": label,
        "feasible": label == "feasible",
        "length": length,
        "n_waypoints": len(route) - 1,
        "route": route,
    }


def result_path(out_dir, spec):
    return Path(out_dir) / spec.algorithm / spec.filename()


def _run_and_write(args):
    spec, out_dir = args
    result = run_one(spec)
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
        log(f"[{done}/{len(todo)}] {spec.algorithm} map {spec.map_id:02d} exec {spec.exec_id}: "
            f"{r['label']} L={r['length']:.2f} ({r['wall_time_s']:.2f}s)")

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


def _load_dir(path, glob="map_*_exec_*.json"):
    for p in sorted(Path(path).glob(glob)):
        with open(p, encoding="utf-8") as f:
            yield json.load(f)


def _route_length(route):
    r = np.asarray(route, dtype=float)
    return float(np.hypot(*np.diff(r, axis=0).T).sum()) if len(r) > 1 else 0.0


def collect(baselines_dir=None, ga_dir=None, ga_modes=("C",), moo_dir=None):
    import pandas as pd

    rows = []
    if baselines_dir:
        for algo in ALGORITHMS:
            for r in _load_dir(Path(baselines_dir) / algo):
                rows.append({"algorithm": LABELS[algo], "map": r["spec"]["map_id"], "exec": r["spec"]["exec_id"],
                             "feasible": r["feasible"], "length": r["length"], "time_s": r["wall_time_s"]})
    if ga_dir:
        for mode in ga_modes:
            for r in _load_dir(Path(ga_dir) / mode):
                rows.append({"algorithm": f"GA ({mode})", "map": r["spec"]["map_id"], "exec": r["spec"]["exec_id"],
                             "feasible": r["feasible"], "length": _route_length(r["best"]["route"]),
                             "time_s": r["wall_time_s"]})
    if moo_dir:
        for r in _load_dir(Path(moo_dir) / "NSGA2"):
            ok = bool(r["front"])
            rows.append({"algorithm": "NSGA-II (min length)", "map": r["spec"]["map_id"], "exec": r["spec"]["exec_id"],
                         "feasible": ok, "length": r["front"][0]["length"] if ok else np.nan, "time_s": r["exec_time_s"]})
    return pd.DataFrame(rows)


def compare(df, reference=LABELS["astar"]):
    import pandas as pd

    ref = df[(df["algorithm"] == reference) & df["feasible"]].set_index(["map", "exec"])["length"]
    out = []
    for name, g in df.groupby("algorithm", sort=False):
        ok = g[g["feasible"]]
        ratio = ok.set_index(["map", "exec"])["length"] / ref.reindex(ok.set_index(["map", "exec"]).index)
        out.append({
            "algorithm": name,
            "n": len(g),
            "feasible_%": round(100 * g["feasible"].mean(), 1),
            "median_length_m": round(ok["length"].median(), 2) if len(ok) else np.nan,
            f"median_length/{reference}": round(ratio.median(), 3) if ratio.notna().any() else np.nan,
            "median_time_s": round(g["time_s"].median(), 3),
        })
    return pd.DataFrame(out)


def write_comparison(out_dir, **sources):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = collect(**sources)
    df.to_csv(out / "runs.csv", index=False)
    table = compare(df)
    table.to_csv(out / "comparison.csv", index=False)
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def save_route_plots(out_dir, baselines_dir, ga_dir=None, ga_modes=("C",), moo_dir=None, maps=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    routes = {}
    for algo in ALGORITHMS:
        for r in _load_dir(Path(baselines_dir) / algo):
            routes.setdefault((r["spec"]["map_id"], r["spec"]["exec_id"]), {})[LABELS[algo]] = r["route"]
    if ga_dir:
        for mode in ga_modes:
            for r in _load_dir(Path(ga_dir) / mode):
                routes.setdefault((r["spec"]["map_id"], r["spec"]["exec_id"]), {})[f"GA ({mode})"] = r["best"]["route"]
    if moo_dir:
        for r in _load_dir(Path(moo_dir) / "NSGA2"):
            if r["front"]:
                routes.setdefault((r["spec"]["map_id"], r["spec"]["exec_id"]), {})["NSGA-II (min length)"] = r["front"][0]["route"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for (m, e), rs in sorted(routes.items()):
        if maps is not None and m not in maps:
            continue
        mapa = load_map(m, "mission", origin=protocol.ORIGIN, destination=protocol.DESTINATION,
                        inflation_rate=protocol.INFLATION_RATE)
        fig, ax = plt.subplots(figsize=(6, 6))
        for area in mapa.areas_n:
            ax.add_patch(Polygon([(p.x, p.y) for p in area], closed=True, fc="navajowhite", ec="k", lw=0.5))
        for name, route in rs.items():
            a = np.asarray(route)
            ax.plot(a[:, 0], a[:, 1], "-o", ms=2, lw=1.2, label=f"{name} ({_route_length(route):.1f} m)")
        ax.plot(*mapa.origin, "go")
        ax.plot(*mapa.destination, "r*")
        ax.set_aspect("equal")
        ax.autoscale()
        ax.legend(fontsize=8)
        ax.set_title(f"map {m:02d}")
        fig.tight_layout()
        fig.savefig(out / f"map_{m:02d}_exec_{e}.png", dpi=130)
        plt.close(fig)
