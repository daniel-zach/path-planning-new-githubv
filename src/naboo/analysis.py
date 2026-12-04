"""Aggregate run files into the paper's tables (Table II, emergency landing, Fig. 7)."""

import json
import math
from pathlib import Path

import pandas as pd

from naboo import protocol

LABELS_MISSION = ("feasible", "infeasible_distance", "infeasible_obstacle")
LABELS_EMERGENCY = ("feasible", "infeasible_zone", "infeasible_obstacle")


def load_results(runs_dir):
    """DataFrame with one row per ``<runs_dir>/<mode>/map_NN_exec_K.json``."""
    rows = []
    for path in sorted(Path(runs_dir).rglob("map_*_exec_*.json")):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        ff = r.get("first_feasible") or {}
        trace = r["best"]["fitness_trace"]
        div = r.get("diversity") or []
        rows.append(
            {
                "variant": r["spec"].get("variant") or "baseline",
                "mode": r["spec"]["mode"],
                "map_id": r["spec"]["map_id"],
                "exec_id": r["spec"]["exec_id"],
                "scenario": r["scenario"],
                "label": r["label"],
                "feasible": bool(r["feasible"]),
                "fitness": r["best"]["fitness"],
                "n_waypoints": r["best"]["n_waypoints"],
                "path_length": trace[5],
                "obstacles": trace[1],
                "diversity_mean": sum(v for _, v in div) / len(div) if div else None,
                "diversity_final": div[-1][1] if div else None,
                "evaluations": r["evaluations"],
                "wall_time_s": r["wall_time_s"],
                "first_feasible_eval": ff.get("eval"),
                "first_feasible_time_s": ff.get("time"),
                "max_evaluations": r["spec"]["max_evaluations"],
                "max_time_s": r["spec"]["max_time_s"],
                "seed": r["seed"],
            }
        )
    return pd.DataFrame(rows)


def wilson_interval(k, n, z=1.96):
    """95 % Wilson score interval for a proportion k/n (returned in percent)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (100 * max(0.0, centre - half), 100 * min(1.0, centre + half))


def summarize(df):
    """Per-mode table: percentages per label, Wilson CI of 'feasible', comparison with the paper.

    Pools every execution of a mode (n = maps x executions); the Wilson interval treats them as
    independent Bernoulli trials, which is an approximation when maps repeat.
    """
    from scipy.stats import binomtest

    out = []
    for mode, g in df.groupby("mode", sort=False):
        n = len(g)
        labels = LABELS_EMERGENCY if g["scenario"].iloc[0] == "emergency" else LABELS_MISSION
        row = {"mode": mode, "scenario": g["scenario"].iloc[0], "n_runs": n}
        for lab in ("feasible", "infeasible_distance", "infeasible_zone", "infeasible_obstacle"):
            row[f"{lab}_%"] = 100 * (g["label"] == lab).sum() / n if lab in labels else math.nan
        k = int(g["feasible"].sum())
        lo, hi = wilson_interval(k, n)
        row["feasible_ci95_lo"], row["feasible_ci95_hi"] = lo, hi

        ref = protocol.PAPER_REFERENCE.get(mode)
        if ref:
            row["paper_feasible_%"] = ref["feasible"]
            row["paper_in_ci95"] = bool(lo <= ref["feasible"] <= hi)
            row["binom_p_vs_paper"] = binomtest(k, n, ref["feasible"] / 100).pvalue

        # time to the first feasible individual *anywhere in the run* (paper Fig. 7)
        anyff = g[["first_feasible_eval", "first_feasible_time_s"]].dropna()
        row["runs_with_feasible_found_%"] = 100 * len(anyff) / n
        for col, tag in (("first_feasible_eval", "evals"), ("first_feasible_time_s", "s")):
            if len(anyff):
                row[f"first_feasible_{tag}_min"] = anyff[col].min()
                row[f"first_feasible_{tag}_mean"] = anyff[col].mean()
                row[f"first_feasible_{tag}_max"] = anyff[col].max()
        out.append(row)
    return pd.DataFrame(out)


def to_markdown(summary):
    lines = ["| Mode | Scenario | n | Feasible % (95% CI) | Paper % | Paper in CI | Inf. distance % | Inf. zone % | Inf. obstacle % |",
             "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "-" if pd.isna(v) else f"{v:.0f}"
    for _, r in summary.iterrows():
        paper = fmt(r.get("paper_feasible_%", math.nan))
        inci = "-" if pd.isna(r.get("paper_in_ci95", math.nan)) else ("yes" if r["paper_in_ci95"] else "**no**")
        lines.append(
            f"| {r['mode']} | {r['scenario']} | {r['n_runs']} | {r['feasible_%']:.0f} "
            f"({r['feasible_ci95_lo']:.0f}-{r['feasible_ci95_hi']:.0f}) | {paper} | {inci} | "
            f"{fmt(r['infeasible_distance_%'])} | {fmt(r['infeasible_zone_%'])} | {fmt(r['infeasible_obstacle_%'])} |"
        )
    return "\n".join(lines) + "\n"


def write_report(runs_dir, out_dir=None):
    """Write ``runs.csv``, ``summary.csv`` and ``table.md`` (+ figure) next to the results."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir or runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_results(runs_dir)
    if df.empty:
        raise SystemExit(f"no results found under {runs_dir}")
    summary = summarize(df)
    df.to_csv(out_dir / "runs.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "table.md").write_text(to_markdown(summary), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = list(range(len(summary)))
    err = [summary["feasible_%"] - summary["feasible_ci95_lo"], summary["feasible_ci95_hi"] - summary["feasible_%"]]
    ax.bar(x, summary["feasible_%"], yerr=err, capsize=4, label="this run (95% Wilson CI)")
    if "paper_feasible_%" in summary:
        ax.scatter(x, summary["paper_feasible_%"], color="black", zorder=3, marker="D", label="paper")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["mode"])
    ax.set_ylabel("feasible best individuals (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "feasible_vs_paper.png", dpi=130)
    plt.close(fig)
    return df, summary
