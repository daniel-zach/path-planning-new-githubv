"""Controlled studies on top of the GA: operator ablation, constraint handling, diversity, population.

Every variant of a study runs the *same* (mode, map, execution) seeds, so comparisons are paired.
Layout: ``<out>/<variant>/<mode>/map_NN_exec_K.json`` (resumable, see :mod:`naboo.experiment`).
"""

import math
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, wilcoxon

from naboo.analysis import load_results, wilson_interval
from naboo.experiment import build_specs, run_batch

CONFIGS = {
    "penalty+restart": {},
    "rules+restart": {"constraint_handling": "rules"},
    "penalty+crowding": {"diversity": "crowding"},
    "rules+crowding": {"constraint_handling": "rules", "diversity": "crowding"},
    "penalty+immigrants": {"diversity": "immigrants"},
    "rules+immigrants": {"constraint_handling": "rules", "diversity": "immigrants"},
}

ABLATION = {
    "baseline": {},
    "cx_OX_only": {"crossover_ops": ("OX",)},
    "cx_BLX_only": {"crossover_ops": ("BLX",)},
    "cx_none": {"crossover_ops": ()},
    "mut_no_remove": {"mutation_ops": ("insert", "creep", "change")},
    "mut_no_insert": {"mutation_ops": ("remove", "creep", "change")},
    "mut_no_creep": {"mutation_ops": ("remove", "insert", "change")},
    "mut_no_change": {"mutation_ops": ("remove", "insert", "creep")},
    "mut_only_remove": {"mutation_ops": ("remove",)},
    "mut_only_insert": {"mutation_ops": ("insert",)},
    "mut_only_creep": {"mutation_ops": ("creep",)},
    "mut_only_change": {"mutation_ops": ("change",)},
    "mut_none": {"mutation_ops": ()},
    "sel_random": {"k_tournament": 1},
    "sel_k4": {"k_tournament": 4},
}

POPULATIONS = (10, 25, 50, 100, 200)


def constraint_diversity():
    return {("baseline" if n == "penalty+restart" else n): o for n, o in CONFIGS.items()}


def population_sweep(configs):
    out = {}
    for name in configs:
        for p in POPULATIONS:
            out[f"{name}|P{p}"] = {**CONFIGS[name], "population_size": p}
    return out


def study_variants(name, configs=("penalty+restart", "rules+immigrants")):
    if name == "ablation":
        return ABLATION
    if name == "constraint":
        return constraint_diversity()
    if name == "population":
        return population_sweep(configs)
    raise KeyError(name)


def _freeze(overrides):
    return tuple(sorted(overrides.items()))


def run_study(variants, out_dir, modes, maps, execs, workers=1, evaluations=7500, deadline_s=None):
    specs = []
    for vname, ov in variants.items():
        specs += build_specs(modes, maps, execs, max_evaluations=evaluations,
                             variant=vname, overrides=_freeze(ov))
    return run_batch(specs, Path(out_dir), workers=workers, deadline_s=deadline_s)


def _holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [math.nan] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def compare(df, baseline="baseline"):
    """Per (mode, variant) summary with paired tests against ``baseline``."""
    rows = []
    for mode, g in df.groupby("mode", sort=False):
        base = g[g.variant == baseline].set_index(["map_id", "exec_id"])
        mode_rows = []
        for variant, v in g.groupby("variant", sort=False):
            v = v.set_index(["map_id", "exec_id"])
            n, k = len(v), int(v.feasible.sum())
            lo, hi = wilson_interval(k, n)
            feas = v[v.feasible]
            row = {
                "mode": mode, "variant": variant, "n": n, "feasible_%": 100 * k / n,
                "ci_lo": lo, "ci_hi": hi,
                "path_len_median": feas.path_length.median() if len(feas) else math.nan,
                "first_feasible_eval_mean": v.first_feasible_eval.mean(),
                "diversity_mean": v.diversity_mean.mean(),
                "diversity_final": v.diversity_final.mean(),
                "delta_pp": math.nan, "p_mcnemar": math.nan, "p_pathlen": math.nan,
            }
            common = v.index.intersection(base.index)
            if variant != baseline and len(common):
                b = base.loc[common]
                w = v.loc[common]
                row["delta_pp"] = 100 * (w.feasible.mean() - b.feasible.mean())
                only_base = int((b.feasible & ~w.feasible).sum())
                only_var = int((~b.feasible & w.feasible).sum())
                if only_base + only_var:
                    row["p_mcnemar"] = binomtest(only_var, only_base + only_var, 0.5).pvalue
                else:
                    row["p_mcnemar"] = 1.0
                both = b.feasible & w.feasible
                if both.sum() >= 10:
                    d = w.path_length[both] - b.path_length[both]
                    row["p_pathlen"] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            mode_rows.append(row)
        tested = [r for r in mode_rows if not math.isnan(r["p_mcnemar"])]
        for r, a in zip(tested, _holm([r["p_mcnemar"] for r in tested])):
            r["p_mcnemar_holm"] = a
        rows += mode_rows
    return pd.DataFrame(rows)


def to_markdown(table):
    lines = []
    for mode, g in table.groupby("mode", sort=False):
        lines += [f"### {mode}", "",
                  "| variant | n | feasible % (95% CI) | Δ pp | p (McNemar, Holm) | median path len | first feas. eval | diversity mean / final |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            p = r.get("p_mcnemar_holm", math.nan)
            lines.append(
                f"| {r.variant} | {r.n} | {r['feasible_%']:.0f} ({r.ci_lo:.0f}-{r.ci_hi:.0f}) | "
                f"{'-' if pd.isna(r.delta_pp) else f'{r.delta_pp:+.0f}'} | "
                f"{'-' if pd.isna(p) else f'{p:.3f}'} | {r.path_len_median:.1f} | "
                f"{r.first_feasible_eval_mean:.0f} | {r.diversity_mean:.2f} / {r.diversity_final:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def plot(table, path):
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    modes = list(table["mode"].unique())
    variants = list(table["variant"].unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(3.4 * len(modes), 0.28 * len(variants) + 1.6),
                             sharey=True, squeeze=False)
    for ax, mode in zip(axes[0], modes):
        g = table[table["mode"] == mode].set_index("variant").reindex(variants)
        y = list(range(len(variants)))
        ax.errorbar(g["feasible_%"], y, xerr=[g["feasible_%"] - g.ci_lo, g.ci_hi - g["feasible_%"]],
                    fmt="o", color="#2a6f97", ecolor="#8fb8d3", capsize=2, markersize=5)
        if "baseline" in g.index:
            ax.axvline(g.loc["baseline", "feasible_%"], color="#888", lw=1, ls="--")
        ax.set_title(f"mode {mode}", fontsize=10)
        ax.set_xlim(0, 100)
        ax.set_xlabel("feasible best (%)")
        ax.grid(axis="x", color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_yticks(range(len(variants)))
    axes[0][0].set_yticklabels(variants, fontsize=8)
    axes[0][0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_study_report(out_dir, name):
    out_dir = Path(out_dir)
    df = load_results(out_dir)
    table = compare(df)
    table.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.md").write_text(to_markdown(table), encoding="utf-8")
    plot(table, out_dir / f"{name}.png")
    df.to_csv(out_dir / f"{name}_runs.csv", index=False)
    return table
