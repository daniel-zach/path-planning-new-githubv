# Genetic Algorithm Applied in UAV's Path Planning

This research started as the conclusion work of my bachelor's degree in Information Systems at the University of Sao Paulo - USP. The research continued and led to the publication of a paper entitled "Genetic Algorithm Applied in UAV's Path Planning" published at the IEEE Congress on Evolutionary Computation (CEC). As an effort to make all the work reproducible, I took a course at the State University of Campinas (Unicamp) for my (current) Master's studies and updated and enhanced this repository.

## ABSTRACT

The present paper introduces a hybrid genetic algorithm for path planning problem with obstacle avoidance. The genetic algorithm is combined with Ray Casting (RC) algorithm, where  RC  is  responsible  to  avoid  obstacles  and  to  find  safe regions  for  emergency  landing.  Thus,  the  path  planning  system must  deal  with  a  non-convex  environment  when  planning  and replanning  trajectories.  The  system  must  also  work  embedded on  the  UAV  running  under  a  Raspberry  Pi  board.  The  hybrid method  is  evaluated  over  50  benchmark  maps  from  literature with  satisfactory  results  reported.

**INDEX TERMS** — hybrid  method,  ray  casting,  genetic  algorithm,path  planning,  UAV,  emergency  landing

## Table of Contents <!-- omit in toc -->

- [Quick start](#quick-start)
- [Publications](#publications)
- [Repository Organization](#repository-organization)
- [Workflow](#workflow)
- [Experimental protocol](#experimental-protocol)
- [Reproduction results](#reproduction-results)
- [GA improvements and studies](#ga-improvements-and-studies)
- [Known limitations](#known-limitations)

## Quick start

Requires Python >= 3.10 (tested on 3.12 / 3.13 with numpy 2.x, pandas 3.x, matplotlib 3.11).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 66 tests, ~10 s
naboo run --out runs/default --workers 4 # modes A, C, F, EMC x 50 maps (resumable)
naboo report runs/default                # tables in the paper's format + figure
```

`naboo run --help` lists every option (modes, maps, executions, budget, `--time-limit 180` for the paper's wall-clock criterion).
The Docker route still exists (`make build`), but is no longer needed. The new Dockerfile is not build-tested.

## Publications

As a product of this research you can find publications relating this topic:

- [(PDF)](./reports/Genetic%20Algorithm%20Applied%20in%20UAV's%20Path%20Planning.pdf) Genetic Algorithm for UAV's Path Planning - published at IEEE CEC 2020
- [(Reproducible Paper)](./reports/Paper%20-%20Genetic%20Algorithm%20Applied%20in%20UAV's%20Path%20Planning.ipynb) Genetic Algorithm for UAV's Path Planning - Jupyter Notebook for Reproducibility
- [(PDF)](http://bdta.sibi.usp.br/directbitstream/46bcc039-bf3c-47a3-960e-87530cf1944d/gustavo%20de%20moura%20souza.pdf) Genetic Algorithm for UAV's Path Planning - Undergrad Monograph

### Cite

To cite this work, use the following Bibtex:

```bibtex
@INPROCEEDINGS{demoura2020,
  author={G. {de Moura Souza} and C. F. M. {Toledo}},
  booktitle={2020 IEEE Congress on Evolutionary Computation (CEC)}, 
  title={Genetic Algorithm Applied in UAV’s Path Planning}, 
  year={2020},
  volume={},
  number={},
  pages={1-8},
  doi={10.1109/CEC48606.2020.9185909}
}
```

## Repository Organization

This repository is organized as follows:

- [`data`](./data) contains all the data used in this work, it is mostly maps and configurations
- [`design`](./design) contains auxiliary files to understand the design of the proposed system
- [`experiments`](./experiments) contains the files for experiments
- [`reports`](./reports) contains textual files that further explain this work (The paper is here!)
- [`src`](./src) contains all the source files
- [`test`](./test) contains testing files to assure everything is working

## Workflow

The path planning algorithm developed, called "Hybrid Genetic Algorithm" receives as input a mission object. The mission is composed of a map definition, an origin waypoint and a destination waypoint. The map contains obstacles, no-fly zones and bonus zones. As output, the algorithm projects the optimal route avoiding obstacles. The image belows instates the workflow of the algorithm.

![Workflow for HGA](./design/hga_workflow.png)

To test the performance of the proposed algorithm, the HGA is run over 50 different complex missions from literature. As a result, the algorithm will provide the best routes, as well as the time each route is produced. An analysis over these results will test each map to see its feasibility and generate a couple of reports. The image belows instates the workflow for the experiments run.

![Workflow for the experiments](./design/experiments_workflow.png)

The codes used to produce the HGA is at the [genetic file](./src/naboo/genetic.py). The codes used to run the test and the analysis is at the [reproducible paper](./reports/Paper%20-%20Genetic%20Algorithm%20Applied%20in%20UAV's%20Path%20Planning.ipynb).

## Experimental protocol

Defined in one file, [`src/naboo/protocol.py`](./src/naboo/protocol.py), so later phases (ES, EP, GP, MOEAs, memetic) are compared under identical conditions.

| Item | Value |
|---|---|
| Problem | 50 benchmark maps, 20 quadrilateral no-fly areas, origin (0,0), destination (0,-10) (the paper text says (-10,0); code and data use (0,-10)) |
| Mission modes | A, C, F (paper Table I), all 20 areas are no-fly |
| Emergency mode | EMC: areas listed in `bonus_regions.txt` become safe zones |
| "Feasible" | no obstacle hit and last waypoint within 2 m of the goal (mission) / inside a safe zone (emergency) |
| Scored object | best individual at the end of the run, 1 run per (mode, map) as in Table II |
| Budget | **7 500 fitness evaluations** (estimate of the paper's 180 s on a Raspberry Pi, see below) |
| Seeds | per run, `sha256(base|mode|map|exec)`; independent of process and hash seed |

Deliberate deviations from the paper / old scripts: evaluation budget instead of wall-clock (the old code only checked the clock at restarts, so runs overshot 180 s, 229 s on average in the shipped data); one RNG per run; mission maps no longer lose the "bonus" areas; mode F uses the same budget as the others (the old helper used 10 s).

**The budget is an estimate.** The shipped raw histories of the author's EMC runs hold a median of 407 (mean 1 058) individuals per run; this implementation produces about 0.08-0.11 history rows per evaluation, so 180 s corresponds to about 5-10 k evaluations. Results depend on it (next section).

## Reproduction results

Percent of best individuals that are feasible (Wilson 95% CI in `results/`). Raw numbers: [`results/`](./results).

| Mode | Paper | 2 500 evals | **7 500 evals** | 20 000 evals | 7 500 evals, 3 seeds pooled (n=150) |
|---|---|---|---|---|---|
| A | 74 | 48 | **62** | 74 | 72 (64-79) |
| C | 92 | 58 | **92** | 96 | 95 (90-97) |
| F | 64 | 62 | **84** | 92 | 83 (76-88) |
| EMC (emergency) | 84 | 86 | **100** | 100 | 99 (95-100) |

(Columns 2-4 use one execution per map, n=50; per-seed spread at 7 500: A 62-84, C 92-96, F 82-84, EMC 96-100.)

What reproduces and what does not:

- **C** (the paper's best mode) reproduces at 7 500 evaluations (92% vs 92%), and **A** is consistent with the paper's 74% at 20 000 and when pooling seeds.
- **F and EMC do not match at the default budget**: both are *better* here (83-84% vs 64%, 99-100% vs 84%). At 2 500 evaluations F (62%) and EMC (86%) match the paper but C (58%) does not, so no single budget reproduces all rows. A plausible, **untested** explanation for F is that the original helper ran it for 10 s instead of 180 s (a smaller budget). 
- **Failure type differs for A**: here A fails by obstacle hits (28%, 0% by distance); the paper reports 0% by obstacle and 26% by distance. In the author's own shipped EMC histories, trimmed to 180 s as the notebook does, 86% of best individuals are feasible and 10% hit an obstacle, so the paper's "no best solution hit an obstacle" is also not what its own data show.
- Conclusions about the *ranking* C > A, F hold only partially (F ~ A here, F < A in the paper); the paper's absolute numbers should not be treated as a hard target.

## GA improvements and studies

New options of `Genetic` / `Subject` (all default to the original algorithm; the default trajectory is bit-identical to before):

| Option | Values | Meaning |
|---|---|---|
| `crossover_ops` | subset of `("OX","BLX")`, `()` = clone parent 1 | crossover operators used |
| `mutation_ops` | subset of `("remove","insert","creep","change")`, `()` = none | mutation operators used |
| `constraint_handling` | `"penalty"` / `"rules"` | `rules`: obstacle hits are a constraint violation, not a weighted term. Feasible beats infeasible, feasible are ranked by cost, infeasible by violation (cost breaks ties) |
| `diversity` | `"restart"` / `"crowding"` / `"immigrants"` | `restart`: original. `crowding`: no restart, a child only competes with the closer parent (route distance). `immigrants`: crowding + the worst `immigrant_frac` replaced by random individuals when a round yields no accepted child |

`naboo study ablation|constraint|population [--modes ..] [--execs ..] [--configs ..] [--evaluations N]` runs paired variants (same seed per mode/map/execution) and writes a table with Wilson CIs, exact McNemar p-values (Holm-corrected) and diversity. Outputs in [`results/studies`](./results/studies).

Findings (budget 7 500 evaluations unless stated; "feasible" as in the protocol):

- **Constraint handling** (modes A/C/F/EMC, n=150 each): `rules` raises the hard obstacle-failure mode A from 72% to 93% (+21 pp, p<0.001); no significant change on C, F, EMC (C 95 -> 89 and EMC 99 -> 98 are within noise).
- **Diversity instead of restart**: population diversity (mean route distance) roughly doubles, but feasibility alone does not improve (A: +5 pp with penalty, n.s.; EMC with immigrants + penalty -7 pp, p=0.017) and feasible paths get longer (median A 12.9 -> 20-24 m). Together with `rules` it is as good as `rules+restart` (A 95% vs 93%, F 89% vs 84%, n.s.).
- **Larger populations at a fixed 7 500 evaluations hurt** (A, penalty+restart: P=10 73%, P=100 62%, P=200 44%): few generations fit in the budget. With 30 000 evaluations (mode A, n=50, single seed) large populations stop hurting and `rules+crowding` reaches 96-100% for every P; `penalty+restart` goes 78% (P=10) -> 88-90% (P=100/200).
- **Operator ablation** (modes A/F, n=50 per variant, one seed; most differences are *not* significant after Holm): removing mutation `insert` (F 84 -> 46%, p<0.001) or running with no mutation (F 84 -> 60%) or only `remove` (F 28%) clearly hurts; `insert` is the essential operator, and `remove` the least useful (dropping it: A 62 -> 80%, F 84 -> 92%, n.s.). Crossover matters little here (OX only / BLX only / none: within +-6 pp).

Caveats: single execution for the ablation, three for the constraint study, two for the population study; conclusions about small differences need more executions. Budget fix: restart populations used to be evaluated past `max_evaluations` (up to +5 evaluations in 3 of 600 shipped runs); the budget is now exact.

## Multi-objective: NSGA-II (length x risk)

`src/naboo/moo.py` solves the bi-objective problem with NSGA-II from [pymoo](https://pymoo.org) (`pip install -e ".[moo]"`).

- Decision vector: `Tmax` accelerations + `Tmax` angular rates + horizon `T` (same genes and dynamics as `Subject`).
- Objectives (min): route length; chance-constraint risk (sum over waypoints and inflated areas of P(collision), Gaussian error `--sigma`, as in `naboo.chance_constraint`).
- Constraints: zero obstacle hits (ray casting) and last waypoint within 2 m of the destination.
- Operators: SBX (eta 15, p 0.9) + polynomial mutation (eta 20), population 100, 7 500 evaluations (protocol budget), seed from `protocol.run_seed`.

```bash
naboo moo --maps 0-49 --out runs/moo --workers 4 --plots   # ~1.3 s per map
```

Writes `runs/moo/NSGA2/map_NN_exec_K.json` (front, routes, hypervolume trace), `summary.csv` and optional PNGs.
Hypervolume uses the fixed reference point `moo.HV_REF = (200 m, 10)`.

## Baselines: A* and RRT*

`src/naboo/baselines.py` adds two classical references, scored with the same collision predicate and feasibility rule as the GA (`pip install -e ".[baselines]"`).

- **A\*** ([networkx](https://networkx.org)): 8-connected grid (`--resolution`, default 0.25 m) over the inflated no-fly areas; deterministic.
- **RRT\***: compact numpy implementation (no extra dependency, works on Windows); goal bias 5%, edge length `--rrt-range`, runs until `--checks` motion checks (default 7 500); seed from `protocol.run_seed`.

```bash
naboo baselines --maps 0-49 --out runs/baselines --workers 4
naboo compare --baselines runs/baselines --ga runs/default --moo runs/moo --out runs/comparison --plots
```

`compare` writes `comparison.md/csv` (feasible %, median length of feasible routes, length relative to A*, median time) and, with `--plots`, one route overlay per map. A motion check is cheaper than a GA fitness evaluation, so the RRT* budget is only loosely comparable to the protocol budget.

## Known limitations

- Not run: the paper's exact protocol (180 s on a Raspberry Pi 3, ~10 h of CPU for the 4 modes), nor a Docker build.
- The notebooks' imports and the `fillna` call were updated, but the notebooks were **not re-executed** end to end.
- `v_min` / `v_max` are accepted but not enforced by the decoding (as in the original). The `chance_constraint` mode is work in progress of the fork and has no experiments yet.
- `reports/helper.py` is a compatibility shim; new code should use `naboo.*`.
