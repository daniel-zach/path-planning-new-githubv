"""The experimental protocol, fixed in one place.

Everything that defines *what an experiment is* lives here, so results are comparable across
algorithms (GA today; ES / EP / GP / MOEAs / memetic in the next phases of the project).

Paper being reproduced: G. de Moura Souza and C. F. M. Toledo, "Genetic Algorithm Applied in
UAV's Path Planning", IEEE CEC 2020.

Differences between the paper / original scripts and this protocol (all deliberate):

* **Stop criterion.**  Paper: 180 s of wall clock on a Raspberry Pi 3.  Wall-clock budgets make
  the result depend on the machine and on the load (and the original code only checked the clock
  at population restarts, so runs overshot: 229 s on average in the shipped EMC data), so the
  default budget is a number of fitness evaluations (``DEFAULT_EVALUATIONS``), enforced exactly.
  The paper's criterion is still available (``--time-limit 180``).
* **Seeds.**  One independent ``random.Random`` per run, seeded from ``(mode, map, execution)``.
  The original notebook seeded the global RNG once in the parent of a ``multiprocessing.Pool``.
* **Mission maps.**  All 20 areas of a map are no-fly zones (as in the paper text).  The old
  ``reports/helper.py`` removed the areas listed in ``bonus_regions.txt`` for *every* mode.
* **Time limit of mode F.**  The old helper used 10 s for mode F while the paper states 180 s for
  all modes; the same budget is now used for every mode.
* **What is scored.**  The *best individual at the end of the run* (min fitness) - one run per
  map and mode, as in the paper's Table II - not every individual ever generated.
"""

import hashlib

PROTOCOL_VERSION = "1.0"

# Origin / destination: data/maps/SGL/Config2D.sgl ("start state 0,0", "end point 0,-10").
# (The paper text writes the destination as (-10, 0); the code and data use (0, -10).)
ORIGIN = (0.0, 0.0)
DESTINATION = (0.0, -10.0)
INFLATION_RATE = 0.1  # no-fly areas are inflated by 0.1 m for the obstacle penalty

GOAL_RADIUS = 2.0  # "Feasible": last waypoint within 2 m of the destination and no obstacle hit
N_MAPS = 50
MAP_IDS = tuple(range(N_MAPS))

PAPER_TIME_LIMIT_S = 180

# Default budget of one run, in fitness evaluations.
#
# CALIBRATION (evidence-based): the paper's budget is 180 s on a Raspberry Pi, which cannot be
# replayed on other hardware.  The repository ships the raw histories of the author's own
# emergency-landing runs (experiments/results/mode_EMC, mode EMC, 50 maps).  Per run they hold a
# median of 407 / mean of 1058 individuals born within 180 s, while this implementation produces
# ~0.08-0.11 history rows per fitness evaluation.  That puts the author's 180 s at roughly 5k
# (median) to 10k (mean) evaluations; 7.5k is the middle of that range.  It is an ESTIMATE:
# `naboo run --evaluations N` re-runs the protocol with any other budget, and results must be
# read together with their sensitivity to N.
DEFAULT_EVALUATIONS = 7_500

BASE_SEED = "Genetic Algorithm Applied in UAV's Path-Planning"  # the string used in the notebook

# Paper results (Table II and the "Emergency Landing" section), percent of the 50 maps.
PAPER_TABLE_II = {
    "A": {"feasible": 74.0, "infeasible_distance": 26.0, "infeasible_obstacle": 0.0},
    "C": {"feasible": 92.0, "infeasible_distance": 8.0, "infeasible_obstacle": 0.0},
    "F": {"feasible": 64.0, "infeasible_distance": 36.0, "infeasible_obstacle": 0.0},
}
PAPER_EMERGENCY = {"EMC": {"feasible": 84.0, "infeasible_obstacle": 0.0}}
PAPER_REFERENCE = {**PAPER_TABLE_II, **PAPER_EMERGENCY}


def run_seed(mode, map_id, exec_id, base_seed=BASE_SEED):
    """Deterministic 64-bit seed for one run (independent of process / python hash seed)."""
    key = f"{base_seed}|{mode}|{int(map_id)}|{int(exec_id)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
