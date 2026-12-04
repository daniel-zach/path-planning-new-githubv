"""GA parameter sets ("modes") - Table I of the paper plus the emergency-landing variants.

Cost naming vs. the paper (Table I): ``C_d`` is the paper's *Destination Cost* (C_dist),
``C_obs`` obstacle, ``C_con`` consumption, ``C_cur`` curvature, ``C_t`` DNA length.
``C_dist`` (route length, weight 1 in every mode) is an extra term of the code.
"""

from copy import deepcopy

_COMMON = {
    "taxa_cross": 5,
    "population_size": 10,
    "C_dist": 1,
    "C_z_bonus": 0,
    "v_min": -3.0,
    "v_max": 3.0,
    "e_min": -3,
    "e_max": 3,
    "a_min": -2.0,
    "a_max": 2.0,
    "T_min": 1,
    "T_max": 25,
    "mutation_prob": 0.7,
    "gps_imprecision": 1,
    "planning_mode": "planning",
}


def _mode(**overrides):
    d = dict(_COMMON)
    d.update(overrides)
    return d


# Modes B, D, E, G and EMD of the old reports/helper.py are gone: they differed from A / C / EMC
# only by the wall-clock limit (now part of the protocol) or by velocity bounds that the
# decoding never enforces, i.e. they were duplicates.
#
# `max_exec_time` is intentionally absent: the stop criterion belongs to the experimental
# protocol (see naboo.protocol), not to the algorithm configuration.
MODES = {
    # --- mission planning (paper Table I / II) -------------------------------------
    "A": _mode(C_d=10000, C_obs=10000, C_con=500, C_cur=100, C_t=100,
               v_min=11.1, v_max=30.5),
    "C": _mode(C_d=100, C_obs=1000, C_con=0, C_cur=0, C_t=10),
    "F": _mode(C_d=100, C_obs=1000, C_con=10, C_cur=10, C_t=10),
    # --- emergency landing (paper "Emergency Landing" section; best = EMC) ---------
    "EMA": _mode(C_d=0, C_obs=10000, C_con=500, C_cur=100, C_t=100, C_z_bonus=-1000,
                 planning_mode="emergency"),
    "EMB": _mode(C_d=0, C_obs=10000, C_con=10, C_cur=10, C_t=10, C_z_bonus=-10000,
                 planning_mode="emergency"),
    "EMC": _mode(C_d=0, C_obs=10000, C_con=10, C_cur=10, C_t=10, C_z_bonus=-10000,
                 population_size=25, planning_mode="emergency"),
    # --- chance-constraint variant (work in progress of the fork) ------------------
    "CCC": _mode(C_d=0, C_obs=1, C_con=10, C_cur=10, C_t=10, C_z_bonus=-10000,
                 population_size=25, planning_mode="chance_constraint"),
}

# Which scenario (map semantics + feasibility definition) each mode belongs to.
SCENARIO = {m: ("emergency" if p["planning_mode"] == "emergency" else "mission")
            for m, p in MODES.items()}


def get_parameter(mode):
    """Return a fresh copy of the parameter dict of ``mode``."""
    try:
        return deepcopy(MODES[mode])
    except KeyError:
        raise KeyError(f"unknown mode {mode!r}; available: {sorted(MODES)}") from None
