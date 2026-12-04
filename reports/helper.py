"""Compatibility layer for the notebooks in this folder.

The logic now lives in the installable ``naboo`` package (``pip install -e .``); this module keeps
the function names the original notebooks import.  New code should use ``naboo`` directly
(``naboo.maps``, ``naboo.params``, ``naboo.experiment``, ``naboo.protocol``).
"""

import ast
import re
from pathlib import Path

import pandas as pd

from naboo import protocol
from naboo.genetic import Genetic, Subject
from naboo.maps import read_bonus as _read_bonus
from naboo.maps import read_sgl_areas, split_areas
from naboo.model import CartesianPoint, Mapa
from naboo.params import get_parameter as _get_parameter
from naboo.visualization import vis_mapa

_G = {}  # settings shared with run_ags_over_path (formerly module globals set by make_globals)


def make_globals(labels_in, wp_ori_in, wp_des_in, par_RC_in, EXPERIMENTS_PATH_in, MODE_in, EXEC_in):
    _G.update(labels=labels_in, wp_ori=wp_ori_in, wp_des=wp_des_in, par=par_RC_in,
              out=EXPERIMENTS_PATH_in, mode=MODE_in, exec=EXEC_in)


def read_bonus(path):
    return _read_bonus(path)


def separate_areas(areas, indexes):
    return split_areas(areas, indexes)


def sgl_read_areas(lines):
    raise NotImplementedError("use naboo.maps.read_sgl_areas(path)")


def read_sgl(path, **kwargs):
    areas = read_sgl_areas(path)
    if "bonus_index" in kwargs:
        areas_n, areas_b = split_areas(areas, kwargs["bonus_index"])
    else:
        areas_n, areas_b = areas, []
    return Mapa(_G["wp_ori"], _G["wp_des"], areas_n, areas_b, inflation_rate=kwargs["inflation_rate"])


def get_parameter(choice):
    """Parameter set of a mode.  The stop criterion is no longer part of it (see naboo.protocol)."""
    return _get_parameter(choice)


def run_ags_over_path(path, show=False, max_evaluations=protocol.DEFAULT_EVALUATIONS):
    """Run one map (single process) and write ``*_history.csv`` / ``*_best.png`` like the old helper."""
    number = int(Path(path).stem)
    mode, ex = _G["mode"], _G["exec"]
    bonus = _G["labels"][number] if mode.startswith("EM") else None
    mapa = read_sgl(path, inflation_rate=protocol.INFLATION_RATE,
                    **({"bonus_index": bonus} if bonus is not None else {}))
    ag = Genetic(Subject, mapa, px0=mapa.origin.x, py0=mapa.origin.y,
                 seed=protocol.run_seed(mode, number, ex), max_evaluations=max_evaluations,
                 **_G["par"])
    best = ag.run()
    name = f"{_G['out']}mode_{mode}_map_{number:02d}_exec_{ex}"
    pd.DataFrame(ag.history).to_csv(name + "_history.csv", index=False)
    extra = {"show": True} if show else {}
    vis_mapa(mapa, best.get_route(), save=name + "_best.png", **extra)
    return ag


def check_feasibility(x):
    """Label a ``fitness_trace`` (string from the history csv) as in the paper."""
    x = ast.literal_eval(x) if isinstance(x, str) else x
    if x[1] > 0:  # hit an obstacle (max 1 hit)
        return "infeasible"
    elif x[0] > protocol.GOAL_RADIUS:  # away from the destination
        return "verify"
    return "feasible"
