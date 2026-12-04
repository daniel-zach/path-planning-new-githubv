"""Benchmark maps I/O (SGL files from the literature + bonus-region labels).

The 50 maps (``data/maps/SGL/NonRegular/NN.sgl``) have 20 quadrilateral no-fly areas each.
``data/maps/b_n/bonus_regions.txt`` has one line per map with the indices of the areas that
become *safe landing zones* in the emergency-landing experiment.
"""

import os
import re
from pathlib import Path

from naboo.model import CartesianPoint, Mapa

N_MAPS = 50


def data_dir():
    """Root of the ``data`` folder: $NABOO_DATA_DIR, else ``<repo>/data`` (source checkout)."""
    env = os.environ.get("NABOO_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def sgl_path(map_id, root=None):
    return Path(root or data_dir()) / "maps" / "SGL" / "NonRegular" / f"{int(map_id):02d}.sgl"


def read_bonus(path=None):
    """Return ``[[area_index, ...], ...]`` - one list per map (row i <-> map i)."""
    path = Path(path) if path else data_dir() / "maps" / "b_n" / "bonus_regions.txt"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append([int(v) for v in line.split(",")])
    return rows


def read_sgl_areas(path):
    """Parse an SGL file into a list of polygons (lists of ``CartesianPoint``)."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    # lines[0] = "<number of polygons>", lines[1] = count, then (header, xs, ys) triplets
    n_polygons = int(lines[1])
    body = lines[2:]
    if len(body) != 3 * n_polygons:
        raise ValueError(f"{path}: expected {n_polygons} polygons, found {len(body) / 3}")

    areas = []
    for i in range(n_polygons):
        xs = [float(v) for v in body[3 * i + 1].split(",")]
        ys = [float(v) for v in body[3 * i + 2].split(",")]
        areas.append([CartesianPoint(x, y) for x, y in zip(xs, ys)])
    return areas


def split_areas(areas, bonus_indexes):
    """Split into (no-fly areas, bonus areas) by index."""
    bonus = set(bonus_indexes)
    areas_n = [a for i, a in enumerate(areas) if i not in bonus]
    areas_b = [a for i, a in enumerate(areas) if i in bonus]
    return areas_n, areas_b


def map_id_from_path(path):
    """``.../27.sgl`` -> 27 (uses only the file stem, never the directory names)."""
    m = re.fullmatch(r"(?:map_)?(\d+)", Path(path).stem)
    if not m:
        raise ValueError(f"cannot infer map id from {path}")
    return int(m.group(1))


def load_map(map_id, scenario, origin=(0.0, 0.0), destination=(0.0, -10.0),
             inflation_rate=0.1, root=None):
    """Build the :class:`~naboo.model.Mapa` of a benchmark map for an experiment scenario.

    scenario = "mission"    -> all 20 areas are no-fly zones (paper Table II, modes A/C/F)
    scenario = "emergency"  -> the areas listed in bonus_regions.txt are safe landing zones
    """
    areas = read_sgl_areas(sgl_path(map_id, root))
    if scenario == "mission":
        areas_n, areas_b = areas, []
    elif scenario == "emergency":
        bonus = read_bonus(Path(root) / "maps" / "b_n" / "bonus_regions.txt" if root else None)
        areas_n, areas_b = split_areas(areas, bonus[int(map_id)])
    else:
        raise ValueError("scenario must be 'mission' or 'emergency'")
    return Mapa(
        CartesianPoint(*origin),
        CartesianPoint(*destination),
        areas_n,
        areas_b,
        inflation_rate=inflation_rate,
    )
