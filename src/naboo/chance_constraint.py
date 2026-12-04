"""Chance-constraint obstacle risk (work in progress of the fork; formerly ``src/chance_constraint``).

Used by ``Genetic(planning_mode="chance_constraint")``: instead of counting hits, each waypoint
contributes the probability of colliding with each (inflated) no-fly area, assuming a Gaussian
position error with standard deviation ``uncertainty`` (GPS imprecision, metres).
"""

import math

from naboo.model import Vector
from naboo.utils import pairwise_circle, _prob_collision


def distance_point_line(P, A, B, return_normal=False):
    """Signed distance between the point P and the line that crosses the points A and B."""

    # Director vector of line
    D = Vector((A.x - B.x), (A.y - B.y))

    # Normalized normal vector of line AB
    aux = math.sqrt(D.y**2 + D.x**2)
    N = Vector((D.y / aux), ((-D.x) / aux))

    b = N.x * A.x + N.y * A.y

    distance = P.x * N.x + P.y * N.y - b

    if return_normal:
        return distance, N

    return distance


def chance_constraint(P, obs, uncertainty=1):
    """Probability that a point P with Gaussian error collides with the convex area ``obs``."""
    distances = [distance_point_line(P, A, B) for A, B in pairwise_circle(obs)]
    return _prob_collision(max(distances), uncertainty)
