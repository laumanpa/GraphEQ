"""Geometry-based edge features (registered built-ins)."""
from __future__ import annotations

import math
from typing import List

import numpy as np

from ..registry import register
from ..data.schema import geodesic_dist_az

_DIST_SCALE = 50_000.0  # normalise distance to ~O(1) for ~50 km inter-station spacing


@register("edge_feature", "geodesic", dim=3)
def geodesic_edge(arr_i: np.ndarray, arr_j: np.ndarray, dt: float,
                  meta_i: dict, meta_j: dict) -> List[float]:
    """Great-circle distance + sin/cos azimuth between two stations.

    Returns [d / 50 km, sin(az), cos(az)] — three floats in [-1, 1] / [0, ~].

    This is the fundamental topology feature: it tells the GNN how far apart
    stations are and in which direction.  Always include this in ``features.edge``.
    """
    d, az = geodesic_dist_az(meta_i["lat"], meta_i["lon"],
                              meta_j["lat"], meta_j["lon"])
    return [d / _DIST_SCALE, math.sin(az), math.cos(az)]
