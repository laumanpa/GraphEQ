"""Core data types: constants, geometry helpers, Graph dataclass."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    import torch

R_EARTH = 6371000.0
CLASSES = ["NOISE", "VT", "LF", "DLF", "HYBRID"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Bump when Graph fields change to invalidate the on-disk graph cache.
SCHEMA_VERSION = 4

# Max number of station picks kept per node (multi-event windows can have more
# than one true onset per station; extras beyond this are dropped, earliest first).
K_MAX_PICKS = 4


def geodesic_dist_az(lat1: float, lon1: float, lat2: float, lon2: float):
    """Distance [m] and azimuth [rad] from point 1 to point 2 (haversine)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    dist = 2 * R_EARTH * math.asin(min(1.0, math.sqrt(a)))
    y = math.sin(dlmb) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlmb)
    az = math.atan2(y, x)
    return dist, az


def ne_to_latlon(lat0: float, lon0: float, north_m: float, east_m: float):
    """Simple equirectangular approximation (sufficient for local distances)."""
    lat = lat0 + np.rad2deg(north_m / R_EARTH)
    lon = lon0 + np.rad2deg(east_m / (R_EARTH * np.cos(np.deg2rad(lat0))))
    return float(lat), float(lon)


@dataclass
class Graph:
    x: torch.Tensor           # (N, 3, T)
    edge_index: torch.Tensor  # (2, E) long
    edge_attr: torch.Tensor   # (E, edge_dim) float
    y: int                    # class index
    node_p: torch.Tensor      # (N,) normalised P-onset position or NaN
    node_mask: torch.Tensor   # (N,) bool: valid P within window
    node_amp: torch.Tensor    # (N, 2) log10(sigma) and log10(dist_m + eps)
    mag: float                # event magnitude (NaN for NOISE)
    mag_valid: bool           # False for NOISE or missing label
    # Multi-event picks: up to K_MAX_PICKS onsets per station, in encoder-output
    # bin units (fractional), sorted earliest-first. NaN / False where unused.
    node_picks: torch.Tensor = None       # (N, K_MAX_PICKS) float
    node_pick_mask: torch.Tensor = None   # (N, K_MAX_PICKS) bool
    # Phase 1: STF identifiable summary  psi_STF
    stf_fc: float = float("nan")       # median-power frequency [Hz]
    stf_n: float = float("nan")        # high-frequency amplitude spectral slope
    stf_dur: float = float("nan")      # STF duration [s]
    stf_centroid: float = float("nan") # power-weighted spectral centroid [Hz]
    stf_complex: float = float("nan")  # normalised spectral entropy [0, 1]
    stf_valid: bool = False            # False for NOISE or missing STF label
    # Phase 2: source physics supervision
    src_depth: float = float("nan")    # log10(depth_km), NaN for NOISE
    src_clvd: float = float("nan")     # CLVD fraction [0, 1], NaN for NOISE
    src_iso: float = float("nan")      # ISO fraction [0, 1], NaN for NOISE
    src_valid: bool = False            # False for NOISE or missing label
