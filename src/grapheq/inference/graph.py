"""Graph construction for sliding-window inference.

This module wraps the shared ``build_graph_from_arrays`` core from
``grapheq.data.io`` so that inference graphs are byte-identical to
training graphs.  It adds two inference-specific helpers:

  * ``knn_stations``  — keep only the k stations with the strongest
                        signal (MAD-based), since the GNN was trained
                        on 4–12 stations per graph.
  * ``is_trace_ok``   — reject traces with gaps, fills, or clipping.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..data.io import build_graph_from_arrays, DEFAULT_NODE_NORMALIZER
from ..data.schema import Graph


# ---------------------------------------------------------------------------
# Station selection (kNN by signal strength)
# ---------------------------------------------------------------------------

def knn_stations(station_data: Dict[str, np.ndarray],
                 coords: Dict[str, Tuple[float, float]],
                 k: int) -> Dict[str, np.ndarray]:
    """Reduce a large station set to the *k* stations with the strongest
    signal, so graph size stays in the training range and noisy distant
    stations don't dilute the pooling.

    We rank by MAD (median absolute deviation) rather than RMS because RMS
    is dominated by single glitches, while MAD reliably tells whether a
    channel carries energy.
    """
    if len(station_data) <= k:
        return station_data
    scores = {key: float(np.median(np.abs(arr - np.median(arr))))
              for key, arr in station_data.items()}
    top_k = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return {s: station_data[s] for s in top_k}


# ---------------------------------------------------------------------------
# Per-trace quality control
# ---------------------------------------------------------------------------

def is_trace_ok(arr: np.ndarray, max_gap_frac: float = 0.10,
                clip_sigma: float = 50.0) -> bool:
    """Reject traces with gaps, fill-with-constant artefacts, or clipping.

    Criteria:
      * NaN/Inf fraction below ``max_gap_frac``
      * No long zero-difference runs (a fill mask shows up here)
      * Peak-to-(MAD-derived-sigma) ratio below ``clip_sigma``
    """
    flat = arr.flatten()
    n_bad = int(np.sum(~np.isfinite(flat)))
    if n_bad / flat.size > max_gap_frac:
        return False
    clean = flat[np.isfinite(flat)]
    if clean.size == 0:
        return False
    diffs = np.diff(clean)
    zero_runs = np.sum(diffs == 0)
    if zero_runs / max(len(diffs), 1) > max_gap_frac:
        return False
    mad = float(np.median(np.abs(clean - np.median(clean))))
    if mad > 0 and np.abs(clean).max() / (mad / 0.6745) > clip_sigma:
        return False
    return True


# ---------------------------------------------------------------------------
# Inference graph build (wraps the training core)
# ---------------------------------------------------------------------------

def build_inference_graph(
        station_data: Dict[str, np.ndarray],
        coords: Dict[str, Tuple[float, float]],
        T: int,
        dt: float,
        edge_features: List[str],
        node_normalizer: str = DEFAULT_NODE_NORMALIZER,
) -> Optional[Tuple[Graph, List[str]]]:
    """Build an inference graph from a dict of station arrays.

    Parameters
    ----------
    station_data
        Mapping ``{"NET.STA": (3, T_raw) float32}``.  Component order ZNE.
    coords
        Mapping ``{"NET.STA": (lat, lon)}``.
    T
        Window length in samples (from the checkpoint).
    dt
        Sampling interval in seconds (= 1 / target_sps).
    edge_features
        Ordered list of registered edge-feature names (from the checkpoint).
    node_normalizer
        Registered node normaliser name (from the checkpoint).

    Returns
    -------
    ``(graph, stations)`` or ``None`` if fewer than 2 valid stations.

    Notes
    -----
    The synthetic generator labels stations as ``"S00"``…``"S99"`` without
    the network prefix.  Real-data station codes are ``"NET.STA"``.  We
    pass them through as-is — only the *order* matters for matching
    waveforms to coordinates.
    """
    if len(station_data) < 2:
        return None

    # Flatten station_data into (data, codes, stations_meta) form that
    # build_graph_from_arrays expects.  The shared core handles the rest:
    # normalisation, edge features, node_amp side-channel, magnitude.
    #
    # group_by_station parses codes as ".STA..COMP" and uses parts[1] as the
    # station key.  Real NET.STA strings (e.g. "BQ.DREG") contain a dot and
    # would be split incorrectly.  Map them to synthetic aliases S00…S99 that
    # match the training-data code format, then map back afterwards.
    stas_order = list(station_data.keys())
    alias_of = {sta: f"S{i:02d}" for i, sta in enumerate(stas_order)}
    real_of  = {v: k for k, v in alias_of.items()}

    rows: List[np.ndarray] = []
    codes: List[str] = []
    stations_meta = []
    for sta in stas_order:
        alias = alias_of[sta]
        arr = station_data[sta]                       # (3, T_raw)
        for ci, comp in enumerate("ZNE"):
            rows.append(arr[ci])
            codes.append(f".{alias}..{comp}")
        lat, lon = coords[sta]
        stations_meta.append({
            "sta": alias, "lat": float(lat), "lon": float(lon),
            "dist_m": None, "az_deg": None,
        })
    data = np.stack(rows, axis=0).astype(np.float32)

    # Minimal label: no event_id, no event_class label, no phases, no mag.
    # The shared core treats missing fields as NaN/False side channels.
    label = {
        "stations": stations_meta,
        "event_class": "NOISE",      # irrelevant for inference but required
    }

    result = build_graph_from_arrays(
        data, codes, dt, label, T,
        edge_features=edge_features,
        node_normalizer=node_normalizer,
    )
    if result is None:
        return None
    graph, stas_aliases = result
    return graph, [real_of.get(a, a) for a in stas_aliases]
