"""Inter-station coherence features for graph edges (Operator Framework Def. 5.1)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from scipy.signal import correlate as _scipy_correlate

from ..registry import register

N_COHERENCE_FEATS = 4  # [maxcc_z, lag_norm, coh_lf, coh_hf]


def _bandpass_simple(x: np.ndarray, dt: float, flo: float, fhi: float,
                     order: int = 4) -> np.ndarray:
    """Butterworth bandpass via scipy (used only for edge feature computation)."""
    from scipy.signal import butter, lfilter
    nyq = 0.5 / dt
    flo = max(flo, 1e-3)
    fhi = min(fhi, 0.95 * nyq)
    if flo >= fhi:
        return x.astype(np.float32)
    b, a = butter(order, [flo / nyq, fhi / nyq], btype="band")
    return lfilter(b, a, x).astype(np.float32)


def coherence_features(arr_i: np.ndarray, arr_j: np.ndarray, dt: float,
                       max_lag_s: float = 8.0,
                       bands_hz: Tuple = ((0.5, 3.0), (3.0, 10.0))) -> List[float]:
    """Inter-station coherence features for a station pair (i, j).

    The Operator Framework (Def. 5.1) separates the geometric graph from the
    covariance/coherence graph.  Coherence is the information that A6-DFMSD
    exploits manually — without it the GNN lacks the most important cross-station
    evidence for weak, emergent LF signals.

    Inputs: arr_i, arr_j are (3, T) arrays after per-node normalisation.
    Returns (list of 4 floats):
        [maxcc_z, lag_norm, coh_lf, coh_hf]
      maxcc_z  : max normalised |cross-correlation| on Z in [0, 1]
      lag_norm : lag of the max in [-1, 1] (scaled by max_lag_s)
      coh_lf   : maxcc on Z in the 0.5–3 Hz band
      coh_hf   : maxcc on Z in the 3–10 Hz band

    Only Z-component is used: horizontal coherence is orientation-dependent
    and therefore sensitive to StationXML errors.  Values are clipped to
    [-1, 1] / [0, 1] to prevent numerical outliers.
    """
    z_i = arr_i[0].astype(np.float32)
    z_j = arr_j[0].astype(np.float32)
    T_ = z_i.size

    def _l2(x):
        n = float(np.sqrt(np.dot(x, x)))
        return x / n if n > 1e-12 else x

    z_i_n = _l2(z_i)
    z_j_n = _l2(z_j)

    max_lag = int(min(max_lag_s / dt, T_ // 2 - 1))
    if max_lag <= 0:
        return [0.0] * N_COHERENCE_FEATS

    cc = _scipy_correlate(z_i_n, z_j_n, mode="full", method="fft")
    center = T_ - 1
    cc = cc[center - max_lag: center + max_lag + 1]
    idx = int(np.argmax(np.abs(cc)))
    maxcc_z = float(np.clip(np.abs(cc[idx]), 0.0, 1.0))
    lag = idx - max_lag
    lag_norm = float(np.clip(lag / max_lag, -1.0, 1.0))

    band_feats = []
    for flo, fhi in bands_hz:
        zi_b = _l2(_bandpass_simple(z_i, dt, flo, fhi))
        zj_b = _l2(_bandpass_simple(z_j, dt, flo, fhi))
        cc_b = _scipy_correlate(zi_b, zj_b, mode="full", method="fft")
        cc_b = cc_b[center - max_lag: center + max_lag + 1]
        band_feats.append(float(np.clip(np.abs(cc_b).max(), 0.0, 1.0)))

    return [maxcc_z, lag_norm] + band_feats


@register("edge_feature", "coherence_cc", dim=N_COHERENCE_FEATS)
def coherence_cc_edge(arr_i: np.ndarray, arr_j: np.ndarray, dt: float,
                      meta_i: dict, meta_j: dict) -> List[float]:
    """Registered wrapper: cross-correlation coherence for an edge.

    Add ``coherence_cc`` to ``features.edge`` in the config to enable.
    Requires scipy.  Computationally expensive (O(T) per edge pair).
    """
    return coherence_features(arr_i, arr_j, dt)
