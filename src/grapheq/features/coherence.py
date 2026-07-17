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


# ---------------------------------------------------------------------------
# Subwindow-averaged spectral coherence (magnitude-squared Cij(f))
# ---------------------------------------------------------------------------

# Default bands tuned for volcanic DLF (Eifel): dlf_fres_hz spans 1-8 Hz in
# GenConfig (synthesis.py), so the two coherence bands below bracket the
# resonance frequency range where sub-station-noise DLF signal is expected
# to be phase-coherent across the network.
SPECTRAL_COHERENCE_BANDS_HZ: Tuple[Tuple[float, float], ...] = ((1.0, 5.0), (5.0, 8.0))
N_SPECTRAL_COHERENCE_FEATS = len(SPECTRAL_COHERENCE_BANDS_HZ)


def spectral_coherence_features(arr_i: np.ndarray, arr_j: np.ndarray, dt: float,
                                bands_hz: Tuple[Tuple[float, float], ...] =
                                SPECTRAL_COHERENCE_BANDS_HZ,
                                subwin_s: float = 4.0) -> List[float]:
    """Magnitude-squared spectral coherence Cij(f), averaged over M subwindows.

    Unlike ``coherence_features`` (single full-window cross-correlation),
    this estimates Welch's magnitude-squared coherence
    ``|Pxy(f)|^2 / (Pxx(f) Pyy(f))`` from many overlapping subwindows of
    length ``subwin_s``.  Averaging over M subwindows (instead of one
    cross-correlation over the whole window) is what makes the estimate
    stable when the coherent DLF signal sits below single-station SNR —
    exactly the regime described in the Operator Framework's covariance-
    mediated detection case (Cij(f,t), Def./Eq. for network covariance).

    Returns one float per band: the mean coherence magnitude in [0, 1]
    within that band.  Only the Z-component is used (see ``coherence_features``
    for the same rationale).
    """
    from scipy.signal import coherence as _scipy_coherence

    z_i = arr_i[0].astype(np.float64)
    z_j = arr_j[0].astype(np.float64)
    fs = 1.0 / dt

    nperseg = int(min(max(subwin_s / dt, 8), z_i.size))
    if nperseg < 8 or z_i.size < 2 * nperseg:
        return [0.0] * len(bands_hz)

    f, cxy = _scipy_coherence(z_i, z_j, fs=fs, nperseg=nperseg,
                              noverlap=nperseg // 2)

    feats = []
    for flo, fhi in bands_hz:
        mask = (f >= flo) & (f <= fhi)
        if not np.any(mask):
            feats.append(0.0)
        else:
            feats.append(float(np.clip(np.mean(cxy[mask]), 0.0, 1.0)))
    return feats


@register("edge_feature", "coherence_spectral", dim=N_SPECTRAL_COHERENCE_FEATS)
def coherence_spectral_edge(arr_i: np.ndarray, arr_j: np.ndarray, dt: float,
                            meta_i: dict, meta_j: dict) -> List[float]:
    """Registered wrapper: subwindow-averaged spectral coherence for an edge.

    Add ``coherence_spectral`` to ``features.edge`` in the config to enable.
    Requires scipy.  Complements ``coherence_cc``; combine both for an
    ablation comparison.
    """
    return spectral_coherence_features(arr_i, arr_j, dt)
