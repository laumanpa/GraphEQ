"""Per-node waveform normalisation and channel grouping utilities."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..registry import register


def group_by_station(data: np.ndarray, codes: List[str],
                     comps: Tuple[str, ...] = ("Z", "N", "E")) -> Dict[str, np.ndarray]:
    """(n_channels, T) array + channel codes -> {sta: (3, T) ordered by comps}."""
    by_sta: Dict[str, Dict[str, np.ndarray]] = {}
    for row, code in zip(data, codes):
        parts = code.split(".")
        sta, comp = parts[1], parts[-1]
        by_sta.setdefault(sta, {})[comp] = row
    out = {}
    T = data.shape[1]
    for sta, d in by_sta.items():
        chans = [d.get(c, np.zeros(T, dtype=np.float32)) for c in comps]
        out[sta] = np.stack(chans, axis=0).astype(np.float32)
    return out


def fix_length(x: np.ndarray, T: int) -> np.ndarray:
    """Bring (C, t) to fixed length T: zero-pad on the right or crop."""
    c, t = x.shape
    if t == T:
        return x
    if t > T:
        return x[:, :T]
    out = np.zeros((c, T), dtype=x.dtype)
    out[:, :t] = x
    return out


def normalize_node(x: np.ndarray, return_sigma: bool = False):
    """Robust per-node normalisation for real-data traces.

    Issues with x.std() on real traces:
      - Clips/glitches inflate std -> under-normalisation of the signal.
      - Gaps (constant fill sections) -> std ~ 0 -> division explodes.
      - Cultural transients -> std driven by a single spike.

    Solution: MAD (Median Absolute Deviation) as a robust estimator
    (sigma_hat = MAD / 0.6745 is consistent with std for normal distributions).
    Additionally hard-clips to ±10 sigma: glitches are bounded, but
    seismic amplitudes (typically < 8 sigma after filtering) are unchanged.

    If return_sigma=True the robust sigma value before normalisation is also
    returned.  This scalar carries the information that per-node normalisation
    otherwise discards — critical for magnitude estimation.
    """
    x = np.where(np.isfinite(x), x, 0.0).astype(np.float32)
    mad = float(np.median(np.abs(x - np.median(x))))
    sigma = max(mad / 0.6745, 1e-6)
    out = np.clip(x / sigma, -10.0, 10.0).astype(np.float32)
    if return_sigma:
        return out, sigma
    return out


@register("node_normalizer", "waveform_mad")
def waveform_mad(arr: np.ndarray, meta: dict) -> Tuple[np.ndarray, float]:
    """MAD-based robust normaliser (registered built-in).

    Signature required by all registered node normalisers:
      (arr: (3, T) float32, meta: dict) -> (normalised_arr: (3, T), sigma: float)

    *sigma* is the robust amplitude estimate before normalisation.
    It is stored as ``node_amp`` and used by the magnitude head.
    """
    return normalize_node(arr, return_sigma=True)
