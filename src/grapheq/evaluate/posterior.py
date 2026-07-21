"""MDN class posterior — Eq. (16)-(17) from the paper.

The NPE operator (MDNHead) yields a posterior distribution q_θ(ϑ|d) over the
joint 8-dimensional source parameter space

    ϑ = [log10_fc, n_falloff, log10_dur, log10_centroid, complexity,   (STF, 5)
         log10_depth_km, clvd_frac, iso_frac]                           (source, 3)

Class probabilities are recovered by integrating this posterior over class-
specific parameter regions R_c:

    p(c | d) = ∫_{R_c} q_θ(ϑ | d) dϑ        [Eq. 17]

The integral is estimated by Monte-Carlo sampling from the MDN:

    p(c | d) ≈ (1/S) Σ_s 𝟙[ϑ^(s) ∈ R_c],   ϑ^(s) ~ q_θ(·|d)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Parameter indices in ϑ
# ---------------------------------------------------------------------------

PARAM_NAMES = [
    "log10_fc",       # 0  log10(fc_hz)
    "n_falloff",      # 1  amplitude spectral slope above fc
    "log10_dur",      # 2  log10(dur_s)
    "log10_centroid", # 3  log10(centroid_hz)
    "complexity",     # 4  normalised spectral entropy [0, 1]
    "log10_depth_km", # 5  log10(depth_km)
    "clvd_frac",      # 6  CLVD fraction [0, 1]
    "iso_frac",       # 7  ISO fraction [0, 1]
]

# ϑ index for each named parameter
PARAM_IDX: Dict[str, int] = {name: i for i, name in enumerate(PARAM_NAMES)}


# ---------------------------------------------------------------------------
# Class-specific parameter regions R_c (hard box boundaries)
#
# All values are in the SAME scale that the training code uses:
#   log10_fc_hz        [log10]   (io.py: _safe_log10)
#   log10_dur_s        [log10]
#   log10_centroid_hz  [log10]
#   log10_depth_km     [log10]   (io.py: np.log10(depth_m / 1000))
#
# Ranges are slightly wider than the synthesis config so that the boundary
# acts as a soft selector rather than a hard gate.
# ---------------------------------------------------------------------------

CLASS_REGIONS: Dict[str, Dict[str, tuple]] = {
    "VT": {
        "log10_fc":       (math.log10(1.5),  math.log10(25.0)),  # ~2–20 Hz
        "log10_dur":      (math.log10(0.04), math.log10(1.2)),   # 0.05–0.6 s
        "log10_depth_km": (math.log10(0.8),  math.log10(15.0)),  # 1–12 km
    },
    "LF": {
        "log10_fc":       (math.log10(0.25), math.log10(4.5)),   # 0.4–3 Hz
        "log10_dur":      (math.log10(0.5),  math.log10(25.0)),  # 2–14 s
        "log10_depth_km": (math.log10(0.3),  math.log10(7.0)),   # 0.5–5 km
    },
    "DLF": {
        "log10_fc":       (math.log10(0.5),  math.log10(12.0)),  # 1–8 Hz
        "log10_dur":      (math.log10(0.5),  math.log10(25.0)),  # 1.5–10 s
        "log10_depth_km": (math.log10(7.0),  math.log10(50.0)),  # 10–42 km
    },
    "HYBRID": {
        "log10_fc":       (math.log10(0.5),  math.log10(12.0)),  # 1–8 Hz
        "log10_dur":      (math.log10(0.05), math.log10(25.0)),  # wide: brittle + resonant
        "log10_depth_km": (math.log10(5.0),  math.log10(50.0)),  # 8–40 km
    },
}

CLASS_ORDER = ["NOISE", "VT", "LF", "DLF", "HYBRID"]


# ---------------------------------------------------------------------------
# MDN sampling
# ---------------------------------------------------------------------------

def sample_mdn(pi: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
               n_samples: int) -> torch.Tensor:
    """Draw n_samples from the MDN posterior for each batch element.

    Args:
        pi:      (B, K) — mixture weight logits (raw, before softmax)
        mu:      (B, K, D) — component means
        logvar:  (B, K, D) — component log-variances
        n_samples: number of Monte-Carlo samples per event

    Returns:
        samples: (B, n_samples, D) — drawn from q_θ(ϑ | d)
    """
    B, K, D = mu.shape
    probs = F.softmax(pi, dim=-1)                      # (B, K)
    comp = torch.multinomial(probs, n_samples, replacement=True)  # (B, n_samples)
    b_idx = torch.arange(B, device=mu.device).unsqueeze(1).expand(B, n_samples)
    mu_sel = mu[b_idx, comp]                           # (B, n_samples, D)
    std_sel = (logvar * 0.5).exp()[b_idx, comp]        # (B, n_samples, D)
    eps = torch.randn_like(mu_sel)
    return mu_sel + std_sel * eps


# ---------------------------------------------------------------------------
# Class posterior via MC integration (Eq. 17)
# ---------------------------------------------------------------------------

def mdn_class_posterior(
    pi: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    n_samples: int = 4000,
    class_order: Optional[List[str]] = None,
    regions: Optional[Dict[str, Dict[str, tuple]]] = None,
) -> torch.Tensor:
    """Estimate p(c | d) by MC integration over the MDN posterior.

    Implements Eq. (17):  p(c | d) ≈ mean_s 𝟙[ ϑ^(s) ∈ R_c ], with one
    correction to the naive reading of that formula: R_c must partition the
    parameter space for this to be a proper probability. CLASS_REGIONS'
    boxes are NOT disjoint by construction (e.g. DLF's box is fully nested
    inside HYBRID's on every shared dimension in this project's synthesis
    parameterisation -- verified empirically, not just in the nominal
    ranges) -- so checking each region independently double-counts samples
    that land in an overlap, inflating whichever class's box happens to be
    bigger regardless of model quality.

    Each MC sample is instead assigned to at most ONE region: the smallest
    (most specific) region it falls inside, following the standard
    most-specific-match convention for nested categories. A sample matching
    no region counts toward NOISE. This makes R_c a true partition, so
    probabilities are automatically normalised (the final divide is now
    just float-precision cleanup, not compensating for overlap).

    Args:
        pi, mu, logvar : MDN head outputs — shapes (B,K), (B,K,D), (B,K,D).
        n_samples      : MC samples per event (higher → lower variance).
        class_order    : class names in the desired output order.
        regions        : override for CLASS_REGIONS.

    Returns:
        probs : (B, n_classes) class probability tensor (sums to 1 per row).
    """
    if class_order is None:
        class_order = CLASS_ORDER
    if regions is None:
        regions = CLASS_REGIONS

    samples = sample_mdn(pi, mu, logvar, n_samples)    # (B, n_samples, D)
    B, n_samp = samples.shape[0], samples.shape[1]
    n_classes = len(class_order)
    event_classes = [c for c in class_order if c != "NOISE"]

    masks, volumes = [], []
    for cls in event_classes:
        region = regions.get(cls, {})
        mask = torch.ones(B, n_samp, dtype=torch.bool, device=samples.device)
        vol = 1.0
        for param_name, (lo, hi) in region.items():
            idx = PARAM_IDX[param_name]
            v = samples[:, :, idx]
            mask &= (v >= lo) & (v <= hi)
            vol *= max(float(hi - lo), 1e-12)
        masks.append(mask)
        volumes.append(vol)

    probs = torch.zeros(B, n_classes, device=pi.device)
    if event_classes:
        mask_stack = torch.stack(masks, dim=0)                      # (C, B, S)
        vol_stack = torch.tensor(volumes, device=samples.device).view(-1, 1, 1)
        # Smallest matching region wins: rank non-matches as +inf so argmin
        # only ever picks among regions the sample actually falls inside.
        vol_masked = torch.where(mask_stack, vol_stack,
                                 torch.full_like(vol_stack.expand_as(mask_stack), float("inf")))
        matched_any = mask_stack.any(dim=0)                          # (B, S)
        best = vol_masked.argmin(dim=0)                              # (B, S)
        for ci_local, cls in enumerate(event_classes):
            ci = class_order.index(cls)
            assigned = matched_any & (best == ci_local)
            probs[:, ci] = assigned.float().mean(dim=1)
    else:
        matched_any = torch.zeros(B, n_samp, dtype=torch.bool, device=samples.device)

    if "NOISE" in class_order:
        noise_ci = class_order.index("NOISE")
        probs[:, noise_ci] = (~matched_any).float().mean(dim=1)

    # Float-precision cleanup only -- rows already sum to ~1 by construction.
    total = probs.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return probs / total


# ---------------------------------------------------------------------------
# Posterior-based class label
# ---------------------------------------------------------------------------

def mdn_predicted_class(
    pi: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    n_samples: int = 4000,
    class_order: Optional[List[str]] = None,
) -> torch.Tensor:
    """Return the MAP class from MDN posterior (argmax of class probabilities).

    Returns:
        labels : (B,) long tensor of class indices in class_order.
    """
    probs = mdn_class_posterior(pi, mu, logvar, n_samples=n_samples,
                                class_order=class_order)
    return probs.argmax(dim=-1)


# ---------------------------------------------------------------------------
# Numpy convenience wrappers (for offline evaluation scripts)
# ---------------------------------------------------------------------------

def mdn_class_posterior_np(
    pi: np.ndarray,
    mu: np.ndarray,
    logvar: np.ndarray,
    n_samples: int = 4000,
    class_order: Optional[List[str]] = None,
) -> np.ndarray:
    """Numpy wrapper around mdn_class_posterior.

    Args:
        pi:      (B, K)
        mu:      (B, K, D)
        logvar:  (B, K, D)

    Returns:
        probs : (B, n_classes) float32 array
    """
    pi_t = torch.from_numpy(pi.astype(np.float32))
    mu_t = torch.from_numpy(mu.astype(np.float32))
    lv_t = torch.from_numpy(logvar.astype(np.float32))
    with torch.no_grad():
        probs = mdn_class_posterior(pi_t, mu_t, lv_t,
                                    n_samples=n_samples,
                                    class_order=class_order)
    return probs.cpu().numpy()


# ---------------------------------------------------------------------------
# Calibration check for the MDN-derived class posterior
# ---------------------------------------------------------------------------

def mdn_class_reliability(true_y: np.ndarray, probs: np.ndarray,
                          n_bins: int = 10) -> Dict[str, object]:
    """Confidence-calibration check for MDN-derived class posteriors (ECE).

    "classification without a classifier" (Eq. 17) only earns the trust the
    ``classify`` head's discrete softmax doesn't automatically get if its
    probabilities are themselves calibrated -- this is the check for that,
    analogous to ``evaluate.metrics.pick_reliability`` but for
    ``mdn_class_posterior`` output instead of pick sigma.

    For each event, "confidence" is the posterior's own top probability
    (whichever class it assigns the most mass) and "correct" is whether
    that class matches ``true_y``. Bins events by confidence and compares
    each bin's empirical accuracy against its mean confidence -- a
    well-calibrated posterior has accuracy ≈ confidence in every bin.

    Args:
        true_y: (N,) integer class indices, same ordering as ``class_order``
            passed to ``mdn_class_posterior`` (default: ``CLASS_ORDER``,
            which matches ``data.schema.CLASSES``).
        probs:  (N, n_classes) posterior probabilities, e.g. from
            ``evaluate.metrics.collect_mdn_class_probs``.

    Returns:
        ``{"bins": [{"lo","hi","accuracy","mean_confidence","n"}, ...],
        "ece": float, "n": int}``. ``ece`` (Expected Calibration Error) is
        the bin-size-weighted mean ``|accuracy - mean_confidence|`` --
        0 is perfect, and values well above ~0.05-0.1 mean the posterior's
        probabilities shouldn't be read at face value.
    """
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == true_y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(true_y)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = ((conf >= lo) & (conf < hi) if i < n_bins - 1
             else (conf >= lo) & (conf <= hi))
        if not m.any():
            continue
        acc = float(correct[m].mean())
        mean_conf = float(conf[m].mean())
        bins.append({"lo": float(lo), "hi": float(hi), "accuracy": acc,
                     "mean_confidence": mean_conf, "n": int(m.sum())})
        ece += (float(m.sum()) / max(n, 1)) * abs(acc - mean_conf)

    return {"bins": bins, "ece": float(ece), "n": int(n)}
