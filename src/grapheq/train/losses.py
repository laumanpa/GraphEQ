"""Registered loss terms for the training loop.

Adding a custom loss term
-------------------------
1. Write a function::

       from grapheq.registry import register
       import torch, torch.nn.functional as F

       @register("loss", "focal")
       def focal_loss(outputs: dict, batch: dict) -> torch.Tensor:
           \"\"\"Focal loss for class imbalance.\"\"\"
           gamma = 2.0
           logits = outputs["logits"]
           y = batch["y"]
           ce = F.cross_entropy(logits, y, reduction="none")
           p_t = torch.exp(-ce)
           return ((1 - p_t) ** gamma * ce).mean()

2. Reference it in the config::

       training:
         loss_terms:
           - name: focal
             weight: 1.0
           - name: p_onset_mse
             weight: 0.2

Signature contract
------------------
Every registered loss function must accept ``(outputs: dict, batch: dict)``
and return a **scalar** ``torch.Tensor`` on the same device as the model.

``outputs`` keys:
    ``logits``      (B, n_classes) — graph-level classification logits
    ``node_onset``  (N,) or None   — predicted P-onset fractions
    ``mag_pred``    (B,) or None   — predicted magnitude
    ``mag_logvar``  (B,) or None   — log-variance for magnitude
    ``pick_logit``  (N, T') or None — per-bin onset logit (pick_sequence head)
    ``pick_offset`` (N, T') or None — sub-bin offset, [-0.5, 0.5]
    ``pick_logvar`` (N, T') or None — log-variance of the offset

``batch`` keys (selected):
    ``y``              (B,) long      — class labels
    ``node_p``         (N,)           — target P-onset fractions
    ``node_mask``       (N,) bool     — valid P-onset mask
    ``node_picks``      (N, K) float  — target onset bin positions, NaN=unused
    ``node_pick_mask``  (N, K) bool   — valid pick mask
    ``mag``            (B,)           — target magnitude
    ``mag_mask``       (B,) bool      — valid magnitude mask
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..registry import register


@register("loss", "focal")
def focal_loss(outputs: dict, batch: dict, gamma: float = 2.0, **_) -> torch.Tensor:
    """Focal loss — down-weights easy examples to focus on hard ones."""
    ce = F.cross_entropy(outputs["logits"], batch["y"], reduction="none")
    p_t = torch.exp(-ce)
    return ((1 - p_t) ** gamma * ce).mean()


@register("loss", "cross_entropy")
def cross_entropy_loss(outputs: dict, batch: dict,
                       label_smoothing: float = 0.0, **_) -> torch.Tensor:
    """Standard softmax cross-entropy for 5-class event classification.

    ``label_smoothing`` (0..1) softens the one-hot target so the logits are
    not driven to ±∞ on trivially separable data — the mechanism that lets
    the softmax/sigmoid saturate to a constant 0/1 on real data.  A small
    value (~0.05) improves probability calibration.  Configure via::

        loss_terms:
          - name: cross_entropy
            weight: 1.0
            label_smoothing: 0.05
    """
    return F.cross_entropy(outputs["logits"], batch["y"],
                           label_smoothing=label_smoothing)


@register("loss", "p_onset_mse")
def p_onset_mse_loss(outputs: dict, batch: dict) -> torch.Tensor:
    """MSE on normalised P-onset positions (node-level auxiliary supervision).

    Only contributes when the model has an aux head AND at least one node
    in the batch has a valid P-onset time inside the window.
    """
    node_onset = outputs.get("node_onset")
    if node_onset is None:
        return torch.tensor(0.0, device=outputs["logits"].device)
    mask = batch["node_mask"]
    if not mask.any():
        return torch.tensor(0.0, device=outputs["logits"].device)
    return F.mse_loss(node_onset[mask], batch["node_p"][mask])


@register("loss", "pick_seq_nll")
def pick_seq_nll_loss(outputs: dict, batch: dict,
                      sigma_label_bins: float = 1.25,
                      focal_gamma: float = 2.0,
                      w_offset: float = 0.3, **_) -> torch.Tensor:
    """Time-resolved onset detection + sub-bin offset loss for ``pick_sequence``.

    batch["node_picks"]:      (N, K) true onset bin positions (NaN = unused)
    batch["node_pick_mask"]:  (N, K) bool

    Target sequence uses the ELEMENT-WISE MAX (not sum) of the per-pick
    Gaussian kernels: summing would push the target above 1 wherever two
    picks are close together, which makes the BCE target inconsistent (a
    probability > 1). Detection uses focal BCE because true bins are rare
    (~1-2% of bins at sigma_label_bins ~= 1.25) -- plain BCE collapses to the
    always-negative prediction under that imbalance. The offset term is a
    heteroscedastic Gaussian NLL evaluated only at the (rounded) true bins.
    """
    logit = outputs.get("pick_logit")
    if logit is None:
        return torch.tensor(0.0, device=outputs["logits"].device)
    picks = batch["node_picks"]           # (N, K)
    pmask = batch["node_pick_mask"]       # (N, K) bool
    dev = logit.device
    N, Tp = logit.shape

    grid = torch.arange(Tp, device=dev, dtype=torch.float32).view(1, 1, Tp)
    mu = torch.nan_to_num(picks, nan=-1.0e6).unsqueeze(-1)          # (N, K, 1)
    kernel = torch.exp(-0.5 * ((grid - mu) / sigma_label_bins) ** 2)
    kernel = kernel * pmask.unsqueeze(-1).float()
    target = kernel.amax(dim=1).clamp(0.0, 1.0)                     # (N, T')

    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    p_t = torch.exp(-bce)
    l_det = ((1 - p_t) ** focal_gamma * bce).mean()

    if pmask.any():
        idx = picks[pmask]                                          # (M,)
        b = idx.round().long().clamp(0, Tp - 1)
        row = torch.nonzero(pmask, as_tuple=True)[0]
        d = idx - b.float()
        mu_o = outputs["pick_offset"][row, b]
        lv_o = outputs["pick_logvar"][row, b]
        l_off = 0.5 * (lv_o + (d - mu_o).pow(2) * torch.exp(-lv_o)).mean()
    else:
        l_off = torch.tensor(0.0, device=dev)

    return l_det + w_offset * l_off


@register("loss", "detect_bce")
def detect_bce_loss(outputs: dict, batch: dict,
                    label_smoothing: float = 0.0, **_) -> torch.Tensor:
    """Binary event-vs-noise detection loss, derived from the same 5-way
    classify logits — use in place of cross_entropy when you don't care
    which non-NOISE class fired (e.g. training detection + stf_params only).

    Groups the four non-NOISE class logits via log-sum-exp into a single
    'event' score and contrasts it with the NOISE logit, so the classify
    head still exists structurally (other loss terms' zero-tensor fallback
    branches reference outputs["logits"].device) but is only supervised on
    the binary event/noise boundary, not on VT vs LF vs DLF vs HYBRID.
    """
    logits = outputs["logits"]                              # (B, 5): [NOISE, VT, LF, DLF, HYBRID]
    noise_logit = logits[:, 0]
    event_logit = torch.logsumexp(logits[:, 1:], dim=1)
    two_way = torch.stack([noise_logit, event_logit], dim=1)  # (B, 2)
    target = (batch["y"] != 0).long()                         # NOISE is always CLASSES[0]
    return F.cross_entropy(two_way, target, label_smoothing=label_smoothing)


@register("loss", "weighted_cross_entropy")
def weighted_cross_entropy_loss(outputs: dict, batch: dict,
                                 class_weights: list = None,
                                 label_smoothing: float = 0.0,
                                 **_) -> torch.Tensor:
    """Cross-entropy with per-class weights to address HYBRID under-recall.

    Pass via config:
        - name: weighted_cross_entropy
          weight: 1.0
          class_weights: [1.0, 1.0, 1.0, 1.0, 3.0]  # NOISE VT LF DLF HYBRID
          label_smoothing: 0.05
    """
    device = outputs["logits"].device
    if class_weights is not None:
        w = torch.tensor(class_weights, dtype=torch.float32, device=device)
    else:
        w = None
    return F.cross_entropy(outputs["logits"], batch["y"], weight=w,
                           label_smoothing=label_smoothing)


@register("loss", "mdn_nll")
def mdn_nll_loss(outputs: dict, batch: dict, **_) -> torch.Tensor:
    """Negative log-likelihood for the MDN posterior over the joint 8-D source space.

    theta = cat([stf_params(5), src_params(3)]) for each event.

    Only trains on events where both stf_mask and src_mask are True.
    In practice this is 100% of non-NOISE events in the synthetic dataset.

    NLL  = -log sum_k [ pi_k * N(theta; mu_k, exp(logvar_k)) ]
         = -logsumexp_k [ log_pi_k + log N(theta; mu_k, exp(logvar_k)) ]
    """
    mdn_pi = outputs.get("mdn_pi")
    mdn_mu = outputs.get("mdn_mu")
    mdn_logvar = outputs.get("mdn_logvar")
    if mdn_pi is None:
        return torch.tensor(0.0, device=outputs["logits"].device)

    stf_mask = batch.get("stf_mask")
    src_mask = batch.get("src_mask")
    if stf_mask is None or src_mask is None:
        return torch.tensor(0.0, device=mdn_pi.device)

    mask = stf_mask & src_mask
    if not mask.any():
        return torch.tensor(0.0, device=mdn_pi.device)

    # Joint target: theta (M, D=8)
    theta = torch.cat([batch["stf_params"], batch["src_params"]], dim=1)
    theta_m = theta[mask]                          # (M, D)
    pi_m = mdn_pi[mask]                            # (M, K)
    mu_m = mdn_mu[mask]                            # (M, K, D)
    lv_m = mdn_logvar[mask]                        # (M, K, D)

    # Per-component log-prob (diagonal Gaussian): (M, K)
    diff = theta_m.unsqueeze(1) - mu_m             # (M, K, D)
    log_component = -0.5 * (lv_m + diff.pow(2) * torch.exp(-lv_m)).sum(-1)

    # Log mixture weights
    log_pi = F.log_softmax(pi_m, dim=-1)           # (M, K)

    # NLL via log-sum-exp for numerical stability
    log_mix = torch.logsumexp(log_pi + log_component, dim=-1)  # (M,)
    return -log_mix.mean()


@register("loss", "source_physics_nll")
def source_physics_nll_loss(outputs: dict, batch: dict) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL for source physics parameters.

    batch["src_params"]: (B, 3) — [log10_depth_km, clvd_frac, iso_frac]
    batch["src_mask"]:   (B,) bool

    Per-class statistics make these highly discriminative:
        depth: VT ~0.83 (7km), LF ~0.47 (3km), DLF/HYBRID ~1.4 (25km)
        clvd:  VT ~0.05, LF ~0.15, DLF ~0.18
        iso:   VT ~0.025, LF/DLF ~0.075
    """
    src_pred = outputs.get("src_pred")
    src_logvar = outputs.get("src_logvar")
    if src_pred is None or src_logvar is None:
        return torch.tensor(0.0, device=outputs["logits"].device)
    mask = batch.get("src_mask")
    if mask is None or not mask.any():
        return torch.tensor(0.0, device=src_pred.device)
    target = batch["src_params"][mask]     # (M, 3)
    pred = src_pred[mask]                  # (M, 3)
    lv = src_logvar[mask]                  # (M, 3)
    diff = target - pred
    return 0.5 * (lv + diff.pow(2) * torch.exp(-lv)).mean()


@register("loss", "stf_param_nll")
def stf_param_nll_loss(outputs: dict, batch: dict) -> torch.Tensor:
    """Heteroscedastic NLL for STF summary params + BCE for complexity.

    batch["stf_params"]: (B, 5) — [log_fc, n_falloff, log_dur, log_centroid, complexity]
    batch["stf_mask"]:   (B,) bool

    outputs["stf_pred"]:   (B, 5) — continuous means (indices 0-3) + complexity logit (index 4)
    outputs["stf_logvar"]: (B, 4) — log-variance for continuous params
    """
    stf_pred = outputs.get("stf_pred")
    stf_logvar = outputs.get("stf_logvar")
    if stf_pred is None or stf_logvar is None:
        return torch.tensor(0.0, device=outputs["logits"].device)
    mask = batch.get("stf_mask")
    if mask is None or not mask.any():
        return torch.tensor(0.0, device=stf_pred.device)
    target = batch["stf_params"][mask]         # (M, 5)
    pred = stf_pred[mask]                      # (M, 5)
    lv = stf_logvar[mask]                      # (M, 4)
    diff = target[:, :4] - pred[:, :4]
    nll = 0.5 * (lv + diff.pow(2) * torch.exp(-lv)).mean()
    bce = F.binary_cross_entropy_with_logits(pred[:, 4], target[:, 4])
    return nll + bce


@register("loss", "magnitude_nll")
def magnitude_nll_loss(outputs: dict, batch: dict) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL for per-graph magnitude estimation.

    L = 0.5 * (logvar + (mag - mu)^2 * exp(-logvar))

    Lets the network learn per-event uncertainty and avoids over-weighting
    difficult events compared to plain MSE on magnitude.
    """
    mag_pred = outputs.get("mag_pred")
    mag_logvar = outputs.get("mag_logvar")
    if mag_pred is None or mag_logvar is None:
        return torch.tensor(0.0, device=outputs["logits"].device)
    mm = batch["mag_mask"]
    if not mm.any():
        return torch.tensor(0.0, device=outputs["logits"].device)
    diff = batch["mag"][mm] - mag_pred[mm]
    lv = mag_logvar[mm]
    return 0.5 * (lv + diff.pow(2) * torch.exp(-lv)).mean()
