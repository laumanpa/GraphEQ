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

``batch`` keys (selected):
    ``y``           (B,) long      — class labels
    ``node_p``      (N,)           — target P-onset fractions
    ``node_mask``   (N,) bool      — valid P-onset mask
    ``mag``         (B,)           — target magnitude
    ``mag_mask``    (B,) bool      — valid magnitude mask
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
def cross_entropy_loss(outputs: dict, batch: dict) -> torch.Tensor:
    """Standard softmax cross-entropy for 5-class event classification."""
    return F.cross_entropy(outputs["logits"], batch["y"])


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


@register("loss", "weighted_cross_entropy")
def weighted_cross_entropy_loss(outputs: dict, batch: dict,
                                 class_weights: list = None,
                                 **_) -> torch.Tensor:
    """Cross-entropy with per-class weights to address HYBRID under-recall.

    Pass via config:
        - name: weighted_cross_entropy
          weight: 1.0
          class_weights: [1.0, 1.0, 1.0, 1.0, 3.0]  # NOISE VT LF DLF HYBRID
    """
    device = outputs["logits"].device
    if class_weights is not None:
        w = torch.tensor(class_weights, dtype=torch.float32, device=device)
    else:
        w = None
    return F.cross_entropy(outputs["logits"], batch["y"], weight=w)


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
