"""Registered model heads.

Each head is an ``nn.Module`` that consumes the shared node/graph embeddings
and returns a dict of named predictions.  Heads are composable: any subset
can be active simultaneously, and the combined outputs dict is passed to every
registered loss function.

Adding a custom head
--------------------
1. Implement a subclass of ``nn.Module``:

   * ``__init__(self, enc_out_dim, enc_feat_dim, **kwargs)``
     Build all learnable layers here.  ``enc_out_dim`` is the node embedding
     size after message passing.  ``enc_feat_dim`` is the intermediate CNN
     feature size (0 if the encoder does not provide it — check before use).

   * ``forward(self, h_node, g_graph, f, batch) -> dict``
     - ``h_node``  : ``(N, enc_out_dim)`` — per-node embeddings
     - ``g_graph`` : ``(B, 2*enc_out_dim)`` — mean+max graph readout
     - ``f``       : ``(N, enc_feat_dim, T')`` or ``None``
     - ``batch``   : collated batch dict (contains ``"batch"``, ``"node_amp"``, …)
     Returns a dict of named predictions that is merged into the full outputs
     dict and forwarded to the loss functions.

2. Register it::

       from grapheq.registry import register

       @register("head", "depth")
       class DepthHead(nn.Module):
           def __init__(self, enc_out_dim, enc_feat_dim, **kwargs):
               super().__init__()
               self.mlp = nn.Sequential(
                   nn.Linear(2 * enc_out_dim, enc_out_dim),
                   nn.ReLU(),
                   nn.Linear(enc_out_dim, 1),
               )
           def forward(self, h_node, g_graph, f, batch):
               return {"depth_pred": self.mlp(g_graph).squeeze(-1)}

3. Add the loss term (if needed)::

       @register("loss", "depth_mse")
       def depth_mse(outputs, batch):
           pred = outputs.get("depth_pred")
           if pred is None:
               return torch.tensor(0.0, device=outputs["logits"].device)
           mask = batch.get("depth_mask")
           if mask is None or not mask.any():
               return torch.tensor(0.0, device=pred.device)
           return F.mse_loss(pred[mask], batch["depth_target"][mask])

4. Activate in config::

       model:
         heads:
           - name: classify
           - name: p_onset
           - name: depth
       training:
         loss_terms:
           - name: cross_entropy
             weight: 1.0
           - name: p_onset_mse
             weight: 0.2
           - name: depth_mse
             weight: 0.3
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..registry import register
from .encoders import mlp
from ._scatter import scatter_mean


# ---------------------------------------------------------------------------
# Built-in heads
# ---------------------------------------------------------------------------

@register("head", "classify")
class ClassifyHead(nn.Module):
    """Graph-level event classification.  Always required.

    Input:  ``g_graph`` — (B, 2*enc_out_dim) mean+max readout
    Output: ``{"logits": (B, n_classes)}``
    """

    def __init__(self, enc_out_dim: int, enc_feat_dim: int,
                 n_classes: int = 5, **kwargs):
        super().__init__()
        self.head = mlp([2 * enc_out_dim, enc_out_dim, n_classes])

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f: Optional[torch.Tensor], batch: dict) -> dict:
        return {"logits": self.head(g_graph)}


@register("head", "p_onset")
class POnsetHead(nn.Module):
    """Node-level P-onset regression (auxiliary supervision).

    Requires a CNN encoder that provides intermediate feature maps (``f``).
    Silently produces ``node_onset=None`` if ``f`` is not available.

    Input:  ``cat(f.mean(-1), h_node)`` — (N, enc_feat_dim + enc_out_dim)
    Output: ``{"node_onset": (N,)}``  — normalised onset fraction in [0, 1]
    """

    def __init__(self, enc_out_dim: int, enc_feat_dim: int, **kwargs):
        super().__init__()
        self._active = enc_feat_dim > 0
        if self._active:
            self.head = mlp([enc_feat_dim + enc_out_dim, enc_out_dim, 1])

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f: Optional[torch.Tensor], batch: dict) -> dict:
        if not self._active or f is None:
            return {"node_onset": None}
        ft = f.mean(-1)
        onset = torch.sigmoid(
            self.head(torch.cat([ft, h_node], dim=-1)).squeeze(-1))
        return {"node_onset": onset}


@register("head", "magnitude")
class MagnitudeHead(nn.Module):
    """Per-graph magnitude estimation with heteroscedastic uncertainty.

    Uses per-node ``(mu, logvar)`` predictions aggregated via inverse-variance
    weighting — formally correct under Gaussian assumptions and automatically
    down-weights noisy stations.

    Requires a CNN encoder that provides intermediate feature maps.
    Requires ``batch["node_amp"]`` — the ``(log10_sigma, log10_dist)``
    side-channel written by ``build_graph``.

    Input:  ``cat(f.mean(-1), h_node, node_amp)``
    Output: ``{"mag_pred": (B,), "mag_logvar": (B,)}``
    """

    def __init__(self, enc_out_dim: int, enc_feat_dim: int, **kwargs):
        super().__init__()
        self._active = enc_feat_dim > 0
        if self._active:
            self.head = mlp([enc_feat_dim + enc_out_dim + 2, enc_out_dim, 2])

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f: Optional[torch.Tensor], batch: dict) -> dict:
        if not self._active or f is None:
            return {"mag_pred": None, "mag_logvar": None}
        ft = f.mean(-1)
        out = self.head(torch.cat([ft, h_node, batch["node_amp"]], dim=-1))
        mu_n = out[:, 0]
        logvar_n = out[:, 1].clamp(-6.0, 4.0)
        prec_n = torch.exp(-logvar_n)
        num = scatter_mean(
            (prec_n * mu_n).unsqueeze(-1), batch["batch"], batch["num_graphs"]
        ).squeeze(-1)
        den = scatter_mean(
            prec_n.unsqueeze(-1), batch["batch"], batch["num_graphs"]
        ).squeeze(-1).clamp(min=1e-8)
        return {"mag_pred": num / den, "mag_logvar": -torch.log(den)}
