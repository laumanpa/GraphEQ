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


@register("head", "pick_sequence")
class PickSequenceHead(nn.Module):
    """Time-resolved per-station onset detection (anchor-free), replacing the
    scalar ``p_onset`` head's window-collapsed onset with a full sequence.

    A scalar onset regressed via MSE has its optimum at the *mean* of however
    many true onsets fall in the window — with overlapping events (see
    ``synthesis.generate_event``'s multi-source windows) that mean sits
    between the two arrivals, at a time nothing actually happened. Predicting
    a sequence instead lets the multimodal case be represented explicitly.

    Requires a CNN encoder that provides intermediate feature maps (``f``).
    Silently produces all-None outputs if ``f`` is not available.

    Input:  ``f`` (N, enc_feat_dim, T'), FiLM-modulated by ``h_node``
            (post-message-passing) — the only channel through which
            cross-station information reaches this otherwise per-station
            time series; without it this head is a single-station picker.
    Output:
        pick_logit  (N, T') — onset logit per time bin
        pick_offset (N, T') — sub-bin offset in [-0.5, 0.5]
        pick_logvar (N, T') — log-variance of the offset (bin^2), clamped
    """

    def __init__(self, enc_out_dim: int, enc_feat_dim: int, hidden: int = 64,
                 dilations: tuple = (1, 2, 4, 8, 16, 32), **kwargs):
        super().__init__()
        self._active = enc_feat_dim > 0
        if not self._active:
            return
        self.inp = nn.Conv1d(enc_feat_dim, hidden, kernel_size=1)
        self.film = nn.Linear(enc_out_dim, 2 * hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d),
                nn.GroupNorm(8, hidden), nn.GELU(),
                nn.Conv1d(hidden, hidden, 1),
            ) for d in dilations
        ])
        self.out = nn.Conv1d(hidden, 3, kernel_size=1)

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f: Optional[torch.Tensor], batch: dict) -> dict:
        if not self._active or f is None:
            return {"pick_logit": None, "pick_offset": None, "pick_logvar": None}
        z = self.inp(f)                                      # (N, H, T')
        gamma, beta = self.film(h_node).chunk(2, dim=-1)     # (N, H) each
        z = z * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        for blk in self.blocks:
            z = z + blk(z)
        o = self.out(z)                                       # (N, 3, T')
        return {
            "pick_logit":  o[:, 0],
            "pick_offset": 0.5 * torch.tanh(o[:, 1]),
            "pick_logvar": o[:, 2].clamp(-8.0, 2.0),
        }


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


@register("head", "stf_params")
class STFParamHead(nn.Module):
    """Graph-level STF identifiable summary regression (Phase 1).

    Predicts psi_STF = (log_fc, n_falloff, log_dur, log_centroid, complexity).

    Input:  g_graph — (B, 2*enc_out_dim) mean+max graph readout
    Output:
        stf_pred    (B, 5) — [log_fc, n, log_dur, log_centroid, complex_logit]
        stf_logvar  (B, 4) — log-variance for the first 4 continuous params
    """

    def __init__(self, enc_out_dim: int, enc_feat_dim: int, **kwargs):
        super().__init__()
        # 5 means + 4 logvars = 9 outputs
        self.head = mlp([2 * enc_out_dim, enc_out_dim, 9])

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f, batch: dict) -> dict:
        out = self.head(g_graph)                    # (B, 9)
        pred = out[:, :5]                           # (B, 5): means / logit
        logvar = out[:, 5:9].clamp(-6.0, 4.0)      # (B, 4): logvar for continuous
        return {"stf_pred": pred, "stf_logvar": logvar}


@register("head", "source_physics")
class SourcePhysicsHead(nn.Module):
    """Graph-level source physics regression (Phase 2).

    Predicts (log10_depth_km, clvd_frac, iso_frac) with heteroscedastic
    uncertainty.  These three quantities are highly discriminative across
    event classes (depth: VT 7km vs DLF/HYBRID 25km; CLVD/ISO: VT ~0 vs
    LF/DLF 0.05-0.18).

    Input:  g_graph — (B, 2*enc_out_dim) mean+max graph readout
    Output:
        src_pred    (B, 3) — [log_depth, clvd, iso] means
        src_logvar  (B, 3) — log-variance for each parameter
    """

    def __init__(self, enc_out_dim: int, enc_feat_dim: int, **kwargs):
        super().__init__()
        # 3 means + 3 logvars = 6 outputs
        self.head = mlp([2 * enc_out_dim, enc_out_dim, 6])

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f, batch: dict) -> dict:
        out = self.head(g_graph)                    # (B, 6)
        pred = out[:, :3]                           # (B, 3): means
        logvar = out[:, 3:6].clamp(-6.0, 4.0)      # (B, 3): logvar
        return {"src_pred": pred, "src_logvar": logvar}


@register("head", "mdn_posterior")
class MDNHead(nn.Module):
    """Mixture Density Network posterior over the joint source parameter space.

    θ = [log_fc, n_falloff, log_dur, log_centroid, complexity,    ← Phase 1 (5)
         log_depth_km, clvd_frac, iso_frac]                        ← Phase 2 (3)

    This is the NPE operator from the sbi_gnn framework: it approximates
    p(θ | graph) as a K-component Gaussian mixture, capturing correlations
    between STF shape and source mechanism that marginal heads cannot.

    Input:  g_graph — (B, 2*enc_out_dim) mean+max graph readout
    Output:
        mdn_pi     (B, K)    — mixture log-weights (raw, before softmax)
        mdn_mu     (B, K, D) — mixture component means (D = 8)
        mdn_logvar (B, K, D) — mixture component log-variances
    """

    D = 8  # 5 STF + 3 source

    def __init__(self, enc_out_dim: int, enc_feat_dim: int,
                 n_components: int = 5, **kwargs):
        super().__init__()
        self.K = n_components
        D = self.D
        d_in = 2 * enc_out_dim
        d_h = enc_out_dim
        # K (pi) + K*D (mu) + K*D (logvar)  =  K * (1 + 2*D)
        self.head = mlp([d_in, d_h, d_h, self.K * (1 + 2 * D)])

    def forward(self, h_node: torch.Tensor, g_graph: torch.Tensor,
                f, batch: dict) -> dict:
        B = g_graph.size(0)
        K, D = self.K, self.D
        out = self.head(g_graph)                              # (B, K*(1+2D))
        mdn_pi = out[:, :K]                                   # (B, K)
        mdn_mu = out[:, K:K + K * D].view(B, K, D)           # (B, K, D)
        mdn_logvar = out[:, K + K * D:].view(B, K, D).clamp(-6.0, 4.0)
        return {"mdn_pi": mdn_pi, "mdn_mu": mdn_mu, "mdn_logvar": mdn_logvar}
