"""GNN message-passing layers and the main SeismoGNN model."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import WaveEncoder, ScatteringEncoder, mlp
from ..data.schema import CLASSES


# ---------------------------------------------------------------------------
# Scatter aggregation helpers (no torch_geometric dependency)
# ---------------------------------------------------------------------------

def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_zeros((dim_size, src.size(1)))
    out.index_add_(0, index, src)
    cnt = src.new_zeros((dim_size, 1))
    cnt.index_add_(0, index, torch.ones((src.size(0), 1), device=src.device,
                                        dtype=src.dtype))
    return out / cnt.clamp(min=1.0)


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = src.new_full((dim_size, src.size(1)), float("-inf"))
    idx = index.unsqueeze(1).expand_as(src)
    out = out.scatter_reduce(0, idx, src, reduce="amax", include_self=True)
    # avoid in-place on autograd tensor (would break backward): use torch.where
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


# ---------------------------------------------------------------------------
# Message-passing layer
# ---------------------------------------------------------------------------

class EdgeMessagePassing(nn.Module):
    def __init__(self, dim: int, edge_dim: int):
        super().__init__()
        self.msg = mlp([2 * dim + edge_dim, dim, dim])
        self.upd = mlp([2 * dim, dim, dim])
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))  # (E, dim)
        agg = scatter_mean(m, dst, h.size(0))                         # (N, dim)
        h2 = self.upd(torch.cat([h, agg], dim=-1))
        return self.norm(h + h2)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class SeismoGNN(nn.Module):
    """Multi-station seismic event detector and classifier.

    Heads:
      1. Graph-level classification (5 classes). Detection = 1 - P(NOISE).
      2. (optional, aux_head) Node-level P-onset regression (normalised),
         masked to stations with a valid P time inside the window.
      3. (optional, use_mag) Per-node magnitude prediction with
         heteroscedastic uncertainty, aggregated via inverse-variance weighting.
    """

    def __init__(self, emb_dim: int = 64, edge_dim: int = 3, n_layers: int = 3,
                 n_classes: int = len(CLASSES), aux_head: bool = True,
                 use_wst: bool = False, wst_sampling_rate: float = 40.0,
                 wst_n_samples: int = 3600, wst_dim: int = 32,
                 use_mag: bool = False):
        super().__init__()
        self.encoder = WaveEncoder(emb_dim=emb_dim)

        self.use_wst = use_wst
        if use_wst:
            self.wst = ScatteringEncoder(
                sampling_rate=wst_sampling_rate,
                n_samples=wst_n_samples,
                out_dim=wst_dim,
            )
            self.fuse = nn.Sequential(
                nn.Linear(emb_dim + wst_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.ReLU(),
            )

        self.mp = nn.ModuleList(
            [EdgeMessagePassing(emb_dim, edge_dim) for _ in range(n_layers)])
        self.graph_head = mlp([2 * emb_dim, emb_dim, n_classes])

        self.aux_head = aux_head
        if aux_head:
            self.node_head = mlp([self.encoder.feat_dim + emb_dim, emb_dim, 1])

        self.use_mag = use_mag
        if use_mag:
            # Input: CNN feature + node embedding + (log10_sigma, log10_dist)
            # Output: (mu, logvar) for heteroscedastic Gaussian NLL
            self.mag_head = mlp([self.encoder.feat_dim + emb_dim + 2, emb_dim, 2])

    def forward(self, b: dict):
        h, f = self.encoder(b["x"])           # (N, D), (N, F, T')

        if self.use_wst:
            # WST features run in parallel with CNN and are fused.
            # h_wst has the fixed non-trainable wavelet part; h has the
            # adaptive CNN part. Both encode complementary aspects.
            h_wst = self.wst(b["x"])          # (N, wst_dim)
            h = self.fuse(torch.cat([h, h_wst], dim=-1))  # (N, emb_dim)

        for layer in self.mp:
            h = layer(h, b["edge_index"], b["edge_attr"])

        # Graph readout: mean + max over nodes per graph
        g_mean = scatter_mean(h, b["batch"], b["num_graphs"])
        g_max = scatter_max(h, b["batch"], b["num_graphs"])
        logits = self.graph_head(torch.cat([g_mean, g_max], dim=-1))

        node_onset = None
        if self.aux_head:
            ft = f.mean(-1)                   # (N, F)
            node_onset = torch.sigmoid(
                self.node_head(torch.cat([ft, h], dim=-1)).squeeze(-1))  # (N,)

        # Magnitude head: per-node (mu, logvar) -> inverse-variance aggregation.
        # Stations with higher confidence contribute more — formally correct
        # aggregator under Gaussian assumptions.
        mag_pred = None
        mag_logvar = None
        if self.use_mag:
            ft = f.mean(-1)                                  # (N, F)
            mag_in = torch.cat([ft, h, b["node_amp"]], dim=-1)  # (N, F+D+2)
            out = self.mag_head(mag_in)                      # (N, 2)
            mu_n = out[:, 0]                                 # (N,)
            logvar_n = out[:, 1].clamp(-6.0, 4.0)
            prec_n = torch.exp(-logvar_n)
            num = scatter_mean(
                (prec_n * mu_n).unsqueeze(-1), b["batch"], b["num_graphs"]
            ).squeeze(-1)
            den = scatter_mean(
                prec_n.unsqueeze(-1), b["batch"], b["num_graphs"]
            ).squeeze(-1).clamp(min=1e-8)
            mag_pred = num / den
            mag_logvar = -torch.log(den)

        return logits, node_onset, mag_pred, mag_logvar
