"""GNN message-passing layers and the main SeismoGNN model."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import ScatteringEncoder, mlp  # importing this module registers "wave"
from ..data.schema import CLASSES
from .. import registry as _reg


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
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        agg = scatter_mean(m, dst, h.size(0))
        h2 = self.upd(torch.cat([h, agg], dim=-1))
        return self.norm(h + h2)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class SeismoGNN(nn.Module):
    """Multi-station seismic event detector and classifier.

    Heads:
      1. Graph-level classification (5 classes). Detection = 1 - P(NOISE).
      2. (optional) Node-level P-onset regression (aux_head).
      3. (optional) Per-node magnitude with heteroscedastic uncertainty.

    Parameters
    ----------
    encoder
        Name of a registered encoder (see ``grapheq.registry``).  Default
        ``"wave"`` uses the strided 1-D CNN.  Custom encoders can be added::

            from grapheq.registry import register
            import torch.nn as nn

            @register("encoder", "my_encoder")
            class MyEncoder(nn.Module):
                def __init__(self, emb_dim, **kwargs): ...
                @property
                def out_dim(self): return self._out_dim
                @property
                def feat_dim(self): return 0  # no intermediate features
                def forward(self, x): return h, None
    """

    def __init__(self, emb_dim: int = 64, edge_dim: int = 3, n_layers: int = 3,
                 n_classes: int = len(CLASSES), aux_head: bool = True,
                 encoder: str = "wave", encoder_kwargs: dict = None,
                 use_wst: bool = False, wst_sampling_rate: float = 40.0,
                 wst_n_samples: int = 3600, wst_dim: int = 32,
                 use_mag: bool = False):
        super().__init__()

        EncoderCls = _reg.lookup("encoder", encoder)
        self.encoder = EncoderCls(emb_dim=emb_dim, **(encoder_kwargs or {}))
        enc_out = self.encoder.out_dim
        enc_feat = getattr(self.encoder, "feat_dim", 0)

        # Disable heads that need intermediate features if the encoder doesn't
        # provide them.
        if enc_feat == 0:
            aux_head = False
            use_mag = False

        self.use_wst = use_wst
        if use_wst:
            self.wst = ScatteringEncoder(
                sampling_rate=wst_sampling_rate,
                n_samples=wst_n_samples,
                out_dim=wst_dim,
            )
            self.fuse = nn.Sequential(
                nn.Linear(enc_out + wst_dim, enc_out),
                nn.LayerNorm(enc_out),
                nn.ReLU(),
            )

        self.mp = nn.ModuleList(
            [EdgeMessagePassing(enc_out, edge_dim) for _ in range(n_layers)])
        self.graph_head = mlp([2 * enc_out, enc_out, n_classes])

        self.aux_head = aux_head
        if aux_head:
            self.node_head = mlp([enc_feat + enc_out, enc_out, 1])

        self.use_mag = use_mag
        if use_mag:
            self.mag_head = mlp([enc_feat + enc_out + 2, enc_out, 2])

    def forward(self, b: dict):
        h, f = self.encoder(b["x"])           # (N, D), (N, F, T') or None

        if self.use_wst:
            h_wst = self.wst(b["x"])          # (N, wst_dim)
            h = self.fuse(torch.cat([h, h_wst], dim=-1))

        for layer in self.mp:
            h = layer(h, b["edge_index"], b["edge_attr"])

        g_mean = scatter_mean(h, b["batch"], b["num_graphs"])
        g_max = scatter_max(h, b["batch"], b["num_graphs"])
        logits = self.graph_head(torch.cat([g_mean, g_max], dim=-1))

        node_onset = None
        if self.aux_head and f is not None:
            ft = f.mean(-1)
            node_onset = torch.sigmoid(
                self.node_head(torch.cat([ft, h], dim=-1)).squeeze(-1))

        mag_pred = None
        mag_logvar = None
        if self.use_mag and f is not None:
            ft = f.mean(-1)
            mag_in = torch.cat([ft, h, b["node_amp"]], dim=-1)
            out = self.mag_head(mag_in)
            mu_n = out[:, 0]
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
