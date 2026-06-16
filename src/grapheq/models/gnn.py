"""GNN message-passing layers and the main SeismoGNN model."""
from __future__ import annotations

from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn

from .encoders import ScatteringEncoder, mlp  # importing this module registers "wave"
from ._scatter import scatter_mean, scatter_max
from ..data.schema import CLASSES
from .. import registry as _reg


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

def _normalise_head_specs(heads) -> List[dict]:
    """Accept list of strings or list of dicts; always return list of dicts."""
    out = []
    for h in heads:
        if isinstance(h, str):
            out.append({"name": h})
        else:
            out.append(dict(h))
    return out


class SeismoGNN(nn.Module):
    """Multi-station seismic event detector and classifier.

    Heads are composable and fully configurable via the registry.

    Parameters
    ----------
    heads
        List of head specs, each a dict with at least ``"name"`` (registered
        head name) and optional kwargs forwarded to the head constructor.
        Accepts plain strings as shorthand for ``{"name": str}``.

        Example::

            heads=[
                {"name": "classify"},
                {"name": "p_onset"},
                {"name": "magnitude"},
            ]

        If None, defaults to ``[classify, p_onset]``.

    encoder
        Name of a registered encoder.  Default ``"wave"`` (1-D strided CNN).

    Backward-compat kwargs
    ----------------------
    ``aux_head`` and ``use_mag`` are still accepted and converted to the
    equivalent heads list entry.  Prefer ``heads`` for new code.

    Forward output
    --------------
    Returns a dict of named predictions.  Built-in keys:

    * ``"logits"``      — (B, n_classes) always present
    * ``"node_onset"``  — (N,) or None   from ``p_onset`` head
    * ``"mag_pred"``    — (B,) or None   from ``magnitude`` head
    * ``"mag_logvar"``  — (B,) or None   from ``magnitude`` head

    Custom heads add their own keys to this dict.
    """

    def __init__(self, emb_dim: int = 64, edge_dim: int = 3, n_layers: int = 3,
                 n_classes: int = len(CLASSES),
                 heads: Optional[List[Union[str, dict]]] = None,
                 encoder: str = "wave", encoder_kwargs: dict = None,
                 use_wst: bool = False, wst_sampling_rate: float = 40.0,
                 wst_n_samples: int = 3600, wst_dim: int = 32,
                 # deprecated — converted to heads list entries
                 aux_head: Optional[bool] = None,
                 use_mag: Optional[bool] = None):
        super().__init__()

        # Backward compat: convert flags to heads list
        if heads is None:
            heads = [{"name": "classify"}]
            if aux_head is None or aux_head:   # default: p_onset on
                heads.append({"name": "p_onset"})
            if use_mag:
                heads.append({"name": "magnitude"})

        self._head_specs = _normalise_head_specs(heads)

        # Encoder
        EncoderCls = _reg.lookup("encoder", encoder)
        self.encoder = EncoderCls(emb_dim=emb_dim, **(encoder_kwargs or {}))
        enc_out = self.encoder.out_dim
        enc_feat = getattr(self.encoder, "feat_dim", 0)

        # Optional WST parallel path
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

        # Message-passing layers
        self.mp = nn.ModuleList(
            [EdgeMessagePassing(enc_out, edge_dim) for _ in range(n_layers)])

        # Instantiate all registered heads
        self.head_modules = nn.ModuleList()
        for spec in self._head_specs:
            HeadCls = _reg.lookup("head", spec["name"])
            kwargs = {k: v for k, v in spec.items() if k != "name"}
            self.head_modules.append(
                HeadCls(enc_out_dim=enc_out, enc_feat_dim=enc_feat,
                        n_classes=n_classes, **kwargs))

        # Convenience attributes used by evaluate/metrics.py
        self.use_mag = any(s["name"] == "magnitude" for s in self._head_specs)

    def forward(self, b: dict) -> Dict[str, Optional[torch.Tensor]]:
        h, f = self.encoder(b["x"])          # (N, D), (N, F, T') or None

        if self.use_wst:
            h_wst = self.wst(b["x"])
            h = self.fuse(torch.cat([h, h_wst], dim=-1))

        for layer in self.mp:
            h = layer(h, b["edge_index"], b["edge_attr"])

        # Shared graph-level readout (mean + max) used by graph-level heads
        g_mean = scatter_mean(h, b["batch"], b["num_graphs"])
        g_max = scatter_max(h, b["batch"], b["num_graphs"])
        g_graph = torch.cat([g_mean, g_max], dim=-1)

        outputs: Dict[str, Optional[torch.Tensor]] = {}
        for head in self.head_modules:
            outputs.update(head(h, g_graph, f, b))
        return outputs
