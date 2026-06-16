"""Node-level waveform encoders.

Adding a custom encoder
-----------------------
Implement a subclass of ``nn.Module`` with:

* ``__init__(self, emb_dim: int, **kwargs)`` — accepts at least *emb_dim*.
* ``out_dim: int`` property — output embedding size (usually == emb_dim).
* ``feat_dim: int`` property — size of intermediate features returned alongside
  the embedding (used by aux/mag heads).  Return 0 if not applicable; the
  model will then disable those heads automatically.
* ``forward(self, x: Tensor) -> Tuple[Tensor, Optional[Tensor]]`` — x is
  ``(N, 3, T)``.  Returns ``(h, f)`` where ``h`` is ``(N, out_dim)`` and
  ``f`` is ``(N, feat_dim, T')`` or ``None``.

Then register and reference by name in the config::

    from grapheq.registry import register

    @register("encoder", "my_encoder")
    class MyEncoder(nn.Module):
        def __init__(self, emb_dim: int, **kwargs): ...
        ...

    # configs/default.yaml
    model:
      encoder: my_encoder
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..registry import register


def mlp(sizes: List[int], act=nn.ReLU) -> nn.Sequential:
    """Build a fully-connected MLP from a list of layer widths."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


@register("encoder", "wave")
class WaveEncoder(nn.Module):
    """1-D strided CNN over the 3-component waveform -> node embedding.

    Returns ``(h, f)`` where ``h`` is the projected embedding ``(N, emb_dim)``
    and ``f`` is the intermediate feature map ``(N, feat_dim, T')``.
    ``f`` is consumed by the optional P-onset and magnitude heads.
    """

    def __init__(self, emb_dim: int = 64, in_ch: int = 3,
                 hidden: Sequence[int] = (16, 32, 64, 64), **kwargs):
        super().__init__()
        chs = [in_ch] + list(hidden)
        blocks = []
        for i in range(len(hidden)):
            blocks += [
                nn.Conv1d(chs[i], chs[i + 1], kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(chs[i + 1]),
                nn.ReLU(),
            ]
        self.conv = nn.Sequential(*blocks)
        self.proj = nn.Linear(2 * hidden[-1], emb_dim)
        self._feat_dim = int(hidden[-1])
        self._out_dim = emb_dim

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def feat_dim(self) -> int:
        return self._feat_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        f = self.conv(x)                                      # (N, F, T')
        pooled = torch.cat([f.mean(-1), f.amax(-1)], dim=-1)  # (N, 2F)
        h = self.proj(pooled)                                  # (N, D)
        return h, f


class ScatteringEncoder(nn.Module):
    """Optional parallel path: Wavelet Scattering Transform via scatseisnet.

    Properties:
      * Filters are FIXED (Morlet wavelets) — no overfitting to synthetic dist.
      * Translation-stable and smooth under small deformations (Mallat 2012).
      * scatseisnet is explicitly designed for seismic signals (Seydoux
        et al. 2020, Anak Krakatau study).

    This encoder is used as a *parallel* path fused with the primary encoder
    when ``model.use_wst: true``.  It is not a drop-in replacement for the
    primary encoder because it provides no intermediate feature map (needed
    by the aux / mag heads).  The fusion is handled inside SeismoGNN.
    """

    def __init__(self, sampling_rate: float, n_samples: int,
                 octaves: int = 4, resolution: int = 4, quality: float = 1.0,
                 out_dim: int = 32, **kwargs):
        super().__init__()
        try:
            from scatseisnet import ScatteringNetwork
        except ImportError as e:
            raise ImportError(
                "scatseisnet is not installed.  "
                "Run 'pip install scatseisnet' or set use_wst: false."
            ) from e

        self.net = ScatteringNetwork(
            {"octaves": octaves, "resolution": resolution, "quality": quality},
            {"octaves": octaves, "resolution": resolution, "quality": quality},
            bins=int(n_samples),
            sampling_rate=float(sampling_rate),
        )
        with torch.no_grad():
            dummy = np.zeros((3, int(n_samples)), dtype=np.float32)
            coeffs = self.net.transform(dummy, reduce_type=np.mean)
            self.n_scat = int(sum(c.size for c in coeffs))
        self.proj = nn.Sequential(
            nn.Linear(self.n_scat, max(self.n_scat // 2, out_dim)),
            nn.LayerNorm(max(self.n_scat // 2, out_dim)),
            nn.ReLU(),
            nn.Linear(max(self.n_scat // 2, out_dim), out_dim),
        )
        self._out_dim = out_dim

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def _scat_features(self, x_np: np.ndarray) -> np.ndarray:
        feats = []
        for i in range(x_np.shape[0]):
            coeffs = self.net.transform(x_np[i], reduce_type=np.mean)
            fv = np.concatenate([np.log1p(c.ravel()) for c in coeffs])
            feats.append(fv.astype(np.float32))
        return np.stack(feats, axis=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (N, 3, T) -> (N, out_dim)
        with torch.no_grad():
            x_np = x.detach().cpu().numpy()
            sc = self._scat_features(x_np)
            sc_t = torch.from_numpy(sc).to(x.device)
        return self.proj(sc_t)
