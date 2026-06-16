"""Node-level waveform encoders: 1-D CNN and optional Wavelet Scattering Transform."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn


def mlp(sizes: List[int], act=nn.ReLU) -> nn.Sequential:
    """Build a fully-connected MLP from a list of layer widths."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class WaveEncoder(nn.Module):
    """1-D CNN over the 3-component waveform -> node embedding."""

    def __init__(self, in_ch: int = 3, hidden: Sequence[int] = (16, 32, 64, 64),
                 emb_dim: int = 64):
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
        self.feat_dim = hidden[-1]

    def forward(self, x: torch.Tensor):  # x: (M, 3, T)
        f = self.conv(x)                 # (M, F, T')
        pooled = torch.cat([f.mean(-1), f.amax(-1)], dim=-1)  # (M, 2F)
        h = self.proj(pooled)            # (M, D)
        return h, f


class ScatteringEncoder(nn.Module):
    """Optional parallel path: Wavelet Scattering Transform via scatseisnet.

    Properties:
      * Filters are FIXED (Morlet wavelets) with no trainable parameters
        in the WST part -> no overfitting to the synthetic distribution.
      * Translation-stable and smooth under small deformations (Mallat 2012).
      * scatseisnet is explicitly designed for seismic signals (Seydoux
        et al. 2020, Anak Krakatau study); sensible Morlet defaults.

    Architecture:
      * WST forward runs on CPU (numpy) — hence .detach() across the whole
        WST path.  This is also theoretically correct because no gradients
        are needed through non-learnable filters.
      * Output (M, n_scat) is projected to a compact sub-embedding via a
        small MLP and fused with the CNN embedding.

    Performance note: on CPU WST is ~5-10× slower than the CNN.  For
    live inference in a sliding window pre-compute WST features once per
    window rather than inside every forward pass.
    """

    def __init__(self, sampling_rate: float, n_samples: int,
                 octaves: int = 4, resolution: int = 4, quality: float = 1.0,
                 out_dim: int = 32):
        super().__init__()
        try:
            from scatseisnet import ScatteringNetwork
        except ImportError as e:
            raise ImportError(
                "scatseisnet is not installed.  "
                "Run 'pip install scatseisnet' or set use_wst=False."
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
        self.out_dim = out_dim

    def _scat_features(self, x_np: np.ndarray) -> np.ndarray:
        """x_np: (M, 3, T) -> features: (M, n_scat)."""
        feats = []
        for i in range(x_np.shape[0]):
            coeffs = self.net.transform(x_np[i], reduce_type=np.mean)
            # log1p stabilises the distribution (WST values are non-negative)
            fv = np.concatenate([np.log1p(c.ravel()) for c in coeffs])
            feats.append(fv.astype(np.float32))
        return np.stack(feats, axis=0)

    def forward(self, x: torch.Tensor):  # x: (M, 3, T)
        with torch.no_grad():
            x_np = x.detach().cpu().numpy()
            sc = self._scat_features(x_np)
            sc_t = torch.from_numpy(sc).to(x.device)
        return self.proj(sc_t)
