"""Scatter aggregation helpers (no torch_geometric dependency)."""
from __future__ import annotations

import torch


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
