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


def scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Sum src rows grouped by index -- the un-normalised counterpart of
    scatter_mean, used e.g. to sum already attention-weighted messages."""
    out = src.new_zeros((dim_size, src.size(1)))
    out.index_add_(0, index, src)
    return out


def scatter_softmax(score: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Softmax of per-edge scores over the incoming edges of each destination
    node (attention-style normalisation) -- ``sum(scatter_softmax(...)[index == i]) == 1``
    for every destination node i that has at least one incoming edge.

    score: (E,) raw attention logits, one per edge.
    index: (E,) destination node index per edge (same convention as scatter_mean/_max).
    """
    score = score.unsqueeze(-1)                          # (E, 1) to reuse scatter_max/_add
    score_max = scatter_max(score, index, dim_size)       # (N, 1), per-group max
    shifted = score - score_max[index]                    # numerically stable
    exp = shifted.exp()
    denom = scatter_add(exp, index, dim_size)[index].clamp(min=1e-16)
    return (exp / denom).squeeze(-1)                      # (E,)
