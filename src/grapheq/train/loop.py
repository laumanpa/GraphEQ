"""Training loop, data splitting, and checkpoint/log utilities."""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
import torch

from ..data.schema import CLASSES
from . import losses as _losses  # noqa: triggers loss registrations
from .. import registry as _reg


# Default loss spec (backward compat when no loss_terms in config)
DEFAULT_LOSS_SPEC = [
    {"name": "cross_entropy", "weight": 1.0},
]


def run_epoch(model, loader, optimizer, device: str,
              loss_spec: Optional[List[dict]] = None,
              # backward-compat kwargs kept so old call sites don't break
              aux_weight: float = 0.0, mag_weight: float = 0.0,
              train: bool = True,
              per_batch_scheduler=None,
              _progress=None, _task=None) -> Dict:
    """Run one training or validation epoch.

    Parameters
    ----------
    loss_spec
        List of ``{"name": str, "weight": float}`` dicts referencing registered
        loss functions.  If None, falls back to constructing a spec from the
        legacy ``aux_weight`` / ``mag_weight`` parameters.
    """
    if loss_spec is None:
        loss_spec = [{"name": "cross_entropy", "weight": 1.0}]
        if aux_weight > 0:
            loss_spec.append({"name": "p_onset_mse", "weight": aux_weight})
        if mag_weight > 0:
            loss_spec.append({"name": "magnitude_nll", "weight": mag_weight})

    model.train(train)
    tot_loss = 0.0
    term_totals: Dict[str, float] = {spec["name"]: 0.0 for spec in loss_spec}
    mag_abs_err_sum = 0.0
    mag_n = 0
    n_correct = n_total = 0
    det_correct = det_total = 0

    for b in loader:
        for k in ("x", "edge_index", "edge_attr", "y", "node_p",
                  "node_mask", "node_amp", "mag", "mag_mask", "batch"):
            b[k] = b[k].to(device)

        outputs = model(b)

        loss = torch.tensor(0.0, device=device)
        for spec in loss_spec:
            fn = _reg.lookup("loss", spec["name"])
            extra = {k: v for k, v in spec.items() if k not in ("name", "weight")}
            term = fn(outputs, b, **extra)
            loss = loss + spec["weight"] * term
            term_totals[spec["name"]] += float(term.detach()) * b["num_graphs"]

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if per_batch_scheduler is not None:
                per_batch_scheduler.step()

        logits = outputs["logits"]
        mag_pred = outputs.get("mag_pred")

        bs = b["num_graphs"]
        tot_loss += float(loss.detach()) * bs
        pred = logits.argmax(-1)
        n_correct += int((pred == b["y"]).sum())
        n_total += bs
        det_pred = (pred > 0).long()
        det_true = (b["y"] > 0).long()
        det_correct += int((det_pred == det_true).sum())
        det_total += bs

        if mag_pred is not None:
            mm = b["mag_mask"]
            if mm.any():
                diff = (b["mag"][mm] - mag_pred[mm]).abs()
                mag_abs_err_sum += float(diff.sum().detach())
                mag_n += int(mm.sum())

        if _progress is not None and _task is not None:
            cur_acc = n_correct / max(n_total, 1)
            cur_loss = tot_loss / max(n_total, 1)
            _progress.update(_task, advance=1,
                             loss=f"{cur_loss:.3f}", acc=f"{cur_acc:.3f}")

    result: Dict[str, float] = {
        "loss": tot_loss / max(n_total, 1),
        "acc_class": n_correct / max(n_total, 1),
        "acc_detect": det_correct / max(det_total, 1),
        "mag_mae": mag_abs_err_sum / mag_n if mag_n > 0 else float("nan"),
    }
    # Per-term loss values (normalised per sample, for logging)
    for name, total in term_totals.items():
        result[f"loss_{name}"] = total / max(n_total, 1)
    # Legacy keys so old train.py UI code still works
    result.setdefault("loss_cls", result.get("loss_cross_entropy", 0.0))
    result.setdefault("loss_aux", result.get("loss_p_onset_mse", 0.0))
    result.setdefault("loss_mag", result.get("loss_magnitude_nll", 0.0))
    return result


def split_loaders(dataset, val_frac: float, batch_size: int, seed: int = 0):
    """Split dataset into train/val DataLoaders with reproducible shuffling."""
    from ..data.io import collate_graphs

    n = len(dataset)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = max(1, int(round(val_frac * n)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    tr = torch.utils.data.Subset(dataset, train_idx.tolist())
    va = torch.utils.data.Subset(dataset, val_idx.tolist())

    def _mk(ds, shuffle):
        return torch.utils.data.DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_graphs)
    return _mk(tr, True), _mk(va, False)


def save_training_log(out_path: str, metadata: dict,
                      history: List[dict]) -> str:
    """Save training metadata and per-epoch history as a JSON sidecar."""
    log = {"metadata": metadata, "history": history}
    log_path = out_path.replace(".pt", "_history.json")
    if not log_path.endswith("_history.json"):
        log_path = out_path + "_history.json"
    with open(log_path, "w") as fh:
        json.dump(log, fh, indent=2, default=str)
    return log_path
