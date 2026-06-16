"""Training loop, data splitting, and checkpoint/log utilities."""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..data.schema import CLASSES


def run_epoch(model, loader, optimizer, device: str, aux_weight: float,
              mag_weight: float = 0.0, train: bool = True,
              _progress=None, _task=None) -> Dict:
    """Run one training or validation epoch.

    Loss components:
      * Cross-entropy for 5-class classification (always).
      * MSE on normalised P-onset positions (when aux_weight > 0).
      * Heteroscedastic Gaussian NLL for magnitude (when mag_weight > 0).

    The magnitude loss:
        L_mag = 0.5 * (logvar + (mag - mu)^2 * exp(-logvar))
    lets the network learn per-event uncertainty and avoids over-weighting
    difficult events compared to plain MSE.
    """
    model.train(train)
    tot_loss = tot_cls = tot_aux = tot_mag = 0.0
    mag_abs_err_sum = 0.0
    mag_n = 0
    n_correct = n_total = 0
    det_correct = det_total = 0

    for b in loader:
        for k in ("x", "edge_index", "edge_attr", "y", "node_p",
                  "node_mask", "node_amp", "mag", "mag_mask", "batch"):
            b[k] = b[k].to(device)
        logits, node_onset, mag_pred, mag_logvar = model(b)
        loss_cls = F.cross_entropy(logits, b["y"])
        loss = loss_cls
        loss_aux = torch.tensor(0.0, device=device)
        if node_onset is not None and aux_weight > 0:
            mask = b["node_mask"]
            if mask.any():
                loss_aux = F.mse_loss(node_onset[mask], b["node_p"][mask])
                loss = loss + aux_weight * loss_aux

        loss_mag = torch.tensor(0.0, device=device)
        if mag_pred is not None and mag_weight > 0:
            mm = b["mag_mask"]
            if mm.any():
                diff = b["mag"][mm] - mag_pred[mm]
                lv = mag_logvar[mm]
                loss_mag = 0.5 * (lv + diff.pow(2) * torch.exp(-lv)).mean()
                loss = loss + mag_weight * loss_mag
                mag_abs_err_sum += float(diff.abs().sum().detach())
                mag_n += int(mm.sum())

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        bs = b["num_graphs"]
        tot_loss += float(loss.detach()) * bs
        tot_cls += float(loss_cls.detach()) * bs
        tot_aux += float(loss_aux.detach()) * bs
        tot_mag += float(loss_mag.detach()) * bs
        pred = logits.argmax(-1)
        n_correct += int((pred == b["y"]).sum())
        n_total += bs
        det_pred = (pred > 0).long()
        det_true = (b["y"] > 0).long()
        det_correct += int((det_pred == det_true).sum())
        det_total += bs

        if _progress is not None and _task is not None:
            cur_acc = n_correct / max(n_total, 1)
            cur_loss = tot_loss / max(n_total, 1)
            _progress.update(_task, advance=1,
                             loss=f"{cur_loss:.3f}", acc=f"{cur_acc:.3f}")

    return {
        "loss": tot_loss / max(n_total, 1),
        "loss_cls": tot_cls / max(n_total, 1),
        "loss_aux": tot_aux / max(n_total, 1),
        "loss_mag": tot_mag / max(n_total, 1),
        "mag_mae": mag_abs_err_sum / mag_n if mag_n > 0 else float("nan"),
        "acc_class": n_correct / max(n_total, 1),
        "acc_detect": det_correct / max(det_total, 1),
    }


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
