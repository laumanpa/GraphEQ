"""Evaluation metrics, inference helpers, and model loading."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..data.schema import CLASSES, CLASS_TO_IDX
from ..data.io import build_graph, collate_graphs, load_graphs_with_meta
from ..models.gnn import SeismoGNN
from ..features.coherence import N_COHERENCE_FEATS
from .. import registry as _reg


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path: str, device: str):
    """Load a checkpoint and reconstruct the SeismoGNN model."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    T_ck = int(ck.get("T", 3600))

    # Prefer the saved edge_features list; fall back to legacy use_coherence flag.
    edge_features = a.get("edge_features", None)
    if edge_features is None:
        use_coh = a.get("use_coherence", False)
        edge_features = ["geodesic", "coherence_cc"] if use_coh else ["geodesic"]
    edge_dim = _reg.total_dim("edge_feature", edge_features)

    # Prefer saved heads list; fall back to legacy boolean flags.
    heads = a.get("heads", None)
    if heads is None:
        has_aux = a.get("aux_weight", 0.0) > 0 or any(
            t.get("name") == "p_onset_mse" for t in a.get("loss_terms", []))
        heads = [{"name": "classify"}]
        if has_aux:
            heads.append({"name": "p_onset"})
        if a.get("use_mag", False):
            heads.append({"name": "magnitude"})

    model = SeismoGNN(
        emb_dim=a.get("emb_dim", 64),
        n_layers=a.get("layers", 3),
        edge_dim=edge_dim,
        heads=heads,
        encoder=a.get("encoder", "wave"),
        use_wst=a.get("use_wst", False),
        wst_sampling_rate=a.get("wst_sampling_rate", 40.0),
        wst_n_samples=T_ck,
        wst_dim=a.get("wst_dim", 32),
        # "mean" (not the current train.py default) for checkpoints saved
        # before mp_aggregation existed -- matches how they were actually
        # trained, since attention adds parameters "mean"-only state_dicts don't have.
        mp_aggregation=a.get("mp_aggregation", "mean"),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, T_ck, ck.get("classes", CLASSES), edge_features


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(model, graphs, device: str, batch_size: int = 32):
    """Run batch inference.

    Returns
    -------
    true_y, pred_y, p_event, true_mag, pred_mag, pred_mag_sigma
    """
    true_y, pred_y, p_event = [], [], []
    true_mag, pred_mag, pred_mag_sigma = [], [], []
    noise_idx = CLASS_TO_IDX["NOISE"]
    has_mag = getattr(model, "use_mag", False)

    for i in range(0, len(graphs), batch_size):
        chunk = graphs[i:i + batch_size]
        b = collate_graphs(chunk)
        for k in ("x", "edge_index", "edge_attr", "y", "node_p",
                  "node_mask", "node_amp", "mag", "mag_mask", "batch"):
            b[k] = b[k].to(device)
        out = model(b)
        logits = out["logits"]
        mag_pred_b = out.get("mag_pred")
        mag_logvar_b = out.get("mag_logvar")
        prob = torch.softmax(logits, dim=-1)
        pe = 1.0 - prob[:, noise_idx]
        pred = logits.argmax(-1)
        true_y.extend(b["y"].cpu().tolist())
        pred_y.extend(pred.cpu().tolist())
        p_event.extend(pe.cpu().tolist())
        if has_mag and mag_pred_b is not None:
            tm = b["mag"].cpu().numpy()
            mm = b["mag_mask"].cpu().numpy()
            true_mag.extend([t if m else float("nan") for t, m in zip(tm, mm)])
            pred_mag.extend(mag_pred_b.cpu().tolist())
            pred_mag_sigma.extend(
                torch.exp(0.5 * mag_logvar_b).cpu().tolist())

    return (np.array(true_y), np.array(pred_y), np.array(p_event),
            np.array(true_mag), np.array(pred_mag),
            np.array(pred_mag_sigma))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def confusion_matrix(true_y: np.ndarray, pred_y: np.ndarray,
                     n: int = len(CLASSES)) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(true_y, pred_y):
        cm[t, p] += 1
    return cm


def per_class_recall(cm: np.ndarray) -> Dict[str, float]:
    rec = {}
    for i, c in enumerate(CLASSES):
        denom = cm[i].sum()
        rec[c] = float(cm[i, i] / denom) if denom else float("nan")
    return rec


def choose_threshold(p_event: np.ndarray, true_y: np.ndarray,
                     target_fpr: float) -> float:
    """Choose threshold so that the false-positive rate on NOISE ~ target_fpr."""
    noise = p_event[true_y == CLASS_TO_IDX["NOISE"]]
    if noise.size == 0:
        return 0.5
    return float(np.quantile(noise, 1.0 - target_fpr))


def pr_curve(scores: np.ndarray, labels: np.ndarray):
    """labels: 1=Event, 0=Noise.  Returns recall, precision (sorted by score)."""
    order = np.argsort(-scores)
    l = labels[order].astype(float)
    tp = np.cumsum(l)
    fp = np.cumsum(1.0 - l)
    P = max(l.sum(), 1.0)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / P
    return recall, precision


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    ap, prev_r = 0.0, 0.0
    for r, p in zip(recall, precision):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)


def detection_vs(metas: List[dict], true_y: np.ndarray, p_event: np.ndarray,
                 key: str, thr: float,
                 bin_width: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detection recall as a function of meta[key] bins (events only)."""
    vals, det = [], []
    for m, t, pe in zip(metas, true_y, p_event):
        if t == 0 or m.get(key) is None:
            continue
        vals.append(float(m[key]))
        det.append(1.0 if pe >= thr else 0.0)
    if not vals:
        return np.array([]), np.array([]), np.array([])
    vals = np.array(vals)
    det = np.array(det)
    lo = np.floor(vals.min() / bin_width) * bin_width
    hi = np.ceil(vals.max() / bin_width) * bin_width + bin_width
    edges = np.arange(lo, hi, bin_width)
    centers, recall, counts = [], [], []
    for k in range(len(edges) - 1):
        mask = (vals >= edges[k]) & (vals < edges[k + 1])
        if mask.sum() == 0:
            continue
        centers.append(0.5 * (edges[k] + edges[k + 1]))
        recall.append(float(det[mask].mean()))
        counts.append(int(mask.sum()))
    return np.array(centers), np.array(recall), np.array(counts)


# ---------------------------------------------------------------------------
# Full evaluation of one checkpoint
# ---------------------------------------------------------------------------

def evaluate_one(ckpt: str, dataset_dir: str, device: str, batch_size: int,
                 target_fpr: float, name: str) -> Tuple[dict, dict]:
    model, T, _, edge_features = load_model(ckpt, device)
    graphs, metas = load_graphs_with_meta(dataset_dir, T, edge_features=edge_features)
    (true_y, pred_y, p_event,
     true_mag, pred_mag, pred_mag_sigma) = predict(model, graphs, device, batch_size)

    cm = confusion_matrix(true_y, pred_y)
    rec = per_class_recall(cm)
    thr = choose_threshold(p_event, true_y, target_fpr)

    ev_labels = (true_y > 0).astype(int)
    recall, precision = pr_curve(p_event, ev_labels)
    ap = average_precision(recall, precision)

    det_pred = (p_event >= thr).astype(int)
    tp = int(((det_pred == 1) & (ev_labels == 1)).sum())
    fp = int(((det_pred == 1) & (ev_labels == 0)).sum())
    fn = int(((det_pred == 0) & (ev_labels == 1)).sum())
    tn = int(((det_pred == 0) & (ev_labels == 0)).sum())
    det_recall = tp / max(tp + fn, 1)
    det_prec = tp / max(tp + fp, 1)
    fpr = fp / max(fp + tn, 1)

    snr_curve = detection_vs(metas, true_y, p_event, "snr", thr, bin_width=3.0)
    mag_curve = detection_vs(metas, true_y, p_event, "mag", thr, bin_width=0.5)

    summary = {
        "name": name,
        "n_graphs": int(len(true_y)),
        "threshold": thr,
        "target_fpr": target_fpr,
        "detection_at_threshold": {
            "recall": det_recall, "precision": det_prec,
            "fpr": fpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "average_precision": ap,
        "per_class_recall": rec,
        "confusion_matrix": cm.tolist(),
    }

    if getattr(model, "use_mag", False) and pred_mag.size:
        valid = ~np.isnan(true_mag)
        if valid.any():
            diff = pred_mag[valid] - true_mag[valid]
            in_1sig = (np.abs(diff) <= pred_mag_sigma[valid]).mean()
            summary["magnitude"] = {
                "n": int(valid.sum()),
                "mae": float(np.mean(np.abs(diff))),
                "bias": float(np.mean(diff)),
                "std": float(np.std(diff)),
                "coverage_1sigma": float(in_1sig),
                "mean_pred_sigma": float(pred_mag_sigma[valid].mean()),
            }

    return summary, {
        "cm": cm, "snr_curve": snr_curve, "mag_curve": mag_curve,
        "pr": (recall, precision, ap),
        "true_mag": true_mag, "pred_mag": pred_mag,
        "pred_mag_sigma": pred_mag_sigma,
    }


def print_summary(s: dict) -> None:
    print(f"\n===== {s['name']} =====")
    print(f"Graphs: {s['n_graphs']}  |  threshold={s['threshold']:.3f} "
          f"(target FPR={s['target_fpr']})")
    d = s["detection_at_threshold"]
    print(f"Detection: Recall={d['recall']:.3f}  Precision={d['precision']:.3f}  "
          f"FPR={d['fpr']:.3f}  (TP={d['tp']} FP={d['fp']} FN={d['fn']} TN={d['tn']})")
    print(f"Average Precision (Event/Noise): {s['average_precision']:.3f}")
    print("Recall per class:",
          {k: round(v, 3) for k, v in s["per_class_recall"].items()})
    if "magnitude" in s:
        m = s["magnitude"]
        print(f"Magnitude (n={m['n']}): MAE={m['mae']:.2f}  "
              f"bias={m['bias']:+.2f}  std={m['std']:.2f}  "
              f"1σ-coverage={m['coverage_1sigma']:.0%}")
