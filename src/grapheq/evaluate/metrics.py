"""Evaluation metrics, inference helpers, and model loading."""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..data.schema import CLASSES, CLASS_TO_IDX
from ..data.io import build_graph, collate_graphs, load_graphs_with_meta, T_PRIME_STRIDE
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
                 target_fpr: float, name: str,
                 include_picks: bool = False,
                 include_mdn_class: bool = False,
                 dt: float = 0.025) -> Tuple[dict, dict]:
    # dt: sampling interval (s) -- 0.025 = 40Hz, this project's convention
    # throughout (GenConfig-synthesized data, target_sps everywhere else).
    # Only used to convert bins -> seconds for include_picks' separation_curve.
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

    if include_picks:
        try:
            pick_records = collect_pick_residuals(model, graphs, device,
                                                  metas=metas,
                                                  batch_size=batch_size)
            dt_bin = dt * T_PRIME_STRIDE
            sep_centers, sep_recall, sep_counts = separation_recall_curve(
                model, graphs, device, dt_bin)
            summary["picks"] = {
                "available": True,
                "n_matched": len(pick_records),
                "reliability": pick_reliability(pick_records),
                "residuals": pick_residual_histogram(pick_records),
                "temperature": fit_temperature(model, graphs, device),
                "separation_curve": {
                    "centers_s": sep_centers.tolist(),
                    "recall": sep_recall.tolist(),
                    "counts": sep_counts.tolist(),
                },
            }
        except RuntimeError as e:
            summary["picks"] = {"available": False, "reason": str(e)}

    if include_mdn_class:
        try:
            from .posterior import mdn_class_reliability
            true_y_mdn, mdn_probs = collect_mdn_class_probs(
                model, graphs, device, batch_size=batch_size)
            summary["mdn_class"] = {
                "available": True,
                **mdn_class_reliability(true_y_mdn, mdn_probs),
            }
        except RuntimeError as e:
            summary["mdn_class"] = {"available": False, "reason": str(e)}

    return summary, {
        "cm": cm, "snr_curve": snr_curve, "mag_curve": mag_curve,
        "pr": (recall, precision, ap),
        "true_mag": true_mag, "pred_mag": pred_mag,
        "pred_mag_sigma": pred_mag_sigma,
    }


# ---------------------------------------------------------------------------
# Pick calibration (AP H): reliability, separation recall, residuals,
# temperature scaling for the ``pick_sequence`` head.
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_pick_residuals(model, graphs, device: str,
                           metas: Optional[List[dict]] = None,
                           batch_size: int = 32,
                           height: float = 0.3,
                           match_tol_bins: float = 5.0) -> List[Dict[str, Any]]:
    """Match predicted ``pick_sequence`` peaks to ground-truth ``node_picks``.

    For every station (node) with at least one true pick, the nearest
    predicted peak (``scipy.signal.find_peaks`` on ``sigmoid(pick_logit)``)
    within ``match_tol_bins`` is matched greedily by proximity. Returns one
    record per match: ``{"residual": bins, "sigma": bins, "class": int,
    "snr": float|None}`` -- the raw material for ``pick_reliability`` and
    ``pick_residual_histogram``.

    Raises if the model has no ``pick_sequence`` head (nothing to evaluate).
    """
    from scipy.signal import find_peaks

    records: List[Dict[str, Any]] = []
    for i in range(0, len(graphs), batch_size):
        chunk = graphs[i:i + batch_size]
        chunk_metas = metas[i:i + batch_size] if metas is not None else None
        b = collate_graphs(chunk)
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b)
        logit = out.get("pick_logit")
        if logit is None:
            raise RuntimeError(
                "Model has no pick_sequence head output -- "
                "collect_pick_residuals requires a checkpoint trained with "
                "the 'pick_sequence' head.")
        offset = out["pick_offset"].cpu().numpy()
        logvar = out["pick_logvar"].cpu().numpy()
        p = torch.sigmoid(logit).cpu().numpy()
        node_picks = b["node_picks"].cpu().numpy()
        node_pick_mask = b["node_pick_mask"].cpu().numpy()
        y = b["y"].cpu().numpy()
        batch_idx = b["batch"].cpu().numpy()

        for n in range(p.shape[0]):
            true_bins = node_picks[n][node_pick_mask[n]]
            if true_bins.size == 0:
                continue
            peaks, _ = find_peaks(p[n], height=height, distance=3)
            if peaks.size == 0:
                continue
            used = set()
            g_idx = int(batch_idx[n])
            snr = (chunk_metas[g_idx].get("snr")
                   if chunk_metas is not None else None)
            for tb in true_bins:
                dists = np.abs(peaks.astype(np.float64) - tb)
                j = int(np.argmin(dists))
                if j in used or dists[j] > match_tol_bins:
                    continue
                used.add(j)
                pk = peaks[j]
                t_hat = pk + offset[n, pk]
                records.append({
                    "residual": float(t_hat - tb),
                    "sigma": float(np.exp(0.5 * logvar[n, pk])),
                    "class": int(y[g_idx]),
                    "snr": float(snr) if snr is not None else None,
                })
    return records


def pick_reliability(records: List[Dict[str, Any]],
                     ks: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
                     ) -> Dict[float, Dict[str, float]]:
    """Reliability diagram: observed vs. theoretical Gaussian coverage.

    For a well-calibrated Gaussian, the fraction of residuals with
    ``|residual| < k*sigma`` should equal ``erf(k/sqrt(2))``. Systematically
    below the diagonal means overconfidence (sigma too small) -- the usual
    fix is a larger ``sigma_label_bins`` in ``pick_seq_nll``, not a model change.
    """
    if not records:
        return {}
    resid = np.array([r["residual"] for r in records])
    sigma = np.array([max(r["sigma"], 1e-6) for r in records])
    z = np.abs(resid) / sigma
    return {
        k: {"observed": float((z < k).mean()),
           "theoretical": float(math.erf(k / math.sqrt(2.0))),
           "n": len(records)}
        for k in ks
    }


def fit_sigma_scale(records: List[Dict[str, Any]]) -> float:
    """Scalar recalibration factor for an overconfident (or underconfident)
    pick sigma.

    If ``pick_reliability`` shows observed coverage well below the diagonal
    (e.g. only 20% of residuals fall within 1 sigma where 68% should), the
    sigma the model reports isn't trustworthy on its own -- retraining with
    a larger ``sigma_label_bins`` is the real fix (see ``pick_reliability``'s
    docstring), but that requires a new training run. This gives an
    immediately-usable scalar patch: ``s`` such that ``sigma_calibrated =
    s * sigma_raw`` makes ``|residual| / sigma_calibrated`` match a standard
    half-normal's median (0.6745), the same MAD-style convention used
    elsewhere in this codebase (e.g. ``inference.pickstack.stack_station_
    traces``'s epistemic sigma). Apply the returned scale as a multiplier
    wherever pick sigma is reported (``extract_picks``'s ``sigma_scale``).

    Returns 1.0 (no-op) if there are no records or all residuals are zero.
    """
    if not records:
        return 1.0
    z = np.array([abs(r["residual"]) / max(r["sigma"], 1e-6) for r in records])
    med_z = float(np.median(z))
    return med_z / 0.6745 if med_z > 0 else 1.0


def pick_residual_histogram(records: List[Dict[str, Any]],
                            snr_bin_width: float = 3.0) -> Dict[str, Any]:
    """Pick residuals (bins) split by class and by SNR bin, with median bias."""
    by_class: Dict[str, List[float]] = {}
    for r in records:
        by_class.setdefault(CLASSES[r["class"]], []).append(r["residual"])
    out: Dict[str, Any] = {
        "by_class": {
            c: {"median_bias": float(np.median(v)), "std": float(np.std(v)),
               "n": len(v)}
            for c, v in by_class.items()
        }
    }

    snr_records = [r for r in records if r.get("snr") is not None]
    if snr_records:
        snr_arr = np.array([r["snr"] for r in snr_records])
        res_arr = np.array([r["residual"] for r in snr_records])
        lo = np.floor(snr_arr.min() / snr_bin_width) * snr_bin_width
        hi = np.ceil(snr_arr.max() / snr_bin_width) * snr_bin_width + snr_bin_width
        edges = np.arange(lo, hi, snr_bin_width)
        snr_hist = []
        for k in range(len(edges) - 1):
            m = (snr_arr >= edges[k]) & (snr_arr < edges[k + 1])
            if not m.any():
                continue
            snr_hist.append({
                "snr_center": float(0.5 * (edges[k] + edges[k + 1])),
                "median_bias": float(np.median(res_arr[m])),
                "std": float(np.std(res_arr[m])), "n": int(m.sum()),
            })
        out["by_snr"] = snr_hist
    return out


@torch.no_grad()
def separation_recall_curve(model, graphs, device: str, dt_bin: float,
                            batch_size: int = 32, height: float = 0.3,
                            match_tol_bins: float = 5.0,
                            bin_edges_s: Optional[np.ndarray] = None,
                            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recall of two true onsets at one station as a function of their true
    time separation -- the direct metric for "can the model tell two nearby
    events apart," using the multi-source ground truth from ``node_picks``.

    Returns ``(centers_s, recall, counts)`` binned over ``bin_edges_s``
    (default 0-90s in 5s steps).
    """
    from scipy.signal import find_peaks

    if bin_edges_s is None:
        bin_edges_s = np.arange(0.0, 91.0, 5.0)

    dts: List[float] = []
    recalls: List[float] = []
    for i in range(0, len(graphs), batch_size):
        chunk = graphs[i:i + batch_size]
        b = collate_graphs(chunk)
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b)
        logit = out.get("pick_logit")
        if logit is None:
            raise RuntimeError(
                "Model has no pick_sequence head output -- "
                "separation_recall_curve requires the 'pick_sequence' head.")
        p = torch.sigmoid(logit).cpu().numpy()
        node_picks = b["node_picks"].cpu().numpy()
        node_pick_mask = b["node_pick_mask"].cpu().numpy()

        for n in range(p.shape[0]):
            true_bins = np.sort(node_picks[n][node_pick_mask[n]])
            if true_bins.size < 2:
                continue
            dt_s = float((true_bins[1] - true_bins[0]) * dt_bin)
            peaks, _ = find_peaks(p[n], height=height, distance=3)
            n_matched = 0
            for tb in true_bins[:2]:
                if peaks.size and np.min(np.abs(peaks - tb)) <= match_tol_bins:
                    n_matched += 1
            dts.append(dt_s)
            recalls.append(n_matched / 2.0)

    dts_a, rec_a = np.array(dts), np.array(recalls)
    if dts_a.size == 0:
        return np.array([]), np.array([]), np.array([])
    centers, rec_out, counts = [], [], []
    for k in range(len(bin_edges_s) - 1):
        m = (dts_a >= bin_edges_s[k]) & (dts_a < bin_edges_s[k + 1])
        if not m.any():
            continue
        centers.append(0.5 * (bin_edges_s[k] + bin_edges_s[k + 1]))
        rec_out.append(float(rec_a[m].mean()))
        counts.append(int(m.sum()))
    return np.array(centers), np.array(rec_out), np.array(counts)


@torch.no_grad()
def _collect_pick_logits_targets(model, graphs, device: str,
                                 sigma_label_bins: float, batch_size: int
                                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_all, targets_all = [], []
    for i in range(0, len(graphs), batch_size):
        chunk = graphs[i:i + batch_size]
        b = collate_graphs(chunk)
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b)
        logit = out.get("pick_logit")
        if logit is None:
            raise RuntimeError(
                "Model has no pick_sequence head output -- "
                "fit_temperature requires the 'pick_sequence' head.")
        picks, pmask = b["node_picks"], b["node_pick_mask"]
        N, Tp = logit.shape
        grid = torch.arange(Tp, device=logit.device,
                            dtype=torch.float32).view(1, 1, Tp)
        mu = torch.nan_to_num(picks, nan=-1.0e6).unsqueeze(-1)
        kernel = torch.exp(-0.5 * ((grid - mu) / sigma_label_bins) ** 2)
        kernel = kernel * pmask.unsqueeze(-1).float()
        target = kernel.amax(dim=1).clamp(0.0, 1.0)
        logits_all.append(logit.cpu())
        targets_all.append(target.cpu())
    return torch.cat(logits_all, 0), torch.cat(targets_all, 0)


def fit_temperature(model, graphs, device: str, sigma_label_bins: float = 1.25,
                    batch_size: int = 32, n_steps: int = 200,
                    lr: float = 0.05) -> float:
    """1-parameter temperature scaling for ``pick_logit``, fit on a
    validation split by minimising BCE against the same Gaussian-kernel
    target ``pick_seq_nll`` uses. Cheap: the model forward pass runs once;
    only the scalar temperature is optimised afterwards on cached tensors.
    """
    logits, targets = _collect_pick_logits_targets(
        model, graphs, device, sigma_label_bins, batch_size)

    temperature = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.Adam([temperature], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            logits / temperature.clamp(min=1e-2), targets)
        loss.backward()
        opt.step()
    return float(temperature.detach().clamp(min=1e-2))


# ---------------------------------------------------------------------------
# MDN class-posterior calibration ("classification without a classifier")
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_mdn_class_probs(model, graphs, device: str, batch_size: int = 32,
                            n_samples: int = 4000) -> Tuple[np.ndarray, np.ndarray]:
    """Run the model over ``graphs`` and collect ``(true_y, mdn_class_probs)``.

    ``mdn_class_probs`` (N, n_classes) comes from ``evaluate.posterior.
    mdn_class_posterior`` -- integrating the MDN's inverted continuous
    source-parameter posterior over class-specific physical regions, not
    the ``classify`` head's discrete softmax. Feed the result to
    ``evaluate.posterior.mdn_class_reliability`` to check calibration.

    Raises RuntimeError if the model has no ``mdn_posterior`` head (nothing
    to evaluate) -- same convention as ``collect_pick_residuals``.
    """
    from .posterior import mdn_class_posterior_np

    true_y_all, probs_all = [], []
    for i in range(0, len(graphs), batch_size):
        chunk = graphs[i:i + batch_size]
        b = collate_graphs(chunk)
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        out = model(b)
        pi, mu, lv = out.get("mdn_pi"), out.get("mdn_mu"), out.get("mdn_logvar")
        if pi is None or mu is None or lv is None:
            raise RuntimeError(
                "Model has no mdn_posterior head output -- "
                "collect_mdn_class_probs requires a checkpoint trained with "
                "the 'mdn_posterior' head.")
        probs = mdn_class_posterior_np(pi.cpu().numpy(), mu.cpu().numpy(),
                                       lv.cpu().numpy(), n_samples=n_samples)
        true_y_all.append(b["y"].cpu().numpy())
        probs_all.append(probs)
    return np.concatenate(true_y_all), np.concatenate(probs_all)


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
    if "picks" in s:
        pk = s["picks"]
        if not pk["available"]:
            print(f"Picks: unavailable ({pk['reason']})")
        elif pk["n_matched"] == 0:
            print("Picks: pick_sequence head present but matched 0 picks on this set")
        else:
            rel = pk["reliability"]
            rel_str = "  ".join(
                f"k={k}: obs={v['observed']:.2f}/theo={v['theoretical']:.2f}"
                for k, v in sorted(rel.items()))
            print(f"Picks (n={pk['n_matched']}): temperature={pk['temperature']:.3f}")
            print(f"  reliability: {rel_str}")
            print("  (obs << theo at every k means overconfident sigma -- see "
                  "evaluate.metrics.fit_sigma_scale / a larger sigma_label_bins)")
            sep = pk.get("separation_curve", {})
            rec = sep.get("recall", [])
            if rec:
                lo_recall = [(c, r) for c, r in zip(sep["centers_s"], rec) if r < 0.8]
                worst = f"worst: {min(lo_recall, key=lambda x: x[1])}" if lo_recall else "all bins >=0.8"
                print(f"  separation recall ({len(rec)} Δt bins): {worst}")
    if "mdn_class" in s:
        mc = s["mdn_class"]
        if not mc["available"]:
            print(f"MDN class: unavailable ({mc['reason']})")
        elif mc["n"] == 0:
            print("MDN class: mdn_posterior head present but no data on this set")
        else:
            print(f"MDN class calibration (n={mc['n']}): ECE={mc['ece']:.3f}  "
                  f"({'well calibrated' if mc['ece'] < 0.05 else 'check before trusting'})")
