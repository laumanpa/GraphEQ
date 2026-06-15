#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_gnn.py
===============

Diagnostische Evaluation des GNN-Detektors (gnn_detector.py) auf einem
held-out-Synthetik-Set. Beantwortet die eigentlich interessanten Fragen,
die eine aggregierte Accuracy verbirgt:

  * Konfusionsmatrix (5 Klassen) - wird LF/DLF mit VT oder mit NOISE
    verwechselt?
  * Detektionsrate als Funktion von SNR (und Magnitude) - die quantitative
    Nachweisgrenze: ab welchem SNR wird ein Event unsichtbar?
  * Precision/Recall fuer Event-vs-Noise + Arbeitsschwelle bei einer
    vorgegebenen Falschalarmrate (statt naiv 0.5).
  * --compare: zwei Checkpoints ueberlagern (Ablation GNN vs. Baseline).
  * --mode ablation: Baseline (--layers 0) und GNN (--layers L) trainieren
    und direkt vergleichen.

Aufruf
------
  # Standard: ein Checkpoint auswerten
  python evaluate_gnn.py --dataset-dir ./val_set --ckpt gnn_detector.pt \
      --out-dir ./eval --target-fpr 0.01

  # Ablation: zwei vorhandene Checkpoints vergleichen
  python evaluate_gnn.py --dataset-dir ./val_set \
      --ckpt gnn_layers3.pt --compare gnn_layers0.pt --out-dir ./eval_ablation

  # Ablation: beide selbst trainieren und vergleichen
  python evaluate_gnn.py --mode ablation --dataset-dir ./dataset \
      --epochs 40 --batch-size 32 --layers 3 --out-dir ./ablation
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from typing import List, Dict, Tuple, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# Bausteine des Detektors wiederverwenden
import gnn_detector as G
from gnn_detector import CLASSES, CLASS_TO_IDX, collate_graphs, SeismoGNN


# ==========================================================================
# Laden: Modell + Graphen-mit-Metadaten
# ==========================================================================
def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    T_ck = int(ck.get("T", 3600))
    use_coh = a.get("use_coherence", False)
    edge_dim = 3 + (G.N_COHERENCE_FEATS if use_coh else 0)
    model = SeismoGNN(
        emb_dim=a.get("emb_dim", 64),
        n_layers=a.get("layers", 3),
        edge_dim=edge_dim,
        aux_head=(a.get("aux_weight", 0.0) > 0),
        use_wst=a.get("use_wst", False),
        wst_sampling_rate=a.get("wst_sampling_rate", 40.0),
        wst_n_samples=T_ck,
        wst_dim=a.get("wst_dim", 32),
        use_mag=a.get("use_mag", False),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, T_ck, ck.get("classes", CLASSES), use_coh


def _eid(path: str) -> str:
    return os.path.basename(path)[len("event_"):-len(".npz")]


def load_graphs_with_meta(dataset_dir: str, T: int, use_coherence: bool = False):
    cat_path = os.path.join(dataset_dir, "catalog.jsonl")
    catalog: Dict[str, dict] = {}
    with open(cat_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                lab = json.loads(line)
                catalog[lab["event_id"]] = lab

    graphs, metas = [], []
    for p in sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz"))):
        lab = catalog.get(_eid(p))
        if lab is None:
            continue
        g = G.build_graph(p, lab, T, use_coherence=use_coherence)
        if g is None:
            continue
        stf = lab.get("stf", {}) or {}
        fres = stf.get("fres", stf.get("res_fres", None))
        graphs.append(g)
        metas.append({
            "event_class": lab.get("event_class", "NOISE"),
            "y": CLASS_TO_IDX.get(lab.get("event_class", "NOISE"), 0),
            "snr": lab.get("snr_db"),
            "mag": lab.get("magnitude"),
            "depth": lab.get("depth_m"),
            "nsta": len(lab.get("stations", [])),
            "fres": fres,
        })
    if not graphs:
        raise SystemExit(f"Keine gueltigen Graphen in {dataset_dir}")
    return graphs, metas


# ==========================================================================
# Inferenz
# ==========================================================================
@torch.no_grad()
def predict(model, graphs, device, batch_size=32):
    """Liefert (true_y, pred_y, p_event, true_mag, pred_mag, pred_mag_sigma)."""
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
        logits, _, mag_pred, mag_logvar = model(b)
        prob = torch.softmax(logits, dim=-1)
        pe = 1.0 - prob[:, noise_idx]
        pred = logits.argmax(-1)
        true_y.extend(b["y"].cpu().tolist())
        pred_y.extend(pred.cpu().tolist())
        p_event.extend(pe.cpu().tolist())
        if has_mag and mag_pred is not None:
            # Pro Event: tatsaechliche Magnitude (oder NaN bei NOISE),
            # Vorhersage und 1-sigma-Intervall
            tm = b["mag"].cpu().numpy()
            mm = b["mag_mask"].cpu().numpy()
            true_mag.extend([t if m else float("nan")
                             for t, m in zip(tm, mm)])
            pred_mag.extend(mag_pred.cpu().tolist())
            pred_mag_sigma.extend(
                torch.exp(0.5 * mag_logvar).cpu().tolist())
    return (np.array(true_y), np.array(pred_y), np.array(p_event),
            np.array(true_mag), np.array(pred_mag),
            np.array(pred_mag_sigma))


# ==========================================================================
# Metriken
# ==========================================================================
def confusion_matrix(true_y, pred_y, n=len(CLASSES)):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(true_y, pred_y):
        cm[t, p] += 1
    return cm


def per_class_recall(cm):
    rec = {}
    for i, c in enumerate(CLASSES):
        denom = cm[i].sum()
        rec[c] = float(cm[i, i] / denom) if denom else float("nan")
    return rec


def choose_threshold(p_event, true_y, target_fpr):
    """Schwelle so, dass auf NOISE die Falschalarmrate ~ target_fpr ist."""
    noise = p_event[true_y == CLASS_TO_IDX["NOISE"]]
    if noise.size == 0:
        return 0.5
    # Anteil target_fpr der NOISE-Scores soll oberhalb liegen
    return float(np.quantile(noise, 1.0 - target_fpr))


def pr_curve(scores, labels):
    """labels: 1=Event, 0=Noise. Liefert recall, precision (sortiert)."""
    order = np.argsort(-scores)
    l = labels[order].astype(float)
    tp = np.cumsum(l)
    fp = np.cumsum(1.0 - l)
    P = max(l.sum(), 1.0)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / P
    return recall, precision


def average_precision(recall, precision):
    ap, prev_r = 0.0, 0.0
    for r, p in zip(recall, precision):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)


def detection_vs(metas, true_y, p_event, key, thr, bin_width):
    """Recall (detektiert = p_event>=thr) je Wertebereich von meta[key],
    nur ueber echte Events (true_y>0) mit vorhandenem Wert."""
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


# ==========================================================================
# Plots
# ==========================================================================
def plot_confusion(cm, out_path, title="Konfusionsmatrix"):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("wahr")
    ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_detection_vs_snr(curves: Dict[str, Tuple], out_path, thr_info=""):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, (centers, recall, counts) in curves.items():
        if centers.size == 0:
            continue
        ax.plot(centers, recall, marker="o", label=name)
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Detektionsrate (Recall)")
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.5, ls=":", c="gray", lw=0.8)
    ax.set_title(f"Detektion ueber SNR {thr_info}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_pr(curves: Dict[str, Tuple], out_path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, (recall, precision, ap) in curves.items():
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall (Event vs. Noise)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ==========================================================================
# Ein Modell vollstaendig auswerten
# ==========================================================================
def evaluate_one(ckpt, dataset_dir, device, batch_size, target_fpr, name):
    model, T, _, use_coh = load_model(ckpt, device)
    graphs, metas = load_graphs_with_meta(dataset_dir, T, use_coherence=use_coh)
    (true_y, pred_y, p_event,
     true_mag, pred_mag, pred_mag_sigma) = predict(
        model, graphs, device, batch_size)

    cm = confusion_matrix(true_y, pred_y)
    rec = per_class_recall(cm)
    thr = choose_threshold(p_event, true_y, target_fpr)

    ev_labels = (true_y > 0).astype(int)
    recall, precision = pr_curve(p_event, ev_labels)
    ap = average_precision(recall, precision)

    # Detektionsmetriken bei gewaehlter Schwelle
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

    # Magnituden-Metriken (nur wenn Modell den Magnituden-Kopf hat)
    if getattr(model, "use_mag", False) and pred_mag.size:
        valid = ~np.isnan(true_mag)
        if valid.any():
            diff = pred_mag[valid] - true_mag[valid]
            mag_mae = float(np.mean(np.abs(diff)))
            mag_bias = float(np.mean(diff))
            mag_std = float(np.std(diff))
            # Coverage des 1-sigma-Intervalls (Kalibrierungs-Check)
            in_1sig = (np.abs(diff) <= pred_mag_sigma[valid]).mean()
            summary["magnitude"] = {
                "n": int(valid.sum()),
                "mae": mag_mae,
                "bias": mag_bias,
                "std": mag_std,
                "coverage_1sigma": float(in_1sig),
                "mean_pred_sigma": float(pred_mag_sigma[valid].mean()),
            }

    return summary, {
        "cm": cm, "snr_curve": snr_curve, "mag_curve": mag_curve,
        "pr": (recall, precision, ap),
        "true_mag": true_mag, "pred_mag": pred_mag,
        "pred_mag_sigma": pred_mag_sigma,
    }


def print_summary(s):
    print(f"\n===== {s['name']} =====")
    print(f"Graphen: {s['n_graphs']}  |  Schwelle={s['threshold']:.3f} "
          f"(Ziel-FPR={s['target_fpr']})")
    d = s["detection_at_threshold"]
    print(f"Detektion: Recall={d['recall']:.3f}  Precision={d['precision']:.3f}  "
          f"FPR={d['fpr']:.3f}  (TP={d['tp']} FP={d['fp']} FN={d['fn']} TN={d['tn']})")
    print(f"Average Precision (Event/Noise): {s['average_precision']:.3f}")
    print("Recall je Klasse:",
          {k: round(v, 3) for k, v in s["per_class_recall"].items()})
    if "magnitude" in s:
        m = s["magnitude"]
        print(f"Magnitude (n={m['n']}): MAE={m['mae']:.2f}  "
              f"bias={m['bias']:+.2f}  std={m['std']:.2f}  "
              f"1σ-Coverage={m['coverage_1sigma']:.0%}")


# ==========================================================================
# Ablation: zwei Modelle trainieren (subprocess) und vergleichen
# ==========================================================================
def train_subprocess(dataset_dir, layers, out_ckpt, epochs, batch_size,
                     aux_weight, lr, device, seed):
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__) or ".",
                                        "gnn_detector.py"),
           "--dataset-dir", dataset_dir, "--epochs", str(epochs),
           "--batch-size", str(batch_size), "--layers", str(layers),
           "--aux-weight", str(aux_weight), "--lr", str(lr),
           "--device", device, "--seed", str(seed), "--out", out_ckpt]
    print("[ablation] trainiere:", " ".join(cmd))
    subprocess.run(cmd, check=True)


# ==========================================================================
# Main
# ==========================================================================
def main(argv=None):
    p = argparse.ArgumentParser(
        description="Evaluation und optionaler Ablations-Vergleich des GNN-Detektors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=["eval", "ablation"], default="eval",
                   help="'eval': bestehendes Modell auswerten. "
                        "'ablation': zwei Modelle trainieren und vergleichen.")
    p.add_argument("--dataset-dir", required=True,
                   help="Verzeichnis mit event_*.npz und catalog.jsonl.")
    p.add_argument("--ckpt", default=None,
                   help="Pfad zum Checkpoint (erforderlich bei mode=eval).")
    p.add_argument("--compare", default=None,
                   help="Zweiter Checkpoint fuer direkten Vergleich (mode=eval).")
    p.add_argument("--out-dir", default="./eval",
                   help="Ausgabeverzeichnis fuer Plots und metrics.json.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--target-fpr", type=float, default=0.01,
                   help="Ziel-False-Positive-Rate fuer Schwellenwahl.")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    # Ablations-spezifische Argumente (nur fuer mode=ablation)
    p.add_argument("--epochs", type=int, default=40,
                   help="[ablation] Trainings-Epochen pro Modell.")
    p.add_argument("--layers", type=int, default=3,
                   help="[ablation] Anzahl Message-Passing-Layer im GNN.")
    p.add_argument("--aux-weight", type=float, default=0.2,
                   help="[ablation] Gewicht des P-Onset-Hilfs-Loss.")
    p.add_argument("--val-frac", type=float, default=0.15,
                   help="[ablation] Anteil der Daten als Validierungsmenge.")
    p.add_argument("--emb-dim", type=int, default=64,
                   help="[ablation] Embedding-Dimension.")
    p.add_argument("--lr", type=float, default=1e-3,
                   help="[ablation] Lernrate.")
    p.add_argument("--seed", type=int, default=0,
                   help="[ablation] Zufallsseed.")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)

    # Checkpoints bestimmen (je nach Modus)
    if args.mode == "ablation":
        ck_gnn = os.path.join(args.out_dir, f"ckpt_layers{args.layers}.pt")
        ck_base = os.path.join(args.out_dir, "ckpt_layers0.pt")
        train_subprocess(args.dataset_dir, args.layers, ck_gnn, args.epochs,
                         args.batch_size, args.aux_weight, args.lr,
                         args.device, args.seed)
        train_subprocess(args.dataset_dir, 0, ck_base, args.epochs,
                         args.batch_size, args.aux_weight, args.lr,
                         args.device, args.seed)
        runs = [(f"GNN (L={args.layers})", ck_gnn), ("Baseline (L=0)", ck_base)]
    else:
        if not args.ckpt:
            raise SystemExit("--ckpt erforderlich (mode=eval).")
        runs = [("Modell A", args.ckpt)]
        if args.compare:
            runs.append(("Modell B", args.compare))

    # Auswerten
    summaries, snr_curves, mag_curves, pr_curves = [], {}, {}, {}
    cms = {}
    for name, ck in runs:
        s, viz = evaluate_one(ck, args.dataset_dir, args.device,
                              args.batch_size, args.target_fpr, name)
        print_summary(s)
        summaries.append(s)
        snr_curves[name] = viz["snr_curve"]
        mag_curves[name] = viz["mag_curve"]
        pr_curves[name] = viz["pr"]
        cms[name] = viz["cm"]

    # Plots
    for name, cm in cms.items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        plot_confusion(cm, os.path.join(args.out_dir, f"confusion_{safe}.png"),
                       title=f"Konfusionsmatrix - {name}")
    plot_detection_vs_snr(snr_curves,
                          os.path.join(args.out_dir, "detection_vs_snr.png"),
                          thr_info=f"(Schwelle @ FPR={args.target_fpr})")
    if any(c[0].size for c in mag_curves.values()):
        plot_detection_vs_snr(
            {k: v for k, v in mag_curves.items()},
            os.path.join(args.out_dir, "detection_vs_magnitude.png"),
            thr_info="(ueber Magnitude)")
        # x-Achse bei Magnitude umbenennen
    plot_pr(pr_curves, os.path.join(args.out_dir, "pr_curve.png"))

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\n[done] Plots + metrics.json -> {args.out_dir}")


if __name__ == "__main__":
    main()