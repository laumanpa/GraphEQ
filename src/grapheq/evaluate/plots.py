"""Diagnostic plots for model evaluation."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data.schema import CLASSES


def plot_confusion(cm: np.ndarray, out_path: str,
                   title: str = "Confusion Matrix") -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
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


def plot_detection_vs_snr(curves: Dict[str, Tuple], out_path: str,
                          thr_info: str = "") -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, (centers, recall, counts) in curves.items():
        if centers.size == 0:
            continue
        ax.plot(centers, recall, marker="o", label=name)
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Detection rate (Recall)")
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.5, ls=":", c="gray", lw=0.8)
    ax.set_title(f"Detection vs. SNR {thr_info}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_pr(curves: Dict[str, Tuple], out_path: str) -> None:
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


def plot_pick_reliability(curves: Dict[str, dict], out_path: str) -> None:
    """Reliability diagram for pick sigma: observed vs. nominal Gaussian
    coverage at k=0.5,1,2,3 (``evaluate.metrics.pick_reliability`` output,
    one dict per named run). Below the y=x diagonal means overconfident sigma.
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1.0, zorder=1, label="perfect calibration")
    for name, rel in curves.items():
        if not rel:
            continue
        pts = sorted(rel.items(), key=lambda kv: kv[1]["theoretical"])
        xs = [v["theoretical"] for _, v in pts]
        ys = [v["observed"] for _, v in pts]
        ax.plot(xs, ys, marker="o", lw=1.6, zorder=2, label=name)
    ax.set_xlabel("Nominal Gaussian coverage")
    ax.set_ylabel("Observed coverage")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_title("Pick sigma reliability")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_separation_recall(curves: Dict[str, Tuple], out_path: str) -> None:
    """Recall of two true onsets at one station vs. their time separation
    (``evaluate.metrics.separation_recall_curve`` output, ``(centers_s,
    recall, counts)`` per named run) -- the direct measure of "can the
    model tell two nearby events apart."
    """
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, (centers, recall, counts) in curves.items():
        if len(centers) == 0:
            continue
        ax.plot(centers, recall, marker="o", label=name)
    ax.set_xlabel("True separation between two onsets [s]")
    ax.set_ylabel("Recall (both picks matched)")
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(0.5, ls=":", c="gray", lw=0.8)
    ax.set_title("Separation recall (pick_sequence)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_mdn_calibration(curves: Dict[str, dict], out_path: str) -> None:
    """Confidence-calibration reliability diagram for the MDN class
    posterior (``evaluate.posterior.mdn_class_reliability`` output, one
    dict with ``bins``/``ece`` per named run). Point size scales with bin
    count so sparsely-populated confidence bins read as less certain.
    """
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1.0, zorder=1, label="perfect calibration")
    for name, mc in curves.items():
        bins = mc.get("bins") if mc else None
        if not bins:
            continue
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ns = np.array([b["n"] for b in bins], dtype=float)
        sizes = 20.0 + 80.0 * (ns / max(ns.max(), 1.0))
        ax.plot(xs, ys, lw=1.2, zorder=2, alpha=0.6,
               label=f"{name} (ECE={mc['ece']:.3f})")
        ax.scatter(xs, ys, s=sizes, zorder=3)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_title("MDN class-posterior calibration")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
