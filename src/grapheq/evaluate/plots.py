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
