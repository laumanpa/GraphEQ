"""Training-history visualisation."""
from __future__ import annotations

import json
import math


def plot_history(log_path: str, save_png: bool = True, show: bool = False) -> None:
    """Read a _history.json file and plot the training curves."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not available — run: pip install matplotlib")
        return

    with open(log_path) as fh:
        log = json.load(fh)

    history = log["history"]
    meta = log.get("metadata", {})
    epochs = [h["epoch"] for h in history]

    has_mag = all(h["train"].get("mag_mae") is not None for h in history) and not all(
        math.isnan(h["train"]["mag_mae"]) for h in history
    )

    n_rows = 3 if has_mag else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 3.5 * n_rows), sharex=True)

    def _get(key, split):
        vals = []
        for h in history:
            v = h[split].get(key, float("nan"))
            vals.append(float("nan") if v is None else v)
        return vals

    # Loss
    ax = axes[0]
    ax.plot(epochs, _get("loss", "train"), label="train loss", color="steelblue")
    ax.plot(epochs, _get("loss", "val"), label="val loss", color="tomato")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, _get("acc_class", "train"), "--", label="train acc_class",
            color="steelblue", alpha=0.7)
    ax.plot(epochs, _get("acc_class", "val"), "--", label="val acc_class",
            color="tomato", alpha=0.7)
    ax.plot(epochs, _get("acc_detect", "train"), label="train acc_detect",
            color="steelblue")
    ax.plot(epochs, _get("acc_detect", "val"), label="val acc_detect",
            color="tomato")
    best_ep = meta.get("best_epoch")
    if best_ep is not None:
        ax.axvline(best_ep, color="gold", linestyle=":", linewidth=1.5,
                   label=f"best epoch {best_ep}")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    if has_mag:
        ax = axes[2]
        ax.plot(epochs, _get("mag_mae", "train"), label="train mag_mae",
                color="steelblue")
        ax.plot(epochs, _get("mag_mae", "val"), label="val mag_mae", color="tomato")
        ax.set_ylabel("Mag MAE")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Epoch")
    title_parts = ["GNN Detector Training"]
    if meta.get("args"):
        a = meta["args"]
        title_parts.append(
            f"emb={a.get('emb_dim')} layers={a.get('layers')} "
            f"lr={a.get('lr')} bs={a.get('batch_size')}"
        )
    if meta.get("timestamp"):
        title_parts.append(meta["timestamp"])
    fig.suptitle("\n".join(title_parts), fontsize=10)
    fig.tight_layout()

    if save_png:
        png_path = log_path.replace("_history.json", "_history.png")
        fig.savefig(png_path, dpi=120, bbox_inches="tight")
        print(f"[plot] saved: {png_path}")
    if show:
        plt.show()
    plt.close(fig)
