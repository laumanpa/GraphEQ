"""Visualise graph-level embeddings to diagnose HYBRID recall.

Extracts the g_graph readout (mean+max pooled node embeddings, input to the
classify head) for every sample in the validation set, reduces to 2D with UMAP
(falls back to PCA if umap-learn is not installed), and writes a set of
diagnostic figures.

Usage
-----
    # From the GraphEQ repo root:
    python scripts/visualize_embeddings.py \\
        --ckpt sweeps/phase1/001_coh/model.pt \\
        --dataset /home/plaumann/slink_qseek/dlf_modelling/dataset_v3_val \\
        --out sweeps/phase1/001_coh/embeddings/

    # Overlay multiple checkpoints on the same UMAP axes:
    python scripts/visualize_embeddings.py \\
        --ckpt sweeps/phase1/001_coh/model.pt \\
               sweeps/phase1/111_coh_wst_mag/model.pt \\
        --dataset /home/plaumann/slink_qseek/dlf_modelling/dataset_v3_val \\
        --out sweeps/phase1/embedding_compare/

Output files (written to --out directory)
------------------------------------------
  umap_true.png          UMAP coloured by true class label
  umap_events.png        Same, NOISE excluded — easier to see event-class overlap
  umap_hybrid.png        HYBRID-focused: correct vs. mis-predicted, coloured by
                         what class each HYBRID sample was actually assigned to
  centroid_distances.png Cosine-distance matrix between per-class mean embeddings
  overlap_stats.txt      kNN purity and centroid distances as plain text
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from grapheq.data.schema import CLASSES, CLASS_TO_IDX
from grapheq.data.io import load_graphs_with_meta, collate_graphs
from grapheq.evaluate.metrics import load_model


# ── visual style ───────────────────────────────────────────────────────────────
CLASS_COLORS = {
    "NOISE":  "#aaaaaa",
    "VT":     "#2196F3",   # blue
    "LF":     "#4CAF50",   # green
    "DLF":    "#FF9800",   # orange
    "HYBRID": "#E91E63",   # pink/red
}
MARKER_SIZE = 18
ALPHA = 0.55


# ── embedding extraction ───────────────────────────────────────────────────────

def extract_embeddings(model, graphs, device: str,
                       batch_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (embeddings, true_y, pred_y) for all graphs.

    Uses a forward hook to capture g_graph (the mean+max readout that feeds
    the classify head) without modifying the model.
    """
    captured: List[torch.Tensor] = []

    def _hook(module, inputs, output):
        # output is the dict returned by SeismoGNN.forward; g_graph is an
        # intermediate tensor — we capture it via the hook on the model itself
        # and pull it from the inputs to the first head instead.
        pass

    # Hook the classify head's forward to intercept g_graph
    # (g_graph is the second positional argument: head(h_node, g_graph, f, b))
    def _graph_hook(module, args, kwargs):
        # args = (h_node, g_graph, f, batch)
        if len(args) >= 2:
            captured.append(args[1].detach().cpu())

    classify_head = model.head_modules[0]
    handle = classify_head.register_forward_pre_hook(_graph_hook, with_kwargs=True)

    true_y_list, pred_y_list = [], []
    noise_idx = CLASS_TO_IDX["NOISE"]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(graphs), batch_size):
            chunk = graphs[i : i + batch_size]
            b = collate_graphs(chunk)
            for k in ("x", "edge_index", "edge_attr", "y",
                      "node_p", "node_mask", "node_amp",
                      "mag", "mag_mask", "batch"):
                b[k] = b[k].to(device)
            out = model(b)
            pred_y_list.extend(out["logits"].argmax(-1).cpu().tolist())
            true_y_list.extend(b["y"].cpu().tolist())

    handle.remove()

    embeddings = torch.cat(captured, dim=0).numpy()
    return embeddings, np.array(true_y_list), np.array(pred_y_list)


# ── dimensionality reduction ───────────────────────────────────────────────────

def reduce_2d(embeddings: np.ndarray, method: str = "umap") -> np.ndarray:
    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42,
                                n_neighbors=30, min_dist=0.1, metric="cosine")
            return reducer.fit_transform(embeddings)
        except ImportError:
            print("[warn] umap-learn not found, falling back to PCA. "
                  "Install with: pip install umap-learn")
            method = "pca"
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=2).fit_transform(embeddings)
    raise ValueError(f"Unknown method: {method}")


# ── per-class cosine distance matrix ─────────────────────────────────────────

def centroid_cosine_distances(embeddings: np.ndarray,
                               true_y: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    labels = [c for c in CLASSES if (true_y == CLASS_TO_IDX[c]).any()]
    centroids = np.stack([
        embeddings[true_y == CLASS_TO_IDX[c]].mean(axis=0) for c in labels
    ])
    # L2-normalise for cosine distance
    norms = np.linalg.norm(centroids, axis=1, keepdims=True).clip(min=1e-8)
    normed = centroids / norms
    dist = 1.0 - normed @ normed.T   # cosine distance matrix
    return dist, labels


# ── kNN purity ────────────────────────────────────────────────────────────────

def knn_purity(embeddings: np.ndarray, true_y: np.ndarray, k: int = 20) -> Dict[str, float]:
    """For each class, what fraction of each sample's k nearest neighbours
    share the same class label? High purity → tight cluster."""
    from sklearn.metrics import pairwise_distances
    # Cosine distance between all pairs (expensive for large datasets — subsample if needed)
    n = len(embeddings)
    if n > 4000:
        rng = np.random.default_rng(0)
        idx = rng.choice(n, 4000, replace=False)
        embeddings, true_y = embeddings[idx], true_y[idx]

    dist = pairwise_distances(embeddings, metric="cosine")
    np.fill_diagonal(dist, np.inf)

    purity: Dict[str, float] = {}
    for cls in CLASSES:
        ci = CLASS_TO_IDX[cls]
        mask = true_y == ci
        if not mask.any():
            continue
        rows = dist[mask]
        nn_labels = true_y[np.argsort(rows, axis=1)[:, :k]]
        purity[cls] = float((nn_labels == ci).mean())
    return purity


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_umap_true(xy: np.ndarray, true_y: np.ndarray, title: str,
                   out_path: str, exclude_noise: bool = False):
    fig, ax = plt.subplots(figsize=(8, 7))
    classes_to_plot = CLASSES[1:] if exclude_noise else CLASSES
    for cls in classes_to_plot:
        idx = CLASS_TO_IDX[cls]
        mask = true_y == idx
        if not mask.any():
            continue
        ax.scatter(xy[mask, 0], xy[mask, 1],
                   c=CLASS_COLORS[cls], s=MARKER_SIZE, alpha=ALPHA,
                   label=f"{cls} (n={mask.sum()})", linewidths=0)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(markerscale=2, framealpha=0.8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_hybrid_detail(xy: np.ndarray, true_y: np.ndarray, pred_y: np.ndarray,
                       out_path: str):
    """Two panels: left = all classes (HYBRID highlighted), right = HYBRID only,
    coloured by what it was predicted as."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── left: global view, HYBRID on top ──────────────────────────────────────
    ax = axes[0]
    ax.set_title("All classes — HYBRID on top", fontsize=12)
    for cls in CLASSES[1:]:
        ci = CLASS_TO_IDX[cls]
        mask = (true_y == ci) & (true_y != CLASS_TO_IDX["HYBRID"])
        if not mask.any():
            continue
        ax.scatter(xy[mask, 0], xy[mask, 1],
                   c=CLASS_COLORS[cls], s=MARKER_SIZE, alpha=0.25,
                   linewidths=0, label=cls, zorder=2)
    hy_mask = true_y == CLASS_TO_IDX["HYBRID"]
    ax.scatter(xy[hy_mask, 0], xy[hy_mask, 1],
               c=CLASS_COLORS["HYBRID"], s=MARKER_SIZE * 2, alpha=0.85,
               linewidths=0.4, edgecolors="k", label="HYBRID", zorder=3)
    ax.legend(markerscale=1.5, framealpha=0.8)
    ax.axis("off")

    # ── right: HYBRID samples only, coloured by predicted class ───────────────
    ax = axes[1]
    ax.set_title("HYBRID samples — colour = predicted class", fontsize=12)
    hy_xy = xy[hy_mask]
    hy_pred = pred_y[hy_mask]
    predicted_classes = sorted(set(hy_pred.tolist()))
    patches = []
    for pi in predicted_classes:
        pmask = hy_pred == pi
        cls_name = CLASSES[pi]
        correct = pi == CLASS_TO_IDX["HYBRID"]
        color = CLASS_COLORS[cls_name]
        marker = "o" if correct else "X"
        ax.scatter(hy_xy[pmask, 0], hy_xy[pmask, 1],
                   c=color, s=MARKER_SIZE * (2 if correct else 2.5),
                   alpha=0.9, marker=marker,
                   linewidths=0.4 if correct else 0.6,
                   edgecolors="k" if not correct else "none",
                   zorder=3)
        label = f"→ {cls_name} ({'correct' if correct else 'wrong'}) n={pmask.sum()}"
        patches.append(mpatches.Patch(color=color, label=label))
    ax.legend(handles=patches, framealpha=0.8, fontsize=9)
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_centroid_distances(dist: np.ndarray, labels: List[str], out_path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(dist, vmin=0, vmax=1, cmap="YlOrRd")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title("Cosine distance between class centroids\n(lower = closer in embedding space)", fontsize=11)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{dist[i, j]:.3f}", ha="center", va="center",
                    fontsize=9, color="white" if dist[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="cosine distance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


def plot_class_spreads(embeddings: np.ndarray, true_y: np.ndarray,
                       xy: np.ndarray, out_path: str):
    """Plot intra-class std in the full embedding and in 2D."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Full-dim intra-class L2 spread
    ax = axes[0]
    names, spreads = [], []
    for cls in CLASSES:
        ci = CLASS_TO_IDX[cls]
        mask = true_y == ci
        if not mask.any():
            continue
        e = embeddings[mask]
        spread = np.linalg.norm(e - e.mean(0), axis=1).mean()
        names.append(cls)
        spreads.append(spread)
    colors = [CLASS_COLORS[n] for n in names]
    bars = ax.bar(names, spreads, color=colors)
    ax.set_ylabel("Mean L2 distance to class centroid")
    ax.set_title("Intra-class spread (embedding space)\nLower = tighter cluster")
    for bar, v in zip(bars, spreads):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)

    # 2D UMAP intra-class spread
    ax = axes[1]
    names2, spreads2 = [], []
    for cls in CLASSES:
        ci = CLASS_TO_IDX[cls]
        mask = true_y == ci
        if not mask.any():
            continue
        e2 = xy[mask]
        spread2 = np.linalg.norm(e2 - e2.mean(0), axis=1).mean()
        names2.append(cls)
        spreads2.append(spread2)
    colors2 = [CLASS_COLORS[n] for n in names2]
    bars2 = ax.bar(names2, spreads2, color=colors2)
    ax.set_ylabel("Mean L2 distance to class centroid (2D UMAP)")
    ax.set_title("Intra-class spread (2D UMAP)")
    for bar, v in zip(bars2, spreads2):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True,
                   help="Path(s) to model checkpoint(s) (model.pt)")
    p.add_argument("--dataset", required=True,
                   help="Validation dataset directory")
    p.add_argument("--out", required=True,
                   help="Output directory for figures")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--method", choices=["umap", "pca"], default="umap",
                   help="Dimensionality reduction method (default: umap)")
    p.add_argument("--knn-k", type=int, default=20,
                   help="k for kNN purity computation")
    return p.parse_args()


def run_one(ckpt_path: str, dataset_dir: str, device: str,
            batch_size: int, method: str, knn_k: int, out_dir: str):
    name = Path(ckpt_path).parent.name   # e.g. "001_coh"
    trial_out = os.path.join(out_dir, name)
    os.makedirs(trial_out, exist_ok=True)
    print(f"\n[embed] {name}")

    print("  loading model …")
    model, T, _, edge_features = load_model(ckpt_path, device)

    print("  loading dataset …")
    graphs, _ = load_graphs_with_meta(dataset_dir, T, edge_features=edge_features)
    print(f"  {len(graphs)} graphs")

    print("  extracting embeddings …")
    embeddings, true_y, pred_y = extract_embeddings(
        model, graphs, device, batch_size)
    print(f"  embeddings shape: {embeddings.shape}")

    print(f"  reducing to 2D with {method} …")
    xy = reduce_2d(embeddings, method=method)

    # ── figures ───────────────────────────────────────────────────────────────
    print("  plotting …")
    plot_umap_true(xy, true_y,
                   title=f"{name} — all classes",
                   out_path=os.path.join(trial_out, "umap_true.png"))

    plot_umap_true(xy, true_y,
                   title=f"{name} — events only (NOISE hidden)",
                   out_path=os.path.join(trial_out, "umap_events.png"),
                   exclude_noise=True)

    plot_hybrid_detail(xy, true_y, pred_y,
                       out_path=os.path.join(trial_out, "umap_hybrid.png"))

    dist, dlabels = centroid_cosine_distances(embeddings, true_y)
    plot_centroid_distances(dist, dlabels,
                            out_path=os.path.join(trial_out, "centroid_distances.png"))

    plot_class_spreads(embeddings, true_y, xy,
                       out_path=os.path.join(trial_out, "class_spreads.png"))

    # ── text report ───────────────────────────────────────────────────────────
    purity = knn_purity(embeddings, true_y, k=knn_k)

    txt_path = os.path.join(trial_out, "overlap_stats.txt")
    with open(txt_path, "w") as f:
        f.write(f"Embedding diagnostics — {name}\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"kNN purity (k={knn_k}, cosine distance)\n")
        f.write("  Fraction of k nearest neighbours sharing the same class.\n")
        f.write("  1.0 = perfectly isolated cluster; 0.2 = random (5 classes)\n\n")
        for cls, pur in sorted(purity.items(), key=lambda x: -x[1]):
            bar = "█" * int(pur * 30)
            f.write(f"  {cls:<8} {pur:.3f}  {bar}\n")

        f.write("\n\nCosine distance matrix between class centroids\n")
        f.write("  (lower = closer; 0 = identical direction; 1 = orthogonal)\n\n")
        header = "        " + "".join(f"{l:>8}" for l in dlabels)
        f.write(header + "\n")
        for i, li in enumerate(dlabels):
            row = f"  {li:<6}" + "".join(f"{dist[i,j]:>8.4f}" for j in range(len(dlabels)))
            f.write(row + "\n")

        # HYBRID-specific: which class is it closest to in centroid space?
        if "HYBRID" in dlabels:
            hi = dlabels.index("HYBRID")
            neighbours = [(dlabels[j], dist[hi, j])
                          for j in range(len(dlabels)) if j != hi]
            neighbours.sort(key=lambda x: x[1])
            f.write(f"\n\nHYBRID centroid nearest neighbours:\n")
            for cls, d in neighbours:
                f.write(f"  {cls:<8}  cosine dist = {d:.4f}\n")

        # Confusion: where do HYBRID samples go?
        hy_mask = true_y == CLASS_TO_IDX["HYBRID"]
        if hy_mask.any():
            hy_pred = pred_y[hy_mask]
            f.write(f"\n\nHYBRID predictions (n={hy_mask.sum()}):\n")
            for ci, cls in enumerate(CLASSES):
                n = (hy_pred == ci).sum()
                if n:
                    pct = 100 * n / hy_mask.sum()
                    f.write(f"  predicted {cls:<8}: {n:4d}  ({pct:.1f}%)\n")

    print(f"  saved: {txt_path}")
    return embeddings, true_y, xy   # returned for optional multi-model overlay


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    all_embeddings, all_true_y, all_xy = [], [], []
    all_names = []

    for ckpt in args.ckpt:
        emb, ty, xy = run_one(
            ckpt_path=ckpt,
            dataset_dir=args.dataset,
            device=args.device,
            batch_size=args.batch_size,
            method=args.method,
            knn_k=args.knn_k,
            out_dir=args.out,
        )
        all_embeddings.append(emb)
        all_true_y.append(ty)
        all_xy.append(xy)
        all_names.append(Path(ckpt).parent.name)

    # ── multi-model side-by-side comparison ────────────────────────────────────
    if len(args.ckpt) > 1:
        n = len(args.ckpt)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
        if n == 1:
            axes = [axes]
        for ax, name, xy, true_y in zip(axes, all_names, all_xy, all_true_y):
            for cls in CLASSES[1:]:
                ci = CLASS_TO_IDX[cls]
                mask = true_y == ci
                if not mask.any():
                    continue
                ax.scatter(xy[mask, 0], xy[mask, 1],
                           c=CLASS_COLORS[cls], s=MARKER_SIZE, alpha=ALPHA,
                           label=cls, linewidths=0)
            ax.set_title(name, fontsize=12)
            ax.axis("off")
        axes[-1].legend(markerscale=2, bbox_to_anchor=(1.05, 1), loc="upper left")
        fig.suptitle("Embedding comparison — events only", fontsize=13)
        fig.tight_layout()
        cmp_path = os.path.join(args.out, "comparison_events.png")
        fig.savefig(cmp_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\n  saved comparison: {cmp_path}")

    print("\n[embed] done.")


if __name__ == "__main__":
    main()
