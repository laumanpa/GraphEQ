#!/usr/bin/env python3
"""CLI: evaluate a trained GNN detector checkpoint.

Primary usage (config-driven):
    python scripts/evaluate.py --config configs/evaluate.yaml

Overrides:
    python scripts/evaluate.py --config configs/evaluate.yaml --target-fpr 0.05
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from grapheq._config import load, get, resolve_device
from grapheq.evaluate.metrics import evaluate_one, print_summary
from grapheq.evaluate.plots import (
    plot_confusion, plot_detection_vs_snr, plot_pr,
    plot_pick_reliability, plot_separation_recall, plot_mdn_calibration,
)


def _train_subprocess(dataset_dir, layers, out_ckpt, epochs, batch_size,
                       aux_weight, lr, device, seed):
    cmd = [sys.executable,
           os.path.join(os.path.dirname(__file__), "train.py"),
           "--dataset-dir", dataset_dir, "--epochs", str(epochs),
           "--batch-size", str(batch_size), "--layers", str(layers),
           "--aux-weight", str(aux_weight), "--lr", str(lr),
           "--device", device, "--seed", str(seed), "--out", out_ckpt]
    print("[ablation] training:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Evaluate (and optionally ablate) the GNN detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/evaluate.yaml).")

    g = p.add_argument_group("overrides")
    g.add_argument("--mode",        choices=["eval", "ablation"], default=None)
    g.add_argument("--dataset-dir", default=None)
    g.add_argument("--ckpt",        default=None,
                   help="Checkpoint path (required for mode=eval).")
    g.add_argument("--compare",     default=None,
                   help="Second checkpoint for direct comparison.")
    g.add_argument("--out-dir",     default=None)
    g.add_argument("--batch-size",  type=int,   default=None)
    g.add_argument("--target-fpr",  type=float, default=None)
    g.add_argument("--device",      default=None)
    g.add_argument("--include-picks", action="store_true", default=None,
                   help="Also run pick_sequence calibration (reliability, "
                        "residuals, temperature) -- requires a checkpoint "
                        "with the pick_sequence head.")
    g.add_argument("--include-mdn-class", action="store_true", default=None,
                   help="Also run MDN class-posterior calibration (ECE) -- "
                        "requires a checkpoint with the mdn_posterior head.")
    g.add_argument("--dt",          type=float, default=None,
                   help="Sampling interval (s) -- only used to convert bins "
                        "to seconds for --include-picks' separation curve. "
                        "0.025 = 40Hz, this project's convention.")
    # Ablation-only overrides
    g.add_argument("--epochs",      type=int,   default=None)
    g.add_argument("--layers",      type=int,   default=None)
    g.add_argument("--aux-weight",  type=float, default=None)
    g.add_argument("--val-frac",    type=float, default=None)
    g.add_argument("--emb-dim",     type=int,   default=None)
    g.add_argument("--lr",          type=float, default=None)
    g.add_argument("--seed",        type=int,   default=None)
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "evaluate.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    e = cfg.get("evaluation", {})

    def o(key, override, default):
        return get(e, key, override=override, default=default)

    mode        = o("mode",        args.mode,        "eval")
    dataset_dir = o("dataset_dir", args.dataset_dir, None)
    ckpt        = o("ckpt",        args.ckpt,        None)
    compare     = o("compare",     args.compare,     None)
    out_dir     = o("out_dir",     args.out_dir,     "./eval")
    batch_size  = o("batch_size",  args.batch_size,  32)
    target_fpr  = o("target_fpr",  args.target_fpr,  0.01)
    device      = resolve_device(o("device", args.device, "auto"))
    include_picks     = o("include_picks",     args.include_picks,     False)
    include_mdn_class = o("include_mdn_class", args.include_mdn_class, False)
    dt                = o("dt",                args.dt,                0.025)
    epochs      = o("epochs",      args.epochs,      40)
    layers      = o("layers",      args.layers,      3)
    aux_weight  = o("aux_weight",  args.aux_weight,  0.2)
    val_frac    = o("val_frac",    args.val_frac,    0.15)
    emb_dim     = o("emb_dim",     args.emb_dim,     64)
    lr          = o("lr",          args.lr,          1e-3)
    seed        = o("seed",        args.seed,        0)

    if dataset_dir is None:
        p.error("dataset_dir is required — set evaluation.dataset_dir in config "
                "or pass --dataset-dir.")

    os.makedirs(out_dir, exist_ok=True)

    if mode == "ablation":
        ck_gnn  = os.path.join(out_dir, f"ckpt_layers{layers}.pt")
        ck_base = os.path.join(out_dir, "ckpt_layers0.pt")
        _train_subprocess(dataset_dir, layers, ck_gnn, epochs, batch_size,
                          aux_weight, lr, device, seed)
        _train_subprocess(dataset_dir, 0, ck_base, epochs, batch_size,
                          aux_weight, lr, device, seed)
        runs = [(f"GNN (L={layers})", ck_gnn), ("Baseline (L=0)", ck_base)]
    else:
        if not ckpt:
            p.error("ckpt is required for mode=eval — set evaluation.ckpt in config "
                    "or pass --ckpt.")
        runs = [("Model A", ckpt)]
        if compare:
            runs.append(("Model B", compare))

    summaries, snr_curves, mag_curves, pr_curves, cms = [], {}, {}, {}, {}
    pick_reliability_curves, separation_curves, mdn_curves = {}, {}, {}
    for name, ck in runs:
        s, viz = evaluate_one(ck, dataset_dir, device, batch_size, target_fpr, name,
                              include_picks=include_picks,
                              include_mdn_class=include_mdn_class, dt=dt)
        print_summary(s)
        summaries.append(s)
        snr_curves[name] = viz["snr_curve"]
        mag_curves[name] = viz["mag_curve"]
        pr_curves[name]  = viz["pr"]
        cms[name]        = viz["cm"]

        pk = s.get("picks")
        if pk and pk.get("available"):
            pick_reliability_curves[name] = pk["reliability"]
            sep = pk["separation_curve"]
            separation_curves[name] = (np.array(sep["centers_s"]),
                                       np.array(sep["recall"]),
                                       np.array(sep["counts"]))
        mc = s.get("mdn_class")
        if mc and mc.get("available"):
            mdn_curves[name] = mc

    for name, cm in cms.items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        plot_confusion(cm, os.path.join(out_dir, f"confusion_{safe}.png"),
                       title=f"Confusion Matrix — {name}")
    plot_detection_vs_snr(snr_curves,
                          os.path.join(out_dir, "detection_vs_snr.png"),
                          thr_info=f"(threshold @ FPR={target_fpr})")
    if any(c[0].size for c in mag_curves.values()):
        plot_detection_vs_snr(
            {k: v for k, v in mag_curves.items()},
            os.path.join(out_dir, "detection_vs_magnitude.png"),
            thr_info="(vs. magnitude)")
    plot_pr(pr_curves, os.path.join(out_dir, "pr_curve.png"))

    if pick_reliability_curves:
        plot_pick_reliability(pick_reliability_curves,
                              os.path.join(out_dir, "pick_reliability.png"))
        plot_separation_recall(separation_curves,
                               os.path.join(out_dir, "separation_recall.png"))
    if mdn_curves:
        plot_mdn_calibration(mdn_curves,
                             os.path.join(out_dir, "mdn_calibration.png"))

    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(summaries, fh, indent=2)
    print(f"\n[done] plots + metrics.json -> {out_dir}")


if __name__ == "__main__":
    main()
