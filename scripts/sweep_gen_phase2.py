#!/usr/bin/env python3
"""Generate a random-search sweep spec for phase 2 of the sweep.

Deterministic (seed-based) so the generated YAML is reproducible.  Each
run of this helper overwrites configs/sweep_phase2.yaml with N trials
sampled from the search space.

The resulting YAML can be edited manually before being passed to
scripts/sweep.py — that's the point of writing it to disk instead of
sampling inline: the trials are auditable.

Usage::

    python scripts/sweep_gen_phase2.py --n-trials 16 --seed 0 \\
        --best-trial-from-phase1 101_coh_mag

The ``--best-trial-from-phase1`` flag preselects the plugin combination
that won phase 1, so phase 2 tunes hyperparameters of that exact
configuration rather than re-exploring plugins.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import yaml


# Map phase-1 trial names to (edge_features, heads, use_wst, loss_terms)
PLUGIN_CONFIGS = {
    "000_baseline":     (["geodesic"], False, False),
    "001_coh":          (["geodesic", "coherence_cc"], False, False),
    "010_wst":          (["geodesic"], False, True),
    "011_coh_wst":      (["geodesic", "coherence_cc"], False, True),
    "100_mag":          (["geodesic"], True, False),
    "101_coh_mag":      (["geodesic", "coherence_cc"], True, False),
    "110_wst_mag":      (["geodesic"], True, True),
    "111_coh_wst_mag":  (["geodesic", "coherence_cc"], True, True),
}


def _build_heads(use_mag: bool):
    heads = [{"name": "classify"}, {"name": "p_onset"}]
    if use_mag:
        heads.append({"name": "magnitude"})
    return heads


def _build_loss_terms(aux_weight: float, mag_weight: float, use_mag: bool):
    terms = [{"name": "cross_entropy", "weight": 1.0}]
    if aux_weight > 0:
        terms.append({"name": "p_onset_mse", "weight": float(aux_weight)})
    if use_mag and mag_weight > 0:
        terms.append({"name": "magnitude_nll", "weight": float(mag_weight)})
    return terms


def main():
    p = argparse.ArgumentParser(
        description="Generate a random-search sweep spec (phase 2).")
    p.add_argument("--n-trials", type=int, default=16,
                   help="Number of random-search trials to sample.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--best-trial-from-phase1", default="101_coh_mag",
                   choices=list(PLUGIN_CONFIGS.keys()),
                   help="Plugin combination to use for all phase-2 trials. "
                        "Pick this based on the phase-1 sweep report.")
    p.add_argument("--out", default=None,
                   help="Output YAML path "
                        "(default: configs/sweep_phase2.yaml).")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--dataset-dir", default="./dataset_v4")
    p.add_argument("--val-dataset-dir", default="./dataset_v4_val")
    args = p.parse_args()

    out_path = args.out or os.path.join(
        os.path.dirname(__file__), "..", "configs", "sweep_phase2.yaml")

    edge_features, use_mag, use_wst = PLUGIN_CONFIGS[args.best_trial_from_phase1]

    rng = np.random.default_rng(args.seed)
    trials = []
    for i in range(args.n_trials):
        # Random-search distributions
        emb_dim    = int(rng.choice([32, 64, 96, 128]))
        layers     = int(rng.choice([2, 3, 4]))
        # log-uniform over [1e-4, 3e-3]
        lr         = float(10 ** rng.uniform(np.log10(1e-4), np.log10(3e-3)))
        aux_weight = float(rng.choice([0.0, 0.1, 0.2, 0.5]))
        if use_mag:
            mag_weight = float(rng.choice([0.2, 0.5, 1.0]))
        else:
            mag_weight = 0.0
        batch_size = int(rng.choice([16, 32]))

        name = f"p2_{i:03d}_emb{emb_dim}_L{layers}_lr{lr:.0e}".replace(
            "e-0", "e-").replace("e+0", "e")
        trials.append({
            "name": name,
            "overrides": {
                "features": {"edge": edge_features},
                "model": {
                    "emb_dim": emb_dim,
                    "layers": layers,
                    "use_wst": use_wst,
                    "heads": _build_heads(use_mag),
                },
                "training": {
                    "batch_size": batch_size,
                    "lr": float(round(lr, 6)),
                    "loss_terms": _build_loss_terms(
                        aux_weight, mag_weight, use_mag),
                },
            },
        })

    spec = {
        "sweep": {
            "out_dir": "./sweeps/phase2",
            "base_config": "configs/default.yaml",
            "dataset_dir": args.dataset_dir,
            "val_dataset_dir": args.val_dataset_dir,
            "epochs": args.epochs,
            "device": "auto",
            "seed": 0,
            "jobs": 1,
            "target_fpr": 0.01,
            "objective": "combined",
            "spotcheck": {
                "enabled": False,
                "top_n": 3,
                "threshold_from_eval": True,
                "sds_root": "/home/plaumann/slink_qseek/data_copy",
                "inventory": "/home/plaumann/slink_qseek/metadata2/*.xml",
                "start": "2018-01-13T04:00:00",
                "end":   "2018-01-13T05:30:00",
                "target_sps": 40.0,
                "step_s": 15.0,
                "knn_k": 10,
                "catalogs": [
                    "dlf:/home/plaumann/slink_qseek/template_matching/DLF_all.dat",
                    "qseek:/home/plaumann/slink_qseek/catalog_clean_7yrs.csv",
                ],
                "match_tol_s": 30.0,
            },
            "_phase2_meta": {
                "based_on_phase1_trial": args.best_trial_from_phase1,
                "n_trials": args.n_trials,
                "seed": args.seed,
            },
        },
        "trials": trials,
    }

    with open(out_path, "w") as fh:
        yaml.safe_dump(spec, fh, sort_keys=False)
    print(f"[gen] wrote {args.n_trials} trials -> {out_path}")
    print(f"[gen] plugin config: {args.best_trial_from_phase1}")
    print(f"[gen] seed: {args.seed}")


if __name__ == "__main__":
    main()
