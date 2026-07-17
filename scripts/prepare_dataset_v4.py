#!/usr/bin/env python3
"""Prepare dataset_v4 = dataset_v3 events + real noise.

dataset_v3 had 10k synthetic noise .npz files without catalog entries, so
they were silently skipped by the loader.  dataset_v4 fixes this by building
a fresh dataset with:

  1. All seismic events from dataset_v3  (symlinked)
  2. Real noise graphs from noise_pool   (using real station waveforms)

Synthetic 1/f NOISE graphs are deliberately not generated: their spectrum
is unfiltered while every other trace in the dataset (event signal and its
real-noise background alike) is bandpassed, which let the network separate
NOISE from events on that spectral mismatch alone instead of learning
genuine signal detection.

IMPORTANT — geometry leak
-------------------------
For EVENT vs. NOISE to be learnable from the *waveform* rather than from the
network geometry, the events and the real-noise graphs must share one
station-geometry distribution.  The real-noise graphs use the real station
coordinates, so the source events (dataset_v3, symlinked below) must have
been generated in real-geometry mode — i.e. with ``GenConfig.inventory_glob``
(and ideally ``noise_pool_dir``) set when running
``scripts/generate_dataset.py``.  If the source events still use random
synthetic layouts, regenerate them before running this script; otherwise the
GNN separates the classes on geometry alone.

Usage:
    python scripts/prepare_dataset_v4.py [options]

    # Quick test (50 real noise graphs):
    python scripts/prepare_dataset_v4.py --n-real 50 --dry-run

    # Full preparation:
    python scripts/prepare_dataset_v4.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


DATASET_V3   = "/home/plaumann/slink_qseek/dlf_modelling/dataset_v3"
NOISE_POOL   = "/home/plaumann/slink_qseek/dlf_modelling/noise_pool"
INVENTORY    = "/home/plaumann/slink_qseek/metadata2/*.xml"
DATASET_V4   = "/home/plaumann/slink_qseek/dlf_modelling/dataset_v4"
VAL_V3       = "/home/plaumann/slink_qseek/dlf_modelling/dataset_v3_val"
VAL_V4       = "/home/plaumann/slink_qseek/dlf_modelling/dataset_v4_val"

# T and dt must match dataset_v3 (read from gen_config)
T_TRAIN = 3600
DT      = 0.025

N_REAL_NOISE = 2000   # real noise graphs to add to train
N_REAL_VAL   = 500    # real noise for val


def _symlink_events(src_dir: str, dst_dir: str, dry_run: bool = False):
    """Symlink all event_*.npz from src to dst (skip if already exists)."""
    added = 0
    for src in sorted(glob.glob(os.path.join(src_dir, "event_*.npz"))):
        # Skip old short-format noise files from dataset_v3
        if "noise_" in os.path.basename(src):
            continue
        dst = os.path.join(dst_dir, os.path.basename(src))
        if os.path.exists(dst) or os.path.islink(dst):
            continue
        if not dry_run:
            os.symlink(os.path.abspath(src), dst)
        added += 1
    return added


def _copy_catalog(src_dir: str, dst_dir: str, dry_run: bool = False):
    """Copy catalog.jsonl (events only, no NOISE entries)."""
    src = os.path.join(src_dir, "catalog.jsonl")
    dst = os.path.join(dst_dir, "catalog.jsonl")
    if os.path.exists(dst):
        return False
    if not dry_run:
        with open(src) as f_in, open(dst, "w") as f_out:
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                lab = json.loads(line)
                if lab.get("event_class") != "NOISE":
                    f_out.write(line + "\n")
    return True


def main():
    pa = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    pa.add_argument("--src",          default=DATASET_V3)
    pa.add_argument("--val-src",      default=VAL_V3)
    pa.add_argument("--noise-pool",   default=NOISE_POOL)
    pa.add_argument("--inventory",    default=INVENTORY)
    pa.add_argument("--dst",          default=DATASET_V4)
    pa.add_argument("--val-dst",      default=VAL_V4)
    pa.add_argument("--n-real",       type=int, default=N_REAL_NOISE,
                    help="Real noise graphs (train)")
    pa.add_argument("--n-real-val",   type=int, default=N_REAL_VAL)
    pa.add_argument("--T",            type=int, default=T_TRAIN)
    pa.add_argument("--dt",           type=float, default=DT)
    pa.add_argument("--seed",         type=int, default=42)
    pa.add_argument("--skip-val",     action="store_true",
                    help="Skip validation set preparation.")
    pa.add_argument("--dry-run",      action="store_true")
    args = pa.parse_args()

    from grapheq.data.noise import generate_real_noise_graphs

    # ── training set ─────────────────────────────────────────────────────────
    print(f"\n[v4] Preparing training set: {args.dst}")
    if not args.dry_run:
        os.makedirs(args.dst, exist_ok=True)
        # Copy gen_config.json so _infer_T works correctly
        src_cfg = os.path.join(args.src, "gen_config.json")
        dst_cfg = os.path.join(args.dst, "gen_config.json")
        if os.path.exists(src_cfg) and not os.path.exists(dst_cfg):
            shutil.copy2(src_cfg, dst_cfg)

    n_linked = _symlink_events(args.src, args.dst, args.dry_run)
    cat_ok   = _copy_catalog(args.src, args.dst, args.dry_run)
    print(f"  {n_linked} event .npz symlinked from {args.src}")
    print(f"  catalog copied: {cat_ok}")

    if not args.dry_run:
        print(f"\n[v4] Generating {args.n_real} real NOISE graphs from pool ...")
        generate_real_noise_graphs(
            noise_pool_dir=args.noise_pool,
            inventory_glob=args.inventory,
            out_dir=args.dst,
            n_events=args.n_real,
            T=args.T,
            dt=args.dt,
            seed=args.seed + 1,
        )
    else:
        print(f"  [dry-run] would generate {args.n_real} real NOISE graphs")

    # ── validation set ────────────────────────────────────────────────────────
    if not args.skip_val:
        print(f"\n[v4] Preparing val set: {args.val_dst}")
        if not args.dry_run:
            os.makedirs(args.val_dst, exist_ok=True)
            src_cfg_val = os.path.join(args.val_src, "gen_config.json")
            dst_cfg_val = os.path.join(args.val_dst, "gen_config.json")
            if os.path.exists(src_cfg_val) and not os.path.exists(dst_cfg_val):
                shutil.copy2(src_cfg_val, dst_cfg_val)

        n_linked_val = _symlink_events(args.val_src, args.val_dst, args.dry_run)
        cat_ok_val   = _copy_catalog(args.val_src, args.val_dst, args.dry_run)
        print(f"  {n_linked_val} event .npz symlinked from {args.val_src}")
        print(f"  catalog copied: {cat_ok_val}")

        if not args.dry_run:
            print(f"\n[v4] Generating {args.n_real_val} real NOISE graphs (val) ...")
            generate_real_noise_graphs(
                noise_pool_dir=args.noise_pool,
                inventory_glob=args.inventory,
                out_dir=args.val_dst,
                n_events=args.n_real_val,
                T=args.T,
                dt=args.dt,
                seed=args.seed + 101,
            )
        else:
            print(f"  [dry-run] would generate {args.n_real_val} real NOISE graphs (val)")

    print("\n[v4] Done.")
    if not args.dry_run:
        # Final count
        n_npz = len(glob.glob(os.path.join(args.dst, "event_*.npz")))
        with open(os.path.join(args.dst, "catalog.jsonl")) as f:
            n_cat = sum(1 for l in f if l.strip())
        print(f"  {args.dst}: {n_npz} .npz files  {n_cat} catalog entries")


if __name__ == "__main__":
    main()
