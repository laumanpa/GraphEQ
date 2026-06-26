#!/usr/bin/env python3
"""CLI: generate pure-noise graphs (negative class) and append to a dataset.

Primary usage (config-driven):
    python scripts/generate_noise.py --config configs/generate_noise.yaml

Overrides:
    python scripts/generate_noise.py --config configs/generate_noise.yaml \\
        --n-events 1000
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get
from grapheq.data.noise import generate_noise_dataset, generate_real_noise_graphs


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Pure-noise graph generator (GNN negative class).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/generate_noise.yaml).")

    g = p.add_argument_group("overrides")
    g.add_argument("--dataset-dir", default=None,
                   help="Existing dataset to match geometry from (required for synthetic mode).")
    g.add_argument("--n-events",    type=int, default=None)
    g.add_argument("--seed",        type=int, default=None)
    g.add_argument("--out-dir",     default=None,
                   help="Target directory (default: same as dataset-dir).")
    g.add_argument("--real-noise-pool", default=None,
                   help="Path to real noise pool dir (enables real-noise graph generation).")
    g.add_argument("--inventory",   default=None,
                   help="StationXML glob — required with --real-noise-pool.")
    g.add_argument("--T",           type=int, default=None,
                   help="Window length in samples (required with --real-noise-pool).")
    g.add_argument("--dt",          type=float, default=None,
                   help="Sampling interval in seconds (required with --real-noise-pool).")
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "generate_noise.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    n = cfg.get("noise_generation", {})

    def o(key, override, default):
        return get(n, key, override=override, default=default)

    dataset_dir     = o("dataset_dir",     args.dataset_dir,     None)
    n_events        = o("n_events",        args.n_events,        200)
    seed            = o("seed",            args.seed,            0)
    out_dir         = o("out_dir",         args.out_dir,         None)
    real_noise_pool = o("real_noise_pool", args.real_noise_pool, None)
    inventory       = o("inventory",       args.inventory,       None)
    T               = o("T",               args.T,               None)
    dt              = o("dt",              args.dt,              None)

    if real_noise_pool:
        if not inventory:
            p.error("--inventory required with --real-noise-pool")
        if not out_dir:
            p.error("--out-dir required with --real-noise-pool")
        if T is None or dt is None:
            p.error("--T and --dt required with --real-noise-pool  "
                    "(match the training dataset, e.g. T=3600 dt=0.025)")
        generate_real_noise_graphs(
            noise_pool_dir=real_noise_pool,
            inventory_glob=inventory,
            out_dir=out_dir,
            n_events=n_events,
            T=T,
            dt=dt,
            seed=seed,
        )
    else:
        if dataset_dir is None:
            p.error("dataset_dir is required — set noise_generation.dataset_dir in config "
                    "or pass --dataset-dir.")
        generate_noise_dataset(
            dataset_dir=dataset_dir,
            n_events=n_events,
            seed=seed,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()
