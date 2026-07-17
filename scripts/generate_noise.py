#!/usr/bin/env python3
"""CLI: generate NOISE-class graphs (negative class) from real station noise.

Primary usage (config-driven):
    python scripts/generate_noise.py --config configs/generate_noise.yaml

Overrides:
    python scripts/generate_noise.py --config configs/generate_noise.yaml \\
        --n-events 1000

Requires a real-noise pool built with scripts/extract_noise.py first.  Pure
synthetic (1/f) noise graphs are deliberately not supported here: their
spectrum is unfiltered while every other trace in the dataset (event
signal and its real-noise background alike) is bandpassed, which lets the
network separate NOISE from events on that mismatch alone instead of
learning genuine signal detection.

A configurable fraction of graphs (--correlated-frac) is built from a
synchronised real-world timestamp bucket across stations instead of fully
independent per-station draws, so the negative class also contains
genuinely correlated ambient noise (microseism, wind, cultural transients)
— otherwise a GNN can separate NOISE from events on "any inter-station
correlation at all" instead of learning source-consistent moveout. Match
this against synthesis.correlated_noise_prob in configs/generate_dataset.yaml,
which applies the same synchronised sampling to event backgrounds.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get
from grapheq.data.noise import generate_real_noise_graphs


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Real-noise NOISE-class graph generator (GNN negative class).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/generate_noise.yaml).")

    g = p.add_argument_group("overrides")
    g.add_argument("--real-noise-pool", default=None,
                   help="Path to a real noise pool dir (see scripts/extract_noise.py).")
    g.add_argument("--inventory",   default=None,
                   help="StationXML glob — used to get station coordinates.")
    g.add_argument("--out-dir",     default=None,
                   help="Target dataset directory (catalog.jsonl is appended to).")
    g.add_argument("--n-events",    type=int, default=None)
    g.add_argument("--T",           type=int, default=None,
                   help="Window length in samples (match the training dataset).")
    g.add_argument("--dt",          type=float, default=None,
                   help="Sampling interval in seconds (match the training dataset).")
    g.add_argument("--n-stations-min", type=int, default=None)
    g.add_argument("--n-stations-max", type=int, default=None)
    g.add_argument("--correlated-frac", type=float, default=None,
                   help="Fraction of graphs built from a synchronised "
                        "(naturally correlated) multi-station timestamp "
                        "bucket instead of independent per-station draws.")
    g.add_argument("--seed",        type=int, default=None)
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "generate_noise.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    n = cfg.get("noise_generation", {})

    def o(key, override, default):
        return get(n, key, override=override, default=default)

    real_noise_pool = o("real_noise_pool", args.real_noise_pool, None)
    inventory       = o("inventory",       args.inventory,       None)
    out_dir         = o("out_dir",         args.out_dir,         None)
    n_events        = o("n_events",        args.n_events,        200)
    T               = o("T",               args.T,               None)
    dt              = o("dt",              args.dt,              None)
    n_sta_min       = o("n_stations_min",  args.n_stations_min,  5)
    n_sta_max       = o("n_stations_max",  args.n_stations_max,  15)
    correlated_frac = o("correlated_frac", args.correlated_frac, 0.5)
    seed            = o("seed",            args.seed,            0)

    for label, val in [("real_noise_pool", real_noise_pool),
                       ("inventory", inventory), ("out_dir", out_dir),
                       ("T", T), ("dt", dt)]:
        if val is None:
            p.error(f"{label} is required — set noise_generation.{label} in "
                    f"config or pass --{label.replace('_', '-')} "
                    f"(T/dt must match the training dataset, e.g. T=3600 dt=0.025).")

    generate_real_noise_graphs(
        noise_pool_dir=real_noise_pool,
        inventory_glob=inventory,
        out_dir=out_dir,
        n_events=n_events,
        T=T,
        dt=dt,
        n_stations_range=(n_sta_min, n_sta_max),
        correlated_frac=correlated_frac,
        seed=seed,
    )


if __name__ == "__main__":
    main()
