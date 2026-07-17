#!/usr/bin/env python3
"""CLI: generate a synthetic VT/LF/DLF waveform dataset via Pyrocko GF.

Primary usage (config-driven):
    python scripts/generate_dataset.py --config configs/generate_dataset.yaml

Overrides:
    python scripts/generate_dataset.py --config configs/generate_dataset.yaml \\
        --n-events 1000 --out ./dataset_v2
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get
from grapheq.data.synthesis import GenConfig, generate_dataset


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Domain-randomised DLF/LF/VT waveform generator (Pyrocko GF).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/generate_dataset.yaml).")

    g = p.add_argument_group("overrides")
    g.add_argument("--store-id",        default=None,
                   help="Fomosto store ID (required if not in config).")
    g.add_argument("--store-superdir",  default=None)
    g.add_argument("--n-events",        type=int,   default=None)
    g.add_argument("--out",             default=None)
    g.add_argument("--seed",            type=int,   default=None)
    g.add_argument("--download-store",  action="store_true", default=None)
    g.add_argument("--download-site",   default=None)
    g.add_argument("--lat0",            type=float, default=None)
    g.add_argument("--lon0",            type=float, default=None)
    g.add_argument("--quantity",        choices=["velocity", "displacement"],
                   default=None)
    g.add_argument("--window-s",        type=float, default=None)
    g.add_argument("--real-noise-dir",  default=None)
    g.add_argument("--real-noise-prob", type=float, default=None)
    g.add_argument("--correlated-noise-prob", type=float, default=None,
                   help="Of the events using real noise, the fraction drawn "
                        "as one synchronised multi-station snapshot instead "
                        "of independent per-trace draws (see GenConfig."
                        "correlated_noise_prob). Match against "
                        "generate_noise.py's --correlated-frac.")
    g.add_argument("--stf-family",      default=None,
                   help="Force this registered STF family (e.g. 'brune_spectral') "
                        "for every event of every class, instead of each class's "
                        "own DEFAULT_STF_MIX. See grapheq.data.stf for names.")
    g.add_argument("--inventory",       default=None,
                   help="StationXML glob — enables real-geometry mode so event "
                        "and NOISE graphs share one station-geometry distribution "
                        "(prevents the EVENT/NOISE geometry leak).")
    g.add_argument("--noise-pool-dir",  default=None,
                   help="Restrict event stations to those present in this pool.")
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "generate_dataset.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    s = cfg.get("synthesis", {})

    def o(key, override, default):
        return get(s, key, override=override, default=default)

    store_id       = o("store_id",       args.store_id,       None)
    store_superdir = o("store_superdir", args.store_superdir, "./gf_stores")
    n_events       = o("n_events",       args.n_events,       200)
    out            = o("out",            args.out,            "./dataset")
    seed           = o("seed",           args.seed,           0)
    download_store = o("download_store", args.download_store, False)
    download_site  = o("download_site",  args.download_site,  "pyrocko")
    lat0           = o("lat0",           args.lat0,           None)
    lon0           = o("lon0",           args.lon0,           None)
    quantity       = o("quantity",       args.quantity,       None)
    window_s       = o("window_s",       args.window_s,       None)
    real_noise_dir = o("real_noise_dir", args.real_noise_dir, None)
    real_noise_prob = o("real_noise_prob", args.real_noise_prob, 1.0)
    inventory_glob = o("inventory_glob", args.inventory, None)
    noise_pool_dir = o("noise_pool_dir", args.noise_pool_dir, None)
    station_subset = o("station_subset", None, None)
    correlated_noise_prob = o("correlated_noise_prob",
                              args.correlated_noise_prob, 0.5)
    stf_family     = o("stf_family",      args.stf_family,     None)

    if store_id is None:
        p.error("store_id is required — set synthesis.store_id in config "
                "or pass --store-id.")

    if stf_family is not None:
        from grapheq import registry as _reg
        from grapheq.data import stf as _stf  # noqa: F401  (registers all built-ins)
        available = _reg.list_names("stf")
        if stf_family not in available:
            p.error(f"--stf-family {stf_family!r} not registered "
                    f"(available: {sorted(available)}).")

    cfg_obj = GenConfig()
    if lat0 is not None:       cfg_obj.lat0 = lat0
    if lon0 is not None:       cfg_obj.lon0 = lon0
    if quantity is not None:   cfg_obj.quantity = quantity
    if window_s is not None:   cfg_obj.window_s = window_s
    if real_noise_dir is not None: cfg_obj.real_noise_dir = real_noise_dir
    cfg_obj.real_noise_prob = real_noise_prob
    cfg_obj.correlated_noise_prob = correlated_noise_prob
    if inventory_glob is not None: cfg_obj.inventory_glob = inventory_glob
    if noise_pool_dir is not None: cfg_obj.noise_pool_dir = noise_pool_dir
    if station_subset is not None: cfg_obj.station_subset = tuple(station_subset)

    generate_dataset(
        cfg=cfg_obj,
        store_id=store_id,
        store_superdir=store_superdir,
        n_events=n_events,
        out_dir=out,
        seed=seed,
        download_store=download_store,
        download_site=download_site,
        stf_family=stf_family,
    )


if __name__ == "__main__":
    main()
