#!/usr/bin/env python3
"""One-command dataset build: noise pool + synthetic events + NOISE graphs.

This unifies the three data-generation stages that previously had to be run
by hand, in order, with manually kept-consistent parameters:

  1. extract_noise            — build a real-noise pool from an SDS archive
  2. generate_dataset         — synthetic events (real-geometry mode)
  3. generate_real_noise_graphs — NOISE-class graphs from that pool

into a single config-driven pipeline (configs/build_dataset.yaml).  The
individual scripts (extract_noise.py, generate_dataset.py, generate_noise.py)
still exist for running one stage in isolation.

Why a single step helps
-----------------------
The stages share acquisition parameters — inventory, sampling rate, window
length, bandpass, station geometry — and EVENT vs. NOISE is only learnable
from the *waveform* when those match across stages.  Running them separately
makes it easy to drift (a different window length, sampling rate, or station
set on the NOISE side than on the EVENT side), which the network then latches
onto as a shortcut.  Here the shared parameters live in one place, and the
NOISE step's window length / sampling interval are read back from the events
that were actually generated, so they cannot disagree.

Usage
-----
    # Full build from a config:
    python scripts/build_dataset.py --config configs/build_dataset.yaml

    # Reuse an existing noise pool, only (re)build events + noise graphs:
    python scripts/build_dataset.py --config configs/build_dataset.yaml \\
        --skip-extract

    # See what would run, without importing pyrocko/obspy or writing anything:
    python scripts/build_dataset.py --config configs/build_dataset.yaml --dry-run
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _infer_T_dt(dataset_dir: str):
    """Read (T, dt) from the first non-noise event .npz already in a dataset
    dir, so the NOISE step matches the events exactly.  Returns None if no
    event file is present yet."""
    import numpy as np
    for p in sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz"))):
        base = os.path.basename(p)
        if "noise" in base:
            continue
        z = np.load(p, allow_pickle=True)
        return int(z["data"].shape[1]), float(z["dt"])
    return None


def _build_split(out_dir, n_events, n_noise, seed, shared, syn, noi,
                 do_events, do_noise, dry):
    """Generate events then NOISE graphs into one dataset directory."""
    print(f"\n[build] dataset -> {out_dir}  (events={n_events if do_events else 0}, "
          f"noise={n_noise if do_noise else 0}, seed={seed})")
    if not dry:
        os.makedirs(out_dir, exist_ok=True)

    # ---- events -----------------------------------------------------------
    if do_events:
        if not syn["store_id"]:
            msg = ("synthesis.store_id is required to generate events "
                   "(or disable the generate_events step).")
            if dry:
                print(f"[build] WOULD FAIL: {msg}")
                do_events = False
            else:
                raise SystemExit(msg)
    if do_events:
        print(f"[build] events: {n_events} synthetic events "
              f"(real-geometry={'on' if shared['inventory'] else 'OFF'})")
        if not dry:
            from grapheq.data.synthesis import GenConfig, generate_dataset
            cfg = GenConfig()
            cfg.lat0 = shared["lat0"]
            cfg.lon0 = shared["lon0"]
            cfg.window_s = shared["window_s"]
            cfg.bandpass = tuple(shared["bandpass"]) if shared["bandpass"] else None
            cfg.quantity = syn["quantity"]
            cfg.real_noise_prob = syn["real_noise_prob"]
            cfg.correlated_noise_prob = syn["correlated_noise_prob"]
            cfg.station_subset = tuple(syn["station_subset"])
            # Real geometry + real-noise backgrounds both come from the pool.
            if shared["inventory"]:
                cfg.inventory_glob = shared["inventory"]
                cfg.noise_pool_dir = shared["noise_pool_dir"]
            if shared["noise_pool_dir"] and os.path.isdir(shared["noise_pool_dir"]):
                cfg.real_noise_dir = shared["noise_pool_dir"]
            generate_dataset(
                cfg=cfg,
                store_id=syn["store_id"],
                store_superdir=syn["store_superdir"],
                n_events=n_events,
                out_dir=out_dir,
                seed=seed,
                download_store=syn["download_store"],
                download_site=syn["download_site"],
                stf_family=syn["stf_family"],
            )

    # ---- NOISE graphs -----------------------------------------------------
    if do_noise:
        missing = [n for n, v in [("pipeline.inventory", shared["inventory"]),
                                  ("pipeline.noise_pool_dir", shared["noise_pool_dir"])]
                   if not v]
        if missing:
            msg = ("NOISE-graph generation needs: " + ", ".join(missing) +
                   " (or disable the generate_noise step).")
            if dry:
                print(f"[build] WOULD FAIL: {msg}")
                do_noise = False
            else:
                raise SystemExit(msg)
    if do_noise:
        # Match the events that were actually generated; fall back to the
        # shared sampling parameters when there are no events yet.
        T = int(round(shared["window_s"] * shared["target_sps"]))
        dt = 1.0 / shared["target_sps"]
        inferred = None if dry else _infer_T_dt(out_dir)
        if inferred is not None:
            T, dt = inferred
            print(f"[build] noise: matching events (T={T}, dt={dt:g}s)")
        else:
            print(f"[build] noise: using shared params (T={T}, dt={dt:g}s)")
        print(f"[build] noise: {n_noise} NOISE graphs from {shared['noise_pool_dir']}")
        if not dry:
            from grapheq.data.noise import generate_real_noise_graphs
            generate_real_noise_graphs(
                noise_pool_dir=shared["noise_pool_dir"],
                inventory_glob=shared["inventory"],
                out_dir=out_dir,
                n_events=n_noise,
                T=T,
                dt=dt,
                n_stations_range=tuple(noi["n_stations"]),
                correlated_frac=noi["correlated_frac"],
                seed=seed + 1,
            )

    if not dry:
        n_npz = len(glob.glob(os.path.join(out_dir, "event_*.npz")))
        cat = os.path.join(out_dir, "catalog.jsonl")
        n_cat = sum(1 for l in open(cat) if l.strip()) if os.path.exists(cat) else 0
        print(f"[build] {out_dir}: {n_npz} .npz files, {n_cat} catalog entries")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="Build a complete GraphEQ dataset (noise pool + events + "
                    "NOISE graphs) in one step.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config (see configs/build_dataset.yaml).")
    g = p.add_argument_group("overrides")
    g.add_argument("--out",            default=None, help="Train dataset dir.")
    g.add_argument("--seed",           type=int, default=None)
    g.add_argument("--inventory",      default=None)
    g.add_argument("--noise-pool-dir", default=None)
    g.add_argument("--store-id",       default=None)
    g.add_argument("--sds-root",       default=None)
    g.add_argument("--start",          default=None)
    g.add_argument("--end",            default=None)
    g.add_argument("--n-events",       type=int, default=None)
    g.add_argument("--n-noise",        type=int, default=None)
    g.add_argument("--skip-extract",   action="store_true",
                   help="Skip the noise-pool extraction stage.")
    g.add_argument("--skip-events",    action="store_true",
                   help="Skip the synthetic-event generation stage.")
    g.add_argument("--skip-noise",     action="store_true",
                   help="Skip the NOISE-graph generation stage.")
    g.add_argument("--dry-run",        action="store_true",
                   help="Print the plan without importing heavy deps or writing.")
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "build_dataset.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    pl = cfg.get("pipeline", {})
    extraction = cfg.get("extraction", {})
    synthesis = cfg.get("synthesis", {})
    noise_gen = cfg.get("noise_generation", {})

    # ---- shared parameters (single source of truth) -----------------------
    shared = {
        "out_dir":        get(pl, "out_dir", override=args.out, default="./dataset"),
        "seed":           get(pl, "seed", override=args.seed, default=0),
        "inventory":      get(pl, "inventory", override=args.inventory, default=None),
        "noise_pool_dir": get(pl, "noise_pool_dir", override=args.noise_pool_dir,
                              default="./noise_pool"),
        "target_sps":     get(pl, "target_sps", default=40.0),
        "window_s":       get(pl, "window_s", default=90.0),
        "bandpass":       get(pl, "bandpass", default=[0.2, 20.0]),
        "lat0":           get(pl, "lat0", default=50.40),
        "lon0":           get(pl, "lon0", default=7.27),
    }

    # ---- which stages run -------------------------------------------------
    steps = pl.get("steps", {}) or {}
    do_extract = get(steps, "extract_noise", default=True) and not args.skip_extract
    do_events = get(steps, "generate_events", default=True) and not args.skip_events
    do_noise = get(steps, "generate_noise", default=True) and not args.skip_noise

    # ---- resolve stage params (inheriting shared where unset) -------------
    syn = {
        "store_id":       get(synthesis, "store_id", override=args.store_id, default=None),
        "store_superdir": get(synthesis, "store_superdir", default="./gf_stores"),
        "download_store": get(synthesis, "download_store", default=False),
        "download_site":  get(synthesis, "download_site", default="pyrocko"),
        "n_events":       get(synthesis, "n_events", override=args.n_events, default=5000),
        "quantity":       get(synthesis, "quantity", default="velocity"),
        "real_noise_prob":       get(synthesis, "real_noise_prob", default=1.0),
        "correlated_noise_prob": get(synthesis, "correlated_noise_prob", default=0.5),
        "station_subset": get(synthesis, "station_subset", default=[5, 15]),
        "stf_family":     get(synthesis, "stf_family", default=None),
    }
    noi = {
        "n_events":        get(noise_gen, "n_events", override=args.n_noise, default=2000),
        "n_stations":      get(noise_gen, "n_stations", default=[5, 15]),
        "correlated_frac": get(noise_gen, "correlated_frac", default=0.5),
    }

    dry = args.dry_run
    print(f"[build] config: {cfg_path}")
    print(f"[build] stages: extract={do_extract} events={do_events} noise={do_noise}"
          f"{'   (DRY RUN)' if dry else ''}")

    # ---- Stage 1: noise pool ---------------------------------------------
    if do_extract:
        sds_root = get(extraction, "sds_root", override=args.sds_root, default=None)
        start = get(extraction, "start", override=args.start, default=None)
        end = get(extraction, "end", override=args.end, default=None)
        missing = [n for n, v in [("extraction.sds_root", sds_root),
                                  ("extraction.start", start),
                                  ("extraction.end", end),
                                  ("pipeline.inventory", shared["inventory"])]
                   if not v]
        if missing:
            msg = ("noise extraction needs: " + ", ".join(missing) +
                   " — set them, or skip this stage with --skip-extract if the "
                   "pool already exists.")
            if dry:
                print(f"[build] WOULD FAIL: {msg}")
                do_extract = False
            else:
                raise SystemExit(msg)
    if do_extract:
        ex_window = get(extraction, "window_s", default=120.0)
        if ex_window < shared["window_s"]:
            print(f"[build] WARNING: extraction.window_s ({ex_window}s) < "
                  f"pipeline.window_s ({shared['window_s']}s); noise snippets "
                  "may be too short to crop full event windows.")
        print(f"\n[build] extracting noise pool -> {shared['noise_pool_dir']}")
        if not dry:
            from grapheq.data.noise import extract_noise
            extract_noise(
                sds_root=sds_root,
                inventory_glob=shared["inventory"],
                out_dir=shared["noise_pool_dir"],
                target_sps=shared["target_sps"],
                bandpass=tuple(shared["bandpass"]),
                start=start,
                end=end,
                window_s=ex_window,
                quiet_hour=get(extraction, "quiet_hour", default=3),
                max_per_station=get(extraction, "max_per_station", default=50),
                channel_priority=get(extraction, "channel_priority",
                                     default="HH,BH,EH,SH,HN,DP,DH"),
                catalog_specs=get(extraction, "catalogs", default=[]) or [],
                output_unit=get(extraction, "output_unit", default="VEL"),
                num_workers=get(extraction, "num_workers", default=0),
            )

    # ---- Stage 2+3: train split ------------------------------------------
    _build_split(shared["out_dir"], syn["n_events"], noi["n_events"],
                 shared["seed"], shared, syn, noi, do_events, do_noise, dry)

    # ---- optional validation split ---------------------------------------
    val = pl.get("val", {}) or {}
    val_out = get(val, "out_dir", default=None)
    if val_out:
        _build_split(val_out,
                     get(val, "n_events", default=500),
                     get(val, "n_noise", default=500),
                     shared["seed"] + 1000, shared, syn, noi,
                     do_events, do_noise, dry)

    print("\n[build] done." + ("  (dry run — nothing written)" if dry else ""))


if __name__ == "__main__":
    main()
