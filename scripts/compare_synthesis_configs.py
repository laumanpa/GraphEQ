#!/usr/bin/env python3
"""CLI: preview several synthesis parameter configurations side by side.

Generates a handful of events for each named GenConfig variant (e.g. weak vs.
strong coda, with/without site response, low vs. high SNR) using the same
Pyrocko GF store, and plots their waveforms in one grid so the configs can be
compared visually before committing to settings for a full dataset run.

This calls `generate_event()` directly (in-memory) rather than
`generate_dataset()` — nothing is written to disk except the output figure.

Usage::

    python scripts/compare_synthesis_configs.py \\
        --config configs/generate_dataset.yaml --out ./synthesis_preview.png

    python scripts/compare_synthesis_configs.py \\
        --store-id eifel_hao --store-superdir /home/plaumann/MT_Moersdorf/gf_stores \\
        --event-class DLF --n-events-per-config 3
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from grapheq._config import load, get
from grapheq.data.synthesis import GenConfig, generate_event, _RNG

# ---------------------------------------------------------------------------
# Parameter variants to compare. Each entry overrides a few GenConfig fields
# on top of the (shared) baseline. Edit this list to test other settings.
# ---------------------------------------------------------------------------
VARIANTS: list[tuple[str, dict]] = [
    ("baseline",              {}),
    ("no_nuisance (clean GF)", {"apply_stochastic_coda": False,
                                "apply_site_response": False,
                                "apply_q_randomization": False}),
    ("weak_coda",             {"coda_g0_range": (0.05, 0.15)}),
    ("strong_coda",           {"coda_g0_range": (0.40, 0.70),
                                "coda_qc_range": (150.0, 400.0)}),
    ("weak_site_response",    {"site_peak_gain_db_range": (0.0, 2.0)}),
    ("strong_site_response",  {"site_peak_gain_db_range": (10.0, 20.0),
                                "site_n_peaks_range": (2, 4)}),
    ("low_snr",               {"snr_db_range": (-5.0, 3.0)}),
    ("high_snr",              {"snr_db_range": (15.0, 30.0)}),
    ("strong_q_attenuation",  {"t_star_range": (0.15, 0.30)}),
]


def build_configs(base: GenConfig, event_class: str | None) -> list[tuple[str, GenConfig]]:
    out = []
    for name, overrides in VARIANTS:
        cfg = copy.deepcopy(base)
        if event_class is not None:
            cfg.class_weights = {event_class: 1.0}
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise ValueError(f"variant {name!r}: GenConfig has no field {key!r}")
            setattr(cfg, key, value)
        out.append((name, cfg))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Preview waveforms for several synthesis parameter configs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/generate_dataset.yaml) "
                        "for store-id/store-superdir/lat0/lon0/real-noise defaults.")
    p.add_argument("--store-id", default=None)
    p.add_argument("--store-superdir", default=None)
    p.add_argument("--lat0", type=float, default=None)
    p.add_argument("--lon0", type=float, default=None)
    p.add_argument("--real-noise-dir", default=None)
    p.add_argument("--event-class", default="DLF", choices=["VT", "LF", "DLF", "HYBRID", "any"],
                   help="Force every variant to draw this event class for a fair "
                        "comparison ('any' keeps the default class mix).")
    p.add_argument("--n-events-per-config", type=int, default=2,
                   help="Waveform columns per variant. Column 0 is generated "
                        "from the same RNG seed across all variants.")
    p.add_argument("--n-stations-shown", type=int, default=4,
                   help="Max number of stations' Z components plotted per panel.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="./synthesis_config_preview.png")
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "generate_dataset.yaml")
    file_cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    s = file_cfg.get("synthesis", {})

    store_id = get(s, "store_id", override=args.store_id, default=None)
    store_superdir = get(s, "store_superdir", override=args.store_superdir, default="./gf_stores")
    lat0 = get(s, "lat0", override=args.lat0, default=None)
    lon0 = get(s, "lon0", override=args.lon0, default=None)
    real_noise_dir = get(s, "real_noise_dir", override=args.real_noise_dir, default=None)

    if store_id is None:
        p.error("store_id is required — set synthesis.store_id in --config or pass --store-id.")

    from pyrocko import gf, trace
    from pyrocko import moment_tensor as pmt
    from pyrocko import orthodrome as od
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from grapheq.data.noise import RealNoisePool

    print(f"[info] loading GF store {store_id!r} from {store_superdir!r} ...")
    engine = gf.LocalEngine(store_superdirs=[store_superdir])
    store = engine.get_store(store_id)

    base = GenConfig()
    if lat0 is not None:
        base.lat0 = lat0
    if lon0 is not None:
        base.lon0 = lon0
    base.real_noise_dir = real_noise_dir
    noise_pool = RealNoisePool(real_noise_dir) if real_noise_dir else None

    event_class = None if args.event_class == "any" else args.event_class
    configs = build_configs(base, event_class)

    n_rows, n_cols = len(configs), args.n_events_per_config
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 2.1 * n_rows),
                              squeeze=False)

    print(f"{'variant':<24} {'event':<6} {'class':<6} {'mag':>5} {'snr_db':>7} "
          f"{'coda_g0':>8} {'coda_qc':>8} {'t_star':>7}")

    for row, (name, cfg) in enumerate(configs):
        rng = _RNG(np.random.default_rng(args.seed))
        for col in range(n_cols):
            ax = axes[row][col]
            eid = f"{row:02d}_{col:02d}"
            try:
                res = generate_event(gf, pmt, od, trace, engine, store, store_id,
                                     cfg, rng, eid, noise_pool=noise_pool)
            except Exception as exc:
                ax.text(0.5, 0.5, f"failed:\n{exc}", ha="center", va="center",
                        fontsize=7, transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                print(f"[warn] {name} event {col}: {exc}")
                continue
            if res is None:
                ax.text(0.5, 0.5, "no traces", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue

            data, chan_codes, sta_meta, dt, label = res
            t = np.arange(data.shape[1]) * dt
            z_idx = [i for i, c in enumerate(chan_codes)
                     if c.split(".")[-1] == "Z"][:args.n_stations_shown]
            for i, zi in enumerate(z_idx):
                tr = data[zi]
                tr_n = tr / (np.max(np.abs(tr)) + 1e-10)
                ax.plot(t, tr_n + i * 2.2, lw=0.7, alpha=0.85)
            onset_t = label["onset_frac"] * t[-1]
            ax.axvline(onset_t, color="black", lw=1.2, ls="--", alpha=0.6)
            ax.set_yticks([])
            ax.set_xlim(t[0], t[-1])
            ax.set_title(f"{label['event_class']} M{label['magnitude']:.1f} "
                         f"SNR{label['snr_db']:.0f}dB", fontsize=8)
            if col == 0:
                ax.set_ylabel(name, fontsize=8, fontweight="bold")
            if row == n_rows - 1:
                ax.set_xlabel("Time [s]", fontsize=8)

            print(f"{name:<24} {col:<6} {label['event_class']:<6} "
                  f"{label['magnitude']:>5.2f} {label['snr_db']:>7.1f} "
                  f"{label['coda_g0']:>8.2f} {label['coda_qc']:>8.0f} "
                  f"{label['t_star_s']:>7.3f}")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.suptitle(f"Synthesis parameter comparison — store={store_id}, "
                 f"class={args.event_class}, seed={args.seed}",
                 fontsize=11, fontweight="bold")
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"[done] saved {args.out}")


if __name__ == "__main__":
    main()
