#!/usr/bin/env python3
"""CLI: real-data sliding-window detection on an SDS archive.

Primary usage (config-driven):

    python scripts/detect.py --config configs/detect.yaml

Overrides:

    python scripts/detect.py --config configs/detect.yaml \\
        --start 2018-01-13T04:00:00 --end 2018-01-13T05:30:00 \\
        --threshold 0.83

Output files in ``--out-dir``:

  detections.jsonl     one line per associated event (time/location/picks)
  detections.csv       same data, CSV format
  stacked_traces.npz   per-station stacked p(t)/offset/logvar (debug artefact)
  comparison.json      per-catalog recall + new candidates (if catalogs given)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get, resolve_device
from grapheq.inference import (
    load_model_for_inference, read_inventory_meta, detect_events,
    load_catalog, compare_to_catalogs, parse_time,
)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Real-data inference (SDS) with optional catalog comparison.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/detect.yaml).")

    g = p.add_argument_group("overrides")
    g.add_argument("--sds-root",        default=None,
                   help="Path to the SDS archive root.")
    g.add_argument("--inventory",       default=None,
                   help="Glob pattern for StationXML files.")
    g.add_argument("--ckpt",            default=None,
                   help="Trained checkpoint path.")
    g.add_argument("--start",           default=None,
                   help="Scan start time (ISO 8601).")
    g.add_argument("--end",             default=None,
                   help="Scan end time (ISO 8601).")
    g.add_argument("--target-sps",      type=float, default=None,
                   help="Resampling rate (must match training).")
    g.add_argument("--step-s",          type=float, default=None,
                   help="Sliding-window step in seconds.")
    g.add_argument("--threshold",       type=float, default=None,
                   help="Detection threshold (from evaluate.py metrics.json).")
    g.add_argument("--knn-k",           type=int,   default=None,
                   help="Keep the k strongest stations per window.")
    g.add_argument("--batch-windows",   type=int,   default=None,
                   help="Number of windows per model forward pass.")
    g.add_argument("--b-lo-frac",       type=float, default=None,
                   help="Lower trained-region fraction of the window.")
    g.add_argument("--b-hi-frac",       type=float, default=None,
                   help="Upper trained-region fraction of the window.")
    g.add_argument("--min-sep-s",       type=float, default=None,
                   help="Minimum separation between two picks at one station.")
    g.add_argument("--pick-height",     type=float, default=None,
                   help="Peak-detection height threshold on the stacked trace.")
    g.add_argument("--pick-sigma-scale", type=float, default=None,
                   help="Post-hoc multiplier on pick sigma (fit with "
                        "evaluate.metrics.fit_sigma_scale on a labelled "
                        "validation set if pick_reliability shows the raw "
                        "sigma is overconfident).")
    g.add_argument("--assoc-vp-kms",    type=float, default=None,
                   help="Constant P velocity used for moveout association.")
    g.add_argument("--assoc-sigma-mult", type=float, default=None,
                   help="Residual tolerance in multiples of pick sigma.")
    g.add_argument("--assoc-min-stations", type=int, default=None,
                   help="Minimum stations to accept an associated event.")
    g.add_argument("--classify-physics", action="store_true", default=None,
                   help="Attach class_probs/mdn_class_probs/source_physics/"
                        "stf_params to each event (requires a checkpoint "
                        "with those heads, see configs/default.yaml).")
    g.add_argument("--physics-onset-frac", type=float, default=None,
                   help="Where in the built window the event sits for "
                        "--classify-physics (must be inside the trained "
                        "onset_frac_range).")
    g.add_argument("--physics-mdn-samples", type=int, default=None,
                   help="Monte-Carlo samples for the MDN class posterior.")
    g.add_argument("--bandpass",        nargs=2, type=float, default=None,
                   metavar=("LO", "HI"),
                   help="Bandpass corners in Hz.")
    g.add_argument("--output-unit",     default=None,
                   choices=["VEL", "DISP", "ACC"],
                   help="Response-removal target unit.")
    g.add_argument("--no-remove-response", action="store_true", default=None)
    g.add_argument("--zerophase-filter",   action="store_true", default=None)
    g.add_argument("--catalog",         action="append", default=None,
                   help="Catalog to compare against: name:path[:timecol]. "
                        "May be given multiple times.")
    g.add_argument("--match-tol-s",     type=float, default=None,
                   help="Matching tolerance for detection <-> catalog (s).")
    g.add_argument("--out-dir",         default=None)
    g.add_argument("--device",          default=None)
    args = p.parse_args(argv)

    # ------------------------------------------------------------------
    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "detect.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}

    def o(section, key, override, default):
        return get(cfg, section, key, override=override, default=default)

    sds_root      = o("inference", "sds_root",       args.sds_root,       None)
    inventory     = o("inference", "inventory",      args.inventory,      None)
    ckpt          = o("inference", "ckpt",           args.ckpt,           None)
    start         = o("inference", "start",          args.start,          None)
    end           = o("inference", "end",            args.end,            None)
    target_sps    = o("inference", "target_sps",     args.target_sps,     40.0)
    step_s        = o("inference", "step_s",         args.step_s,         15.0)
    threshold     = o("inference", "threshold",      args.threshold,      0.5)
    knn_k         = o("inference", "knn_k",          args.knn_k,          10)
    batch_windows = o("inference", "batch_windows",  args.batch_windows,  32)
    b_lo_frac     = o("inference", "b_lo_frac",      args.b_lo_frac,      0.10)
    b_hi_frac     = o("inference", "b_hi_frac",      args.b_hi_frac,      0.80)
    min_sep_s     = o("inference", "min_sep_s",      args.min_sep_s,      2.0)
    pick_height   = o("inference", "pick_height",    args.pick_height,    0.5)
    pick_sigma_scale = o("inference", "pick_sigma_scale",
                         args.pick_sigma_scale, 1.0)
    assoc_vp_kms  = o("inference", "assoc_vp_kms",   args.assoc_vp_kms,   6.0)
    assoc_sigma_mult = o("inference", "assoc_sigma_mult",
                        args.assoc_sigma_mult, 2.0)
    assoc_min_stations = o("inference", "assoc_min_stations",
                          args.assoc_min_stations, 3)
    classify_physics = o("inference", "classify_physics",
                         args.classify_physics, False)
    physics_onset_frac = o("inference", "physics_onset_frac",
                           args.physics_onset_frac, 0.30)
    physics_mdn_samples = o("inference", "physics_mdn_samples",
                            args.physics_mdn_samples, 4000)
    bandpass      = o("inference", "bandpass",       args.bandpass,       [0.2, 20.0])
    output_unit   = o("inference", "output_unit",    args.output_unit,    "VEL")
    no_resp       = o("inference", "no_remove_response",
                       args.no_remove_response, False)
    zerophase     = o("inference", "zerophase_filter",
                       args.zerophase_filter, False)
    catalogs_spec = o("inference", "catalogs",       args.catalog,        [])
    match_tol     = o("inference", "match_tol_s",    args.match_tol_s,    10.0)
    out_dir       = o("inference", "out_dir",        args.out_dir,        "./realdata_eval")
    device        = resolve_device(get(cfg, "device", override=args.device,
                                       default="auto"))

    # Validate required fields
    for name, val in [("sds_root", sds_root), ("inventory", inventory),
                      ("ckpt", ckpt), ("start", start), ("end", end)]:
        if val is None:
            p.error(f"{name} is required (set inference.{name} in the config "
                    f"or pass --{name.replace('_', '-')}).")

    os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load model + reconstruct graph schema from checkpoint
    # ------------------------------------------------------------------
    print(f"[load] {ckpt}")
    model, T, _classes, edge_features, node_normalizer = \
        load_model_for_inference(ckpt, device)
    print(f"[load] T={T}  edge_features={edge_features}  "
          f"node_normalizer={node_normalizer}")
    print(f"[load] device={device}  use_mag={getattr(model, 'use_mag', False)}")

    # ------------------------------------------------------------------
    # SDS + inventory
    # ------------------------------------------------------------------
    from obspy.clients.filesystem.sds import Client as SDSClient
    client = SDSClient(sds_root)
    inv, stations = read_inventory_meta(inventory, at_time=start)

    # ------------------------------------------------------------------
    # Scan + stack + associate (AP G: replaces window-clustering)
    # ------------------------------------------------------------------
    print(f"[run] T={T}, window={T / target_sps:.1f}s, step={step_s:.1f}s, "
          f"threshold={threshold}")
    events, stacked = detect_events(
        client, inv, stations, model, T, target_sps, tuple(bandpass),
        start, end, step_s, threshold, batch_windows, device,
        edge_features=edge_features, node_normalizer=node_normalizer,
        knn_k=knn_k, output_unit=output_unit,
        remove_response=not no_resp, zerophase=zerophase,
        b_lo_frac=b_lo_frac, b_hi_frac=b_hi_frac,
        min_sep_s=min_sep_s, pick_height=pick_height,
        sigma_scale=pick_sigma_scale,
        assoc_vp_kms=assoc_vp_kms, sigma_mult=assoc_sigma_mult,
        min_stations=assoc_min_stations,
        classify_physics=classify_physics, onset_frac=physics_onset_frac,
        n_mdn_samples=physics_mdn_samples,
    )
    print(f"[run] {len(events)} associated events")

    # ------------------------------------------------------------------
    # Save detections
    # ------------------------------------------------------------------
    from obspy import UTCDateTime
    jsonl_path = os.path.join(out_dir, "detections.jsonl")
    with open(jsonl_path, "w") as fh:
        for d in events:
            d_out = dict(d)
            d_out["time_iso"] = str(UTCDateTime(d["time"]))
            fh.write(json.dumps(d_out) + "\n")
    print(f"[save] {jsonl_path}")

    csv_path = os.path.join(out_dir, "detections.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_iso", "time_epoch", "lat", "lon", "depth_km",
                    "n_stations", "mdn_class", "mdn_class_p", "classify_class",
                    "physics_depth_km", "physics_clvd", "physics_iso", "stations"])
        for d in events:
            mdn_probs = d.get("mdn_class_probs")
            mdn_cls = max(mdn_probs, key=mdn_probs.get) if mdn_probs else None
            mdn_p = mdn_probs[mdn_cls] if mdn_probs else None
            cls_probs = d.get("class_probs")
            cls_cls = max(cls_probs, key=cls_probs.get) if cls_probs else None
            phys = d.get("source_physics") or {}
            w.writerow([str(UTCDateTime(d["time"])), d["time"],
                        d.get("lat"), d.get("lon"), d.get("depth_km"),
                        d["n_stations"], mdn_cls, mdn_p, cls_cls,
                        phys.get("depth_km"), phys.get("clvd"), phys.get("iso"),
                        "|".join(sorted(d["picks"].keys()))])
    print(f"[save] {csv_path}")

    stack_path = os.path.join(out_dir, "stacked_traces.npz")
    np.savez_compressed(stack_path, **{
        f"{sta}__{field}": arr
        for sta, s in stacked.items() for field, arr in s.items()
    })
    print(f"[save] {stack_path}")

    # ------------------------------------------------------------------
    # Catalog comparison
    # ------------------------------------------------------------------
    if catalogs_spec:
        catalogs = [load_catalog(spec) for spec in catalogs_spec]
        report = compare_to_catalogs(events, catalogs, tol=match_tol)
        cmp_path = os.path.join(out_dir, "comparison.json")
        with open(cmp_path, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"[save] {cmp_path}")

    print(f"[done] -> {out_dir}")


if __name__ == "__main__":
    main()
