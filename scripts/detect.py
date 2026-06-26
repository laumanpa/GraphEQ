#!/usr/bin/env python3
"""CLI: real-data sliding-window detection on an SDS archive.

Primary usage (config-driven):

    python scripts/detect.py --config configs/detect.yaml

Overrides:

    python scripts/detect.py --config configs/detect.yaml \\
        --start 2018-01-13T04:00:00 --end 2018-01-13T05:30:00 \\
        --threshold 0.83

Output files in ``--out-dir``:

  detections.jsonl   one line per merged detection cluster
  detections.csv    same data, CSV format
  comparison.json   per-catalog recall + new candidates (if catalogs given)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get, resolve_device
from grapheq.inference import (
    load_model_for_inference, read_inventory_meta, scan, merge_detections,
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
    g.add_argument("--merge-gap",       type=float, default=None,
                   help="Window-clustering gap in seconds.")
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
    merge_gap     = o("inference", "merge_gap",      args.merge_gap,      30.0)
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
    inv, stations = read_inventory_meta(inventory)

    # ------------------------------------------------------------------
    # Scan
    # ------------------------------------------------------------------
    print(f"[run] T={T}, window={T / target_sps:.1f}s, step={step_s:.1f}s, "
          f"threshold={threshold}")
    detections, L = scan(
        client, inv, stations, model, T, target_sps,
        tuple(bandpass), start, end, step_s, threshold, batch_windows, device,
        edge_features=edge_features, node_normalizer=node_normalizer,
        knn_k=knn_k, output_unit=output_unit,
        remove_response=not no_resp, zerophase=zerophase,
    )
    merged = merge_detections(detections, merge_gap)
    print(f"[run] {len(detections)} raw windows -> {len(merged)} detections")

    # ------------------------------------------------------------------
    # Save detections
    # ------------------------------------------------------------------
    from obspy import UTCDateTime
    jsonl_path = os.path.join(out_dir, "detections.jsonl")
    with open(jsonl_path, "w") as fh:
        for d in merged:
            d_out = dict(d)
            d_out["time_iso"] = str(UTCDateTime(d["time"]))
            fh.write(json.dumps(d_out) + "\n")
    print(f"[save] {jsonl_path}")

    csv_path = os.path.join(out_dir, "detections.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_iso", "time_epoch", "p_event", "class",
                    "n_windows", "n_stations",
                    "magnitude", "magnitude_sigma", "stations"])
        for d in merged:
            w.writerow([str(UTCDateTime(d["time"])), d["time"], d["p_event"],
                        d["class"], d["n_windows"], len(d["stations"]),
                        d.get("magnitude"), d.get("magnitude_sigma"),
                        "|".join(d["stations"])])
    print(f"[save] {csv_path}")

    # ------------------------------------------------------------------
    # Catalog comparison
    # ------------------------------------------------------------------
    if catalogs_spec:
        catalogs = [load_catalog(spec) for spec in catalogs_spec]
        report = compare_to_catalogs(merged, catalogs, tol=match_tol)
        cmp_path = os.path.join(out_dir, "comparison.json")
        with open(cmp_path, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"[save] {cmp_path}")

    print(f"[done] -> {out_dir}")


if __name__ == "__main__":
    main()
