#!/usr/bin/env python3
"""CLI: extract quiet noise windows from an SDS archive into a noise pool.

Primary usage (config-driven):
    python scripts/extract_noise.py --config configs/extract_noise.yaml

Overrides:
    python scripts/extract_noise.py --config configs/extract_noise.yaml \\
        --start 2018-01-01T00:00:00 --end 2018-01-08T00:00:00
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq._config import load, get
from grapheq.data.noise import extract_noise


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Extract real station noise for the training-data pool.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="YAML config file (see configs/extract_noise.yaml).")

    g = p.add_argument_group("overrides")
    g.add_argument("--sds-root",          default=None)
    g.add_argument("--inventory",         default=None,
                   help="Glob for StationXML files, e.g. /data/xml/*.xml")
    g.add_argument("--out-dir",           default=None)
    g.add_argument("--target-sps",        type=float, default=None)
    g.add_argument("--start",             default=None, help="ISO-8601 start time.")
    g.add_argument("--end",               default=None, help="ISO-8601 end time.")
    g.add_argument("--window-s",          type=float, default=None)
    g.add_argument("--quiet-hour",        type=str,   default=None,
                   help="UTC hour (0-23) considered quiet, or 'all'/'none' "
                        "to disable hour filtering (use every hour).")
    g.add_argument("--max-per-station",   type=int,   default=None)
    g.add_argument("--bandpass",          type=float, nargs=2, default=None,
                   metavar=("FLO", "FHI"))
    g.add_argument("--channel-priority",  default=None)
    g.add_argument("--catalog",           action="append", default=None,
                   metavar="name:path[:timecol]",
                   help="Events to exclude (repeat for multiple catalogs).")
    g.add_argument("--no-remove-response", action="store_true",
                   help="Skip instrument response removal (raw counts). "
                        "Must match configs/detect.yaml's inference.output_unit "
                        "handling — the live pipeline removes response by "
                        "default, so leave this off unless you also disable "
                        "it there.")
    g.add_argument("--output-unit",       default=None,
                   choices=["VEL", "DISP", "ACC"])
    g.add_argument("--num-workers",       type=int,   default=None,
                   help="Parallelise across stations (ProcessPoolExecutor). "
                        "0 = serial (default). Safe to bump up or down between "
                        "runs -- already-extracted windows in --out-dir are "
                        "detected by filename at startup and skipped, so "
                        "re-running (after a crash, or with a different "
                        "--num-workers) never re-fetches them.")
    args = p.parse_args(argv)

    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "configs", "extract_noise.yaml")
    cfg = load(cfg_path) if os.path.exists(cfg_path) else {}
    e = cfg.get("extraction", {})

    def o(key, override, default):
        return get(e, key, override=override, default=default)

    sds_root         = o("sds_root",         args.sds_root,         None)
    inventory        = o("inventory",         args.inventory,        None)
    out_dir          = o("out_dir",           args.out_dir,          "./noise_pool")
    target_sps       = o("target_sps",        args.target_sps,       40.0)
    start            = o("start",             args.start,            None)
    end              = o("end",               args.end,              None)
    window_s         = o("window_s",          args.window_s,         120.0)
    # Not routed through o()/get(): quiet_hour's meaningful values include
    # None ("all hours"), but get() treats an explicit YAML null the same
    # as "key absent" and falls back to the default -- that would silently
    # turn an intentional `quiet_hour: ~` in the config back into hour 3.
    quiet_hour_arg = args.quiet_hour
    if quiet_hour_arg is not None and quiet_hour_arg.strip().lower() in ("", "all", "none"):
        quiet_hour_arg = "null"   # explicit CLI request for "all hours"
    if quiet_hour_arg is not None and quiet_hour_arg != "null":
        quiet_hour = int(quiet_hour_arg)
    elif quiet_hour_arg == "null":
        quiet_hour = None
    elif "quiet_hour" in e:
        quiet_hour = e["quiet_hour"]   # may be None (YAML null) -> all hours
    else:
        quiet_hour = 3
    max_per_station  = o("max_per_station",   args.max_per_station,  50)
    bandpass_raw     = o("bandpass",          args.bandpass,         [0.2, 20.0])
    channel_priority = o("channel_priority",  args.channel_priority,
                         "HH,BH,EH,SH,HN,DP,DH")
    catalog_specs    = o("catalogs",          args.catalog,          [])
    no_remove_resp_override = True if args.no_remove_response else None
    remove_response  = not o("no_remove_response", no_remove_resp_override, False)
    output_unit      = o("output_unit",       args.output_unit,      "VEL")
    num_workers      = o("num_workers",       args.num_workers,      0)

    for label, val in [("sds_root", sds_root), ("inventory", inventory),
                       ("start", start), ("end", end)]:
        if val is None:
            p.error(f"{label} is required — set extraction.{label} in config "
                    f"or pass --{label.replace('_', '-')}.")

    extract_noise(
        sds_root=sds_root,
        inventory_glob=inventory,
        out_dir=out_dir,
        target_sps=target_sps,
        bandpass=tuple(bandpass_raw),
        start=start,
        end=end,
        window_s=window_s,
        quiet_hour=quiet_hour,
        max_per_station=max_per_station,
        channel_priority=channel_priority,
        catalog_specs=catalog_specs or [],
        remove_response=remove_response,
        output_unit=output_unit,
        num_workers=num_workers,
    )


if __name__ == "__main__":
    main()
