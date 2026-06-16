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
    g.add_argument("--quiet-hour",        type=int,   default=None)
    g.add_argument("--max-per-station",   type=int,   default=None)
    g.add_argument("--bandpass",          type=float, nargs=2, default=None,
                   metavar=("FLO", "FHI"))
    g.add_argument("--channel-priority",  default=None)
    g.add_argument("--catalog",           action="append", default=None,
                   metavar="name:path[:timecol]",
                   help="Events to exclude (repeat for multiple catalogs).")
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
    quiet_hour       = o("quiet_hour",        args.quiet_hour,       3)
    max_per_station  = o("max_per_station",   args.max_per_station,  50)
    bandpass_raw     = o("bandpass",          args.bandpass,         [0.2, 20.0])
    channel_priority = o("channel_priority",  args.channel_priority,
                         "HH,BH,EH,SH,HN,DP,DH")
    catalog_specs    = o("catalogs",          args.catalog,          [])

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
    )


if __name__ == "__main__":
    main()
