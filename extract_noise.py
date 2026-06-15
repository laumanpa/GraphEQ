#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_noise.py
================

Liest ruhige Stunden aus einem SDS-Archiv und speichert die vorverarbeiteten
Traces als .npz-Dateien (Feld 'noise', Form (n_channels, n_samples)) in einem
Rausch-Pool-Verzeichnis. Dieser Pool wird vom Wellenformgenerator benutzt
(--real-noise-dir), um synthetischen Trainingsdaten echtes Stationsrauschen
als Hintergrund beizumischen statt des parametrischen 1/f-Modells.

Warum echtes Rauschen?
  Das 1/f-Modell ist stationaer und gutartig. Echtes Stationsrauschen enthaelt
  kulturelle Transienten (Verkehr, Industrie), Mikroseismik-Peaks bei 0.1-0.3
  und 1-2 Hz und sporadische Glitches. Das schliesst den Domain-Gap zwischen
  synthetischen Trainingsdaten und Echtdaten deutlich besser.

Aufruf
------
  python extract_noise.py \
      --sds-root /data/sds --inventory "/data/stationxml/*.xml" \
      --out-dir ./noise_pool --target-sps 40 \
      --start 2017-10-01T00:00:00 --end 2017-10-08T00:00:00 \
      --catalog "qseek:/data/qseek.xml" \
      --window-s 120 --quiet-hour 2 --max-per-station 50

Ausgabe
-------
  <out-dir>/<NET>.<STA>_<YYYYMMDDTHHMMSS>.npz  (Feld 'noise': (C,T) float32)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import List, Tuple

import numpy as np


def _parse_time(s: str) -> float:
    """Parst Zeitstring inkl. +00:00-Timezone-Suffix (QSeek/DLF-Format)."""
    from obspy import UTCDateTime
    from datetime import datetime as _dt
    import datetime as _datetime
    s = str(s).strip()
    try:
        return float(UTCDateTime(s))
    except Exception:
        pass
    dt = _dt.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(_datetime.timezone.utc).replace(tzinfo=None)
    return float(UTCDateTime(dt))


def load_event_times(catalog_specs: List[str]) -> List[float]:
    """Wie in realdata_detect.load_catalog, nur Zeiten ohne GUI."""
    from obspy import UTCDateTime, read_events
    times = []
    TIME_COLS = ["time", "origin_time", "datetime", "t0", "starttime",
                 "otime", "Time", "OriginTime"]
    for spec in catalog_specs:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            continue
        _, path = parts[0], parts[1]
        timecol = parts[2] if len(parts) > 2 else None
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext in (".xml", ".qml", ".quakeml"):
                for ev in read_events(path):
                    o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
                    if o and o.time:
                        times.append(float(o.time))
            elif ext == ".dat":
                # DLF-Katalog: Tab-sep., kein Header, Spalte 0=YYYYMMDD, 1=HHMM
                from obspy import UTCDateTime as _UTC
                with open(path, newline="", encoding="utf-8-sig") as fh:
                    for line in fh:
                        cols = [c.strip() for c in line.strip().split("\t")]
                        if len(cols) < 2:
                            continue
                        date_s, time_s = cols[0].strip(), cols[1].strip()
                        if len(date_s) > 8:
                            parts2 = date_s.split()
                            if len(parts2) >= 2:
                                date_s, time_s = parts2[0], parts2[1]
                            else:
                                date_s = date_s[:8]
                        time_s = time_s.zfill(4)
                        if len(date_s) == 8 and date_s.isdigit():
                            try:
                                times.append(float(_UTC(
                                    int(date_s[:4]), int(date_s[4:6]),
                                    int(date_s[6:8]),
                                    int(time_s[:2]), int(time_s[2:4]), 0)))
                            except Exception:
                                pass
            elif ext in (".json", ".jsonl"):
                with open(path) as fh:
                    txt = fh.read()
                rows = ([json.loads(l) for l in txt.splitlines() if l.strip()]
                        if ext == ".jsonl" else json.loads(txt))
                if isinstance(rows, dict):
                    rows = rows.get("events", rows.get("detections", []))
                for r in rows:
                    tc = timecol or next((c for c in TIME_COLS if c in r), None)
                    if tc and r.get(tc):
                        try:
                            times.append(_parse_time(r[tc]))
                        except Exception:
                            pass
            else:
                # CSV / TSV / DAT (QSeek- und DLF-Format)
                with open(path, newline="", encoding="utf-8-sig") as fh:
                    sample = fh.read(4096)
                    fh.seek(0)
                    delim = "\t" if ("\t" in sample and
                                     sample.count("\t") > sample.count(",")) else ","
                    rd = csv.DictReader(fh, delimiter=delim)
                    cols = [c.strip() for c in (rd.fieldnames or [])]
                    tc = timecol or next((c for c in TIME_COLS if c in cols), None)
                    if tc:
                        for row in rd:
                            v = (row.get(tc) or "").strip()
                            if v:
                                try:
                                    times.append(_parse_time(v))
                                except Exception:
                                    pass
        except Exception as e:
            print(f"[warn] Katalog {path}: {e}")
    times.sort()
    print(f"[noise_ex] {len(times)} Katalog-Zeiten geladen (Meid-Fenster).")
    return times


def is_quiet(t0: float, window_s: float, event_times: List[float],
             margin_s: float = 30.0) -> bool:
    """True wenn kein Katalog-Event im Fenster [t0-margin, t0+window+margin]."""
    lo = t0 - margin_s
    hi = t0 + window_s + margin_s
    # Binaere Suche via lineares Scan auf dem sortierten Array (klein genug)
    for et in event_times:
        if et > hi:
            break
        if lo <= et <= hi:
            return False
    return True


def trace_quality_ok(arr: np.ndarray, max_gap_frac: float = 0.05,
                     clip_sigma: float = 40.0) -> bool:
    """Prueft auf Luecken, Clipping, NaN/Inf."""
    flat = arr.flatten()
    n_bad = int(np.sum(~np.isfinite(flat)))
    if n_bad / flat.size > max_gap_frac:
        return False
    clean = flat[np.isfinite(flat)]
    if clean.size == 0:
        return False
    diffs = np.diff(clean)
    if len(diffs) and np.sum(diffs == 0) / len(diffs) > max_gap_frac:
        return False
    mad = float(np.median(np.abs(clean - np.median(clean))))
    if mad > 0 and np.abs(clean).max() / max((mad / 0.6745), 1e-12) > clip_sigma:
        return False
    return True


def extract(sds_root, inventory_glob, out_dir, target_sps, bandpass,
            start, end, window_s, quiet_hour, max_per_station,
            channel_priority, catalog_specs):
    from obspy import UTCDateTime, read_inventory, Stream
    from obspy.clients.filesystem.sds import Client

    os.makedirs(out_dir, exist_ok=True)
    event_times = load_event_times(catalog_specs) if catalog_specs else []

    # Inventar
    paths = sorted(glob.glob(inventory_glob))
    if not paths:
        raise SystemExit(f"Kein StationXML unter {inventory_glob}")
    inv = read_inventory(paths[0])
    for p in paths[1:]:
        inv += read_inventory(p)

    # Stationen + Kanal-Auswahl (identisch zu realdata_detect)
    prio = [b.strip() for b in channel_priority.split(",")]
    stations = {}
    for net in inv:
        for sta in net:
            key = f"{net.code}.{sta.code}"
            groups = {}
            for ch in sta.channels:
                groups.setdefault((ch.location_code, ch.code[:2]),
                                  set()).add(ch.code[-1])
            chosen = None
            for band in prio:
                for (loc, b), comps in groups.items():
                    if b != band:
                        continue
                    if "Z" in comps and ({"N", "E"} <= comps or {"1", "2"} <= comps):
                        chosen = (loc, band)
                        break
                if chosen:
                    break
            if chosen:
                stations[key] = {"net": net.code, "sta": sta.code,
                                  "loc": chosen[0], "band": chosen[1]}
    print(f"[noise_ex] {len(stations)} Stationen.")

    client = Client(sds_root)
    nyq = 0.5 * target_sps
    flo = max(bandpass[0], 1e-3)
    fhi = min(bandpass[1], 0.9 * nyq)
    T = int(round(window_s * target_sps))

    # Kandidaten-Stunden: entweder quiet_hour oder gleichmaessig verteilt
    t0_utc = UTCDateTime(start)
    t1_utc = UTCDateTime(end)
    t = float(t0_utc)
    end_f = float(t1_utc)
    hour_candidates = []
    while t < end_f:
        ut = UTCDateTime(t)
        if quiet_hour is None or ut.hour == quiet_hour:
            hour_candidates.append(t)
        t += 3600.0
    print(f"[noise_ex] {len(hour_candidates)} Stunden-Kandidaten.")

    counts = {k: 0 for k in stations}
    for sta_key, m in stations.items():
        if counts.get(sta_key, 0) >= max_per_station:
            continue
        for h_start in hour_candidates:
            if counts.get(sta_key, 0) >= max_per_station:
                break
            # Ruhige 30-s-Fenster innerhalb der Stunde suchen
            w0 = h_start
            while w0 + window_s <= h_start + 3600.0:
                if not is_quiet(w0, window_s, event_times):
                    w0 += window_s
                    continue
                try:
                    st = client.get_waveforms(
                        m["net"], m["sta"], m["loc"], m["band"] + "*",
                        UTCDateTime(w0), UTCDateTime(w0 + window_s))
                except Exception:
                    w0 += window_s
                    continue
                if not st:
                    w0 += window_s
                    continue
                st.merge(method=1, fill_value=None)
                try:
                    st.detrend("demean"); st.detrend("linear")
                    st.taper(0.02)
                    st.filter("bandpass", freqmin=flo, freqmax=fhi,
                              corners=4, zerophase=True)
                    for tr in st:
                        if abs(tr.stats.sampling_rate - target_sps) > 1e-6:
                            tr.resample(target_sps)
                    try:
                        st.rotate("->ZNE", inventory=inv)
                    except Exception:
                        pass
                except Exception:
                    w0 += window_s
                    continue

                rows = []
                ok = True
                for comp in ("Z", "N", "E"):
                    tr = next((t for t in st if t.stats.channel[-1] == comp), None)
                    if tr is None:
                        # 1/2 Fallback
                        fb = {"N": "1", "E": "2"}.get(comp)
                        tr = next((t for t in st
                                   if fb and t.stats.channel[-1] == fb), None)
                    if tr is None:
                        ok = False
                        break
                    data = np.asarray(tr.data, dtype=np.float32)
                    if data.size < T:
                        ok = False
                        break
                    rows.append(data[:T])

                if not ok:
                    w0 += window_s
                    continue
                arr = np.stack(rows, 0)
                if not trace_quality_ok(arr):
                    w0 += window_s
                    continue

                fname = (f"{m['net']}.{m['sta']}_"
                         f"{UTCDateTime(w0).strftime('%Y%m%dT%H%M%S')}.npz")
                np.savez_compressed(os.path.join(out_dir, fname), noise=arr)
                counts[sta_key] = counts.get(sta_key, 0) + 1
                w0 += window_s  # naechstes Fenster in derselben Stunde

    total = sum(counts.values())
    print(f"[noise_ex] {total} Rausch-Snippets -> {out_dir}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Echtes Stationsrauschen fuer den Trainingsdaten-Pool.")
    p.add_argument("--sds-root", required=True)
    p.add_argument("--inventory", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--target-sps", type=float, required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--window-s", type=float, default=120.0,
                   help="Laenge eines Rausch-Snippets [s].")
    p.add_argument("--quiet-hour", type=int, default=3,
                   help="UTC-Stunde, die als 'ruhig' gilt (z.B. 3=03:00-04:00). "
                        "None=alle Stunden.")
    p.add_argument("--max-per-station", type=int, default=50)
    p.add_argument("--bandpass", type=float, nargs=2, default=[0.2, 20.0])
    p.add_argument("--channel-priority", default="HH,BH,EH,SH,HN,DP,DH")
    p.add_argument("--catalog", action="append", default=[],
                   help="name:pfad[:zeitspalte] -- Events zum Ausschliessen.")
    args = p.parse_args(argv)

    extract(
        sds_root=args.sds_root,
        inventory_glob=args.inventory,
        out_dir=args.out_dir,
        target_sps=args.target_sps,
        bandpass=tuple(args.bandpass),
        start=args.start,
        end=args.end,
        window_s=args.window_s,
        quiet_hour=args.quiet_hour,
        max_per_station=args.max_per_station,
        channel_priority=args.channel_priority,
        catalog_specs=args.catalog,
    )


if __name__ == "__main__":
    main()