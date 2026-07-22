"""Catalog I/O and detection-vs-catalog comparison.

Supports four catalog formats:

  * **QuakeML** / ObsPy events  (``.xml``, ``.qml``, ``.quakeml``)
  * **DLF .dat** (Hensch et al. — tab-separated, no header,
    cols ``YYYYMMDD HHMM`` plus location/magnitude)
  * **CSV / TSV** with a recognised time column header
    (covers the QSeek catalog format)
  * **JSON / JSONL** with one event per object/line

The catalog spec passed on the CLI is ``name:path`` or ``name:path:timecol``.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Tuple

# Time column names tried in order for CSV/TSV/JSON catalogs.
TIME_COL_CANDIDATES = ["time", "origin_time", "datetime", "t0", "starttime",
                       "otime", "Time", "OriginTime"]


# ---------------------------------------------------------------------------
# Dense-span curation (AP J) -- pick real-data test windows worth scanning
# ---------------------------------------------------------------------------

def find_dense_spans(catalog_times: List[float], span_s: float,
                     top_n: int = 5, min_count: int = 1
                     ) -> List[Dict[str, Any]]:
    """Find the ``top_n`` non-overlapping ``span_s``-long windows containing
    the most catalog events -- a fast way to pick real-data test spans that
    are actually worth scanning, instead of an arbitrary (likely quiet)
    interval, for a model evaluation notebook/spot-check.

    The densest window covering any given event always starts exactly at
    that event's time (sliding it earlier only risks losing events off the
    right edge), so candidates only need to be evaluated with the window
    anchored at each event -- a sliding two-pointer scan over the sorted
    times, O(n log n) total.

    Args:
        catalog_times: pooled event times from one or more catalogs (seconds,
            POSIX or any consistent epoch -- e.g. concatenate several
            ``load_catalog(...)[1]`` lists for a combined density score).
        span_s: window length in seconds.
        top_n: number of non-overlapping windows to return.
        min_count: skip candidate windows with fewer events than this.

    Returns:
        List of ``{"start": float, "end": float, "n_events": int,
        "event_times": [float, ...]}``, sorted by ``n_events`` descending.
        No two returned windows are closer than ``span_s`` apart.
    """
    times = sorted(catalog_times)
    n = len(times)
    if n == 0:
        return []

    candidates: List[Tuple[float, int]] = []
    j = 0
    for i in range(n):
        t0 = times[i]
        if j < i:
            j = i
        while j < n and times[j] < t0 + span_s:
            j += 1
        count = j - i
        if count >= min_count:
            candidates.append((t0, count))
    candidates.sort(key=lambda c: -c[1])

    selected: List[Dict[str, Any]] = []
    for t0, _count in candidates:
        if any(abs(t0 - s["start"]) < span_s for s in selected):
            continue
        end = t0 + span_s
        event_times = [t for t in times if t0 <= t < end]
        selected.append({"start": float(t0), "end": float(end),
                         "n_events": len(event_times),
                         "event_times": event_times})
        if len(selected) >= top_n:
            break
    return selected


def parse_time(s: str) -> float:
    """Parse a timestamp string into a POSIX float (UTC).

    Robust to two common formats:
      * ObsPy UTCDateTime / ISO 8601 without timezone
      * Python ``datetime.fromisoformat`` strings with ``+HH:MM`` offset
        (e.g. the QSeek/DLF format ``"2018-01-01 18:52:00.240000+00:00"``)
    """
    from obspy import UTCDateTime
    from datetime import datetime as _dt
    s = str(s).strip()
    try:
        return float(UTCDateTime(s))
    except Exception:
        pass
    try:
        dt = _dt.fromisoformat(s)
        if dt.tzinfo is not None:
            import datetime as _datetime
            dt = dt.astimezone(_datetime.timezone.utc).replace(tzinfo=None)
        return float(UTCDateTime(dt))
    except Exception:
        pass
    raise ValueError(f"unparsable time string: {s!r}")


def load_catalog(spec: str) -> Tuple[str, List[float]]:
    """Load a catalog from ``name:path`` or ``name:path:timecol``.

    Returns ``(name, sorted_epoch_times)``.
    """
    parts = spec.split(":", 2)
    if len(parts) < 2:
        raise SystemExit(f"Catalog spec invalid: {spec!r} (expected name:path)")
    name, path = parts[0], parts[1]
    timecol = parts[2] if len(parts) > 2 else None
    ext = os.path.splitext(path)[1].lower()
    times: List[float] = []

    if ext in (".xml", ".qml", ".quakeml"):
        from obspy import read_events
        cat = read_events(path)
        for ev in cat:
            o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
            if o is not None and o.time is not None:
                times.append(float(o.time))

    elif ext == ".dat":
        # DLF catalog (Hensch et al.): tab-separated, NO header.
        # col 0: YYYYMMDD   col 1: HHMM (or HMM if hour < 10)
        # Some rows use whitespace inside the date field instead of a tab.
        from obspy import UTCDateTime as _UTC
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                cols = [c.strip() for c in line.split("\t")]
                if len(cols) < 2:
                    continue
                date_s = cols[0].strip()
                time_s = cols[1].strip().zfill(4)
                if len(date_s) > 8:
                    parts2 = date_s.split()
                    if len(parts2) >= 2:
                        date_s, time_s = parts2[0], parts2[1].zfill(4)
                    else:
                        date_s = date_s[:8]
                if len(date_s) != 8 or not date_s.isdigit():
                    print(f"[warn] DLF .dat line {lineno}: unknown date "
                          f"format {date_s!r} -- skipped")
                    continue
                try:
                    t = _UTC(int(date_s[:4]), int(date_s[4:6]),
                              int(date_s[6:8]),
                              int(time_s[:2]), int(time_s[2:4]), 0)
                    times.append(float(t))
                except Exception as e:
                    print(f"[warn] DLF .dat line {lineno}: {e}")

    elif ext in (".json", ".jsonl"):
        with open(path) as fh:
            txt = fh.read().strip()
        rows = ([json.loads(line) for line in txt.splitlines() if line.strip()]
                if ext == ".jsonl" else json.loads(txt))
        if isinstance(rows, dict):
            rows = rows.get("events", rows.get("detections", []))
        for r in rows:
            tc = timecol or next((c for c in TIME_COL_CANDIDATES if c in r), None)
            if tc and r.get(tc) is not None:
                try:
                    times.append(parse_time(r[tc]))
                except ValueError as e:
                    print(f"[warn] {e}")

    else:
        # CSV/TSV: auto-detect delimiter and time column.
        with open(path, newline="", encoding="utf-8-sig") as fh:
            sample = fh.read(4096)
            fh.seek(0)
            delim = ("\t" if ("\t" in sample
                              and sample.count("\t") > sample.count(","))
                     else ",")
            reader = csv.DictReader(fh, delimiter=delim)
            cols = [c.strip() for c in (reader.fieldnames or [])]
            tc = timecol or next((c for c in TIME_COL_CANDIDATES if c in cols), None)
            if tc is None:
                raise SystemExit(
                    f"No time column found in {path!r}.\n"
                    f"  Available columns: {cols}\n"
                    f"  Hint: --catalog name:path:column")
            for row in reader:
                v = (row.get(tc) or "").strip()
                if not v:
                    continue
                try:
                    times.append(parse_time(v))
                except ValueError as e:
                    print(f"[warn] row skipped: {e}")

    times.sort()
    print(f"[cat] {name}: {len(times)} events from {os.path.basename(path)}")
    return name, times


def compare_to_catalogs(detections_merged: List[Dict[str, Any]],
                        catalogs: List[Tuple[str, List[float]]],
                        tol: float
                        ) -> Dict[str, Any]:
    """Compute per-catalog recall, missed catalog events, and new candidates.

    A detection matches a catalog event if their origin times are within
    ``tol`` seconds.  Detections that don't match any catalog are reported
    as candidates -- the scientific output of the pipeline.
    """
    from obspy import UTCDateTime
    det_times = sorted(d["time"] for d in detections_merged)
    report: Dict[str, Any] = {
        "n_detections": len(detections_merged),
        "tol_s": tol, "catalogs": {},
    }

    matched_det_global = set()
    for name, cat_times in catalogs:
        matched_cat, missed = 0, []
        for ct in cat_times:
            hit = False
            for j, dt in enumerate(det_times):
                if abs(dt - ct) <= tol:
                    hit = True
                    matched_det_global.add(j)
                if dt - ct > tol:
                    break
            if hit:
                matched_cat += 1
            else:
                missed.append(str(UTCDateTime(ct)))
        recall = matched_cat / max(len(cat_times), 1)
        report["catalogs"][name] = {
            "n_events": len(cat_times),
            "recalled": matched_cat,
            "recall": recall,
            "missed_times": missed[:200],
        }
        print(f"[cmp] {name}: recall {recall:.3f} "
              f"({matched_cat}/{len(cat_times)})")

    # Field names differ between the legacy window-clustering pipeline
    # (p_event/class/stations) and the pick-stacking pipeline (n_stations/
    # picks, no single graph-level p_event/class) -- .get(...) with fallbacks
    # keeps this usable for both.
    sorted_det = sorted(detections_merged, key=lambda x: x["time"])
    new = [d for j, d in enumerate(sorted_det) if j not in matched_det_global]
    report["n_new_candidates"] = len(new)

    def _n_stations(d):
        return d.get("n_stations", len(d.get("stations", d.get("picks", {}))))

    def _sort_key(d):
        return -(d.get("p_event") if d.get("p_event") is not None else _n_stations(d))

    report["new_candidates"] = [
        {"time": str(UTCDateTime(d["time"])), "p_event": d.get("p_event"),
         "class": d.get("class"), "n_stations": _n_stations(d),
         "magnitude": d.get("magnitude"),
         "magnitude_sigma": d.get("magnitude_sigma")}
        for d in sorted(new, key=_sort_key)[:500]]
    print(f"[cmp] NEW candidates (no catalog match): {len(new)}")
    return report
