#!/usr/bin/env python3
"""Quick real-data scan — minimal setup, results printed to the terminal.

Designed for rapid applicability testing after training.  The full detect.py
pipeline requires a config file and output directory; quickscan.py needs only
a checkpoint and a time window.

Usage
-----
    python scripts/quickscan.py \\
        --ckpt sweeps/phase1/001_coh/model.pt \\
        --start 2018-01-13T04:00:00 \\
        --end   2018-01-13T05:30:00

    # Override threshold, use a different SDS root:
    python scripts/quickscan.py \\
        --ckpt sweeps/phase1/001_coh/model.pt \\
        --start 2018-01-13T04:00:00 --end 2018-01-13T06:00:00 \\
        --threshold 0.95 \\
        --sds-root /path/to/sds

    # Save a timeline PNG:
    python scripts/quickscan.py \\
        --ckpt sweeps/phase1/001_coh/model.pt \\
        --start 2018-01-13T04:00:00 --end 2018-01-13T05:30:00 \\
        --plot detections.png

    # Peak-picking instead of threshold + gap-clustering (separates events
    # closer together than --merge-gap would allow; see _peak_detections):
    python scripts/quickscan.py \\
        --ckpt sweeps/phase1/001_coh/model.pt \\
        --start 2018-01-13T04:00:00 --end 2018-01-13T05:30:00 \\
        --detection-mode peaks --min-sep-s 30

Defaults
--------
  --sds-root   read from configs/detect.yaml (inference.sds_root)
  --inventory  read from configs/detect.yaml (inference.inventory)
  --threshold  auto-read from <trial_dir>/eval/metrics.json (the threshold
               that achieve the target FPR during evaluation); falls back to
               0.5 with a warning if the file is not found
  --target-sps 40.0
  --step-s     15.0
  --knn-k      10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from obspy import UTCDateTime

from grapheq._config import load as load_yaml, get as cfg_get, resolve_device
from grapheq.inference import (
    load_model_for_inference,
    read_inventory_meta,
    scan,
    merge_detections,
)
from grapheq.inference.io import _get_waveforms_relabeled
from grapheq.inference.pickstack import (
    scan_and_stack, stack_station_traces, extract_picks,
)
from grapheq.inference.physics import classify_event
from grapheq.data.schema import CLASSES
from grapheq.inference.catalog import load_catalog, compare_to_catalogs


# ── colours for the terminal ───────────────────────────────────────────────────
_BOLD  = "\033[1m"
_DIM   = "\033[2m"
_RESET = "\033[0m"
_GREEN = "\033[32m"
_CYAN  = "\033[36m"
_YELL  = "\033[33m"
_RED   = "\033[31m"

CLASS_COLOR = {
    "VT":     "\033[34m",    # blue
    "LF":     "\033[32m",    # green
    "DLF":    "\033[33m",    # yellow
    "HYBRID": "\033[35m",    # magenta
    "NOISE":  "\033[2m",     # dim
}


def _c(text: str, code: str) -> str:
    """Wrap text in ANSI colour if stdout is a terminal."""
    if sys.stdout.isatty():
        return f"{code}{text}{_RESET}"
    return text


# ── threshold auto-detection ──────────────────────────────────────────────────

def _find_threshold(ckpt_path: str) -> float | None:
    """Look for <trial_dir>/eval/metrics.json alongside the checkpoint."""
    trial_dir = Path(ckpt_path).parent
    metrics_path = trial_dir / "eval" / "metrics.json"
    if not metrics_path.exists():
        return None
    try:
        with open(metrics_path) as fh:
            data = json.load(fh)
        entry = data[0] if isinstance(data, list) else data
        thr = entry.get("threshold")
        if thr is not None:
            return float(thr)
    except Exception:
        pass
    return None


# ── SDS / inventory defaults from detect.yaml ────────────────────────────────

def _detect_yaml_defaults(repo_root: Path) -> dict:
    cfg_path = repo_root / "configs" / "detect.yaml"
    if not cfg_path.exists():
        return {}
    cfg = load_yaml(str(cfg_path))
    return {
        "sds_root":  cfg_get(cfg, "inference", "sds_root",  default=None),
        "inventory": cfg_get(cfg, "inference", "inventory", default=None),
    }


# ── output ────────────────────────────────────────────────────────────────────

def _print_header(ckpt: str, start: str, end: str, threshold: float,
                  thr_source: str, n_stations: int):
    name = Path(ckpt).parent.name
    dur_min = (UTCDateTime(end) - UTCDateTime(start)) / 60.0
    print()
    print(_c(f"  quickscan  {name}", _BOLD))
    print(f"  {_c(start, _DIM)}  →  {_c(end, _DIM)}  ({dur_min:.1f} min)")
    print(f"  threshold = {threshold:.6g}  {_c(f'[{thr_source}]', _DIM)}")
    print(f"  stations loaded: {n_stations}")
    print()


def _print_table(merged: list, start: str, end: str,
                 cat_report: dict = None):
    dur_s = UTCDateTime(end) - UTCDateTime(start)
    if not merged:
        print(_c("  No detections.", _DIM))
        print()
        return

    # Build per-detection catalog-match flag for the table marker column
    det_matched = [False] * len(merged)
    if cat_report:
        for cinfo in cat_report.get("catalogs", {}).values():
            for mi in cinfo.get("matched_det_indices", []):
                if 0 <= mi < len(det_matched):
                    det_matched[mi] = True

    header = f"  {'#':>3}  {'Time (UTC)':<22}  {'Class':<7}  {'p_event':>8}  " \
             f"{'Mag':>6}  {'±':>5}  {'N_win':>5}  {'Cat':>3}  Stations"
    sep = "  " + "─" * (len(header) - 2)
    print(sep)
    print(_c(header, _BOLD))
    print(sep)

    for i, (d, matched) in enumerate(zip(merged, det_matched), 1):
        t = UTCDateTime(d["time"])
        cls = d["class"]
        pe  = d["p_event"]
        mag = d.get("magnitude")
        sig = d.get("magnitude_sigma")
        mag_str = f"{mag:+.2f}" if mag is not None and mag == mag else "   -  "
        sig_str = f"{sig:.2f}"  if sig is not None and sig == sig else "  -  "
        stas = ", ".join(d["stations"][:4])
        if len(d["stations"]) > 4:
            stas += f" +{len(d['stations'])-4}"

        cat_marker = _c("✓", _GREEN) if matched else " "
        cls_col = CLASS_COLOR.get(cls, "")
        row = (f"  {i:>3}  {str(t):<22}  "
               f"{_c(f'{cls:<7}', cls_col)}  "
               f"{pe:>8.5f}  {mag_str:>6}  {sig_str:>5}  "
               f"{d['n_windows']:>5}  {cat_marker:>3}  {stas}")
        print(row)
        _print_picks(d, i)
        _print_physics(d, i)

    print(sep)
    rate = len(merged) / (dur_s / 3600.0) if dur_s > 0 else 0
    summary = (f"  {_c(str(len(merged)), _BOLD)} detection"
               f"{'s' if len(merged) != 1 else ''} "
               f"in {dur_s/60:.1f} min  "
               f"({_c(f'{rate:.1f}/hr', _CYAN)})")

    class_counts = {}
    for d in merged:
        class_counts[d["class"]] = class_counts.get(d["class"], 0) + 1
    if class_counts:
        breakdown = "  " + "  ".join(
            f"{_c(cls, CLASS_COLOR.get(cls,''))} ×{n}"
            for cls, n in sorted(class_counts.items(), key=lambda x: -x[1]))
        summary += "\n" + breakdown

    if cat_report:
        for cname, cinfo in cat_report.get("catalogs", {}).items():
            rc = cinfo["recall"]
            summary += (f"\n  catalog {_c(cname, _CYAN)}: "
                        f"{_c(f'{rc:.0%}', _GREEN if rc >= 0.5 else _YELL)} recall "
                        f"({cinfo['recalled']}/{cinfo['n_events']}  "
                        f"in window)  "
                        f"new candidates: {cat_report.get('n_new_candidates', '?')}")

    print(summary)
    print()


# ── stream diagnostics ────────────────────────────────────────────────────────

def _mini_scan(client, inv, stations: dict,
               start: str, win_s: float, target_sps: float,
               bandpass: list, remove_response: bool,
               edge_features: list = None, node_normalizer: str = "zscore",
               n_windows: int = 5):
    """Process the first n_windows windows verbosely to find why graphs fail."""
    import numpy as np
    from obspy import UTCDateTime
    from grapheq.inference.io import load_window_streams
    from grapheq.inference.graph import build_inference_graph, knn_stations, is_trace_ok

    t0 = float(UTCDateTime(start))
    T = int(round(win_s * target_sps))

    streams = load_window_streams(
        client, inv, stations, t0, t0 + win_s * (n_windows + 1),
        target_sps, tuple(bandpass),
        remove_response=remove_response)

    if not streams:
        print(_c("    [mini-scan] load_window_streams returned empty — "
                 "all stations failed preprocessing.", _RED))
        return

    coords = {k: (stations[k]["lat"], stations[k]["lon"]) for k in streams}
    print(f"    [mini-scan] {len(streams)} stations loaded  "
          f"(keys: {', '.join(list(streams)[:5])}{'…' if len(streams)>5 else ''})")

    for i in range(n_windows):
        w0 = t0 + i * win_s
        station_data = {}
        skip_reasons = {}

        for key, comps in streams.items():
            ok = True
            reason = None
            arrs = []
            for c in ("Z", "N", "E"):
                seg = comps[c].slice(UTCDateTime(w0), UTCDateTime(w0 + win_s))
                data = seg.data
                if np.ma.isMaskedArray(data) and np.ma.is_masked(data):
                    ok = False; reason = "masked/gap in slice"; break
                data = np.asarray(data, dtype=np.float32)
                if data.size < T:
                    ok = False; reason = f"too short: {data.size}<{T}"; break
                arrs.append(data[:T])
            if ok:
                arr3 = np.stack(arrs, 0)
                if not is_trace_ok(arr3):
                    ok = False; reason = "is_trace_ok failed"
            if ok:
                station_data[key] = arr3
            else:
                skip_reasons[key] = reason

        n_sta = len(station_data)
        if n_sta < 2:
            reason_summary = "; ".join(
                f"{r}: {sum(1 for v in skip_reasons.values() if v==r)}"
                for r in sorted(set(skip_reasons.values())))
            print(f"    win {i+1}: {UTCDateTime(w0)}  "
                  f"{_c(f'SKIP ({n_sta} stations)', _RED)}  [{reason_summary}]")
            continue

        # Try building the graph
        station_data_knn = knn_stations(
            station_data, {k: coords[k] for k in station_data}, k=10)
        ef = edge_features or ["geodesic", "coherence_cc"]
        result = build_inference_graph(
            station_data_knn, {k: coords[k] for k in station_data_knn},
            T, 1.0 / target_sps, edge_features=ef,
            node_normalizer=node_normalizer)
        if result is None:
            print(f"    win {i+1}: {UTCDateTime(w0)}  "
                  f"{_c('SKIP — build_inference_graph returned None', _RED)}")
        else:
            g, stas = result
            print(f"    win {i+1}: {UTCDateTime(w0)}  "
                  f"{_c('OK', _GREEN)}  "
                  f"nodes={g.x.shape[0]}  edge_attr={g.edge_attr.shape}  "
                  f"nan_in_edge={bool(np.isnan(g.edge_attr.numpy()).any())}")


def _diagnose_streams(client, inv, stations: dict,
                      start: str, end: str, win_s: float,
                      target_sps: float, bandpass: list,
                      remove_response: bool,
                      edge_features: list = None,
                      node_normalizer: str = "zscore"):
    """Load the full scan interval and report per-station status.

    Called automatically when zero windows were produced, so the user
    immediately sees whether the problem is missing data, failed response
    removal, or masked (gapped) data in the full-interval load.

    The diagnostic loads the same interval as the scan (start → end + win_s)
    so that gap-related failures show up here, not just for a 90-s snippet.
    """
    import numpy as np
    import copy
    from obspy import UTCDateTime
    from grapheq.inference.graph import is_trace_ok

    t0 = float(UTCDateTime(start))
    t1 = float(UTCDateTime(end)) + win_s   # mirror what scan() loads

    print(_c("\n[diag] zero windows produced — probing full scan interval …", _YELL))
    print(f"       {UTCDateTime(t0)}  →  {UTCDateTime(t1)}")

    # Try raw SDS fetch per station (no preprocessing) to check data presence
    ok_raw, ok_proc, fail_resp, fail_qc, no_data = [], [], [], [], []
    for key, m in stations.items():
        try:
            st = client.get_waveforms(
                m["net"], m["sta"], m["loc"], m["band"] + "*",
                UTCDateTime(t0), UTCDateTime(t1))
            if len(st) == 0:
                # File may exist under this network's directory tree but
                # carry a stale network code in its header (archive re-key
                # without header rewrite) -- retry tolerating that.
                st = _get_waveforms_relabeled(
                    client, m["net"], m["sta"], m["band"] + "*",
                    UTCDateTime(t0), UTCDateTime(t1))
            if len(st) == 0:
                no_data.append(key)
                continue
        except Exception:
            no_data.append(key)
            continue

        ok_raw.append(key)

        # Try preprocessing
        import copy
        st2 = copy.deepcopy(st)
        try:
            st2.merge(method=1, fill_value=None)
            st2.detrend("demean"); st2.detrend("linear"); st2.taper(0.02)
            if remove_response:
                nyq = 0.5 * target_sps
                flo = max(bandpass[0], 1e-3)
                fhi = min(bandpass[1], 0.9 * nyq)
                pre_filt = (flo * 0.5, flo, fhi, min(fhi * 1.2, 0.95 * nyq))
                st2.remove_response(inventory=inv, output="VEL",
                                    pre_filt=pre_filt, water_level=60,
                                    zero_mean=False, taper=False)
        except Exception as e:
            fail_resp.append((key, str(e)[:80]))
            continue

        # Check for masked (gapped) data — the scan rejects these per-window
        has_gaps = False
        for tr in st2:
            if np.ma.isMaskedArray(tr.data) and np.ma.is_masked(tr.data):
                has_gaps = True
                break
        if has_gaps:
            fail_qc.append((key, "masked/gapped data over full interval"))
            continue

        # Check trace quality with is_trace_ok
        qc_failed = False
        for tr in st2:
            arr = np.asarray(tr.data, dtype=np.float32)
            if not is_trace_ok(arr[np.newaxis]):
                fail_qc.append((key, "is_trace_ok failed"))
                qc_failed = True
                break
        if not qc_failed:
            ok_proc.append(key)

    total = len(stations)
    print(f"\n  stations in inventory        : {total}")
    print(f"  have SDS data                : {len(ok_raw)}"
          + (f"  {_c('[OK]', _GREEN)}" if ok_raw
             else f"  {_c('[NONE — no data for this interval]', _RED)}"))
    print(f"  survive preprocessing        : {len(ok_proc)}"
          + ("" if not fail_resp
             else f"  {_c(f'({len(fail_resp)} failed response removal)', _YELL)}"))
    print(f"  fail gap/QC check            : {len(fail_qc)}"
          + (f"  {_c('← likely cause of 0 windows', _RED)}" if fail_qc and len(ok_proc) < 2 else ""))

    if no_data:
        print(f"\n  No SDS data ({len(no_data)}): {', '.join(no_data[:8])}"
              + (" …" if len(no_data) > 8 else ""))
    if fail_resp:
        print(f"\n  Response removal errors:")
        for key, msg in fail_resp[:5]:
            print(f"    {key}: {msg}")
        if len(fail_resp) > 5:
            print(f"    … and {len(fail_resp)-5} more")
    if fail_qc:
        print(f"\n  Gap / QC failures (full interval):")
        for key, reason in fail_qc[:8]:
            print(f"    {key}: {reason}")
        if len(fail_qc) > 8:
            print(f"    … and {len(fail_qc)-8} more")

    if len(ok_proc) < 2:
        print(_c("\n  → Fewer than 2 stations survive: no graphs can be built.", _RED))
        print("    Suggestions:")
        if fail_qc:
            print("      • Stations have gaps over the full interval — try a shorter")
            print("        time window where the data is continuous.")
        if fail_resp:
            print("      • Try --no-remove-response to skip instrument correction.")
    else:
        print(_c(f"\n  → {len(ok_proc)} stations OK over the full interval — "
                 "graph build should work.", _GREEN))
        print("    Running mini-scan on first 5 windows to find the exact failure …")
        _mini_scan(client, inv, stations, start, win_s, target_sps,
                   bandpass, remove_response, edge_features, node_normalizer)
    print()


# ── peak-detection (alternative to threshold + gap-clustering) ──────────────

def _peak_detections(all_windows: list, threshold: float, min_sep_s: float,
                     step_s: float, prominence: float | None = None) -> list:
    """Local-maximum peak-picking on the continuous p_event(t) trace.

    ``merge_detections`` (the default mode) merges every window above
    ``threshold`` within ``merge_gap`` seconds into one cluster and reports
    the FIRST window's time — systematically early relative to the true
    onset (the window fires as the event enters from its right edge; see
    ``_refine_onsets``), and it merges two genuinely separate events whenever
    their above-threshold regions are closer than ``merge_gap``, independent
    of how confidently the model actually distinguishes them.

    This instead runs ``scipy.signal.find_peaks`` directly on p_event(t):
    two events survive as two detections as long as they're more than
    ``min_sep_s`` apart, regardless of how wide either one's above-threshold
    region is, and one broad single-event bump is reported once, at its
    actual peak — the same idea as AP G's per-station peak extraction
    (``inference.pickstack.extract_picks``), just applied to the existing
    window-level classify p_event trace instead of a retrained
    ``pick_sequence`` head, so it works with any existing checkpoint.

    Returns a list of dicts in the same shape ``merge_detections`` produces
    (``time``/``p_event``/``class``/``n_windows``/``magnitude``/
    ``magnitude_sigma``/``stations``), so everything downstream (onset
    refinement, table/plot/section rendering, catalog comparison) is unchanged.
    """
    import numpy as np
    from scipy.signal import find_peaks

    if not all_windows:
        return []
    by_time = sorted(all_windows, key=lambda w: w[0])
    pes = np.array([w[1] for w in by_time], dtype=np.float64)
    distance = max(int(round(min_sep_s / step_s)), 1)
    peaks, _props = find_peaks(pes, height=threshold, distance=distance,
                               prominence=prominence)

    merged = []
    for pk in peaks:
        w0, pe, cls_idx, mag_mu, mag_sig, stas = by_time[pk]
        merged.append({
            "time": float(w0), "p_event": float(pe),
            "class": CLASSES[cls_idx], "n_windows": 1,
            "magnitude": float(mag_mu), "magnitude_sigma": float(mag_sig),
            "stations": list(stas),
        })
    return merged


# ── per-station arrival times (pick_sequence head) ───────────────────────────

def _station_picks_for_detection(
        model, client, inv, stations: dict, d: dict,
        T: int, target_sps: float, bandpass: list, step_s: float,
        edge_features: list, node_normalizer: str, device: str,
        knn_k: int, remove_response: bool, zerophase: bool,
        b_lo_frac: float, b_hi_frac: float, margin_s: float,
        pick_min_sep_s: float, pick_height: float,
        pick_sigma_scale: float = 1.0) -> dict:
    """Per-station arrival times for one already-found detection.

    Runs the AP G stack (``scan_and_stack`` -> ``stack_station_traces`` ->
    ``extract_picks``) scoped to a small window around ``d["time"]`` instead
    of the whole scan interval -- cheap enough to do per detection rather
    than a second full-archive pass. Requires a checkpoint with the
    ``pick_sequence`` head; returns ``{}`` (silently) if the model doesn't
    have one, so callers can use this unconditionally.

    Returns ``{sta: {"t": float, "sigma": float, "p": float}}`` -- the pick
    per station closest to ``d["time"]`` (there can be more than one peak in
    the margin if the model saw two nearby onsets; the detection's own
    onset estimate disambiguates which one this detection means).
    """
    win_s = T / target_sps
    t0 = d["time"] - margin_s
    t1 = d["time"] + win_s + margin_s
    try:
        station_bins, dt_bin, _coords = scan_and_stack(
            client, inv, stations, model, T, target_sps, tuple(bandpass),
            t0, t1, step_s, threshold=0.0, batch_windows=32, device=device,
            edge_features=edge_features, node_normalizer=node_normalizer,
            knn_k=knn_k, remove_response=remove_response, zerophase=zerophase,
            b_lo_frac=b_lo_frac, b_hi_frac=b_hi_frac)
    except RuntimeError:
        return {}   # checkpoint has no pick_sequence head
    if not station_bins:
        return {}

    stacked = stack_station_traces(station_bins, dt_bin, t0, t1)
    picks = extract_picks(stacked, dt_bin, min_sep_s=pick_min_sep_s,
                          height=pick_height, sigma_scale=pick_sigma_scale)
    out = {}
    for sta, entries in picks.items():
        if not entries:
            continue
        out[sta] = min(entries, key=lambda e: abs(e["t"] - d["time"]))
    return out


def _print_picks(d: dict, idx: int) -> None:
    picks = d.get("picks")
    if not picks:
        return
    parts = []
    for sta in sorted(picks, key=lambda s: picks[s]["t"]):
        e = picks[sta]
        rel = e["t"] - d["time"]
        parts.append(f"{sta} {rel:+.2f}s(σ{e['sigma']:.2f})")
    print(f"      {_c('picks:', _DIM)} " + "  ".join(parts))


def _print_physics(d: dict, idx: int) -> None:
    """Print the physics-inversion classification (--classify-physics), if any.

    ``mdn_class_probs`` (derived from the inverted continuous source
    parameters -- depth/CLVD/ISO/STF shape) is the classification to trust;
    ``class_probs`` (the classify head's discrete softmax) is printed next
    to it purely as a cross-check -- see the --classify-physics help text.
    """
    mdn = d.get("mdn_class_probs")
    cls = d.get("class_probs")
    phys = d.get("source_physics")
    stf = d.get("stf_params")
    if not (mdn or cls or phys or stf):
        return

    if mdn:
        top = sorted(mdn.items(), key=lambda kv: -kv[1])
        mdn_str = "  ".join(f"{c}={p:.2f}" for c, p in top if p >= 0.02)
        print(f"      {_c('mdn_class:', _DIM)}  {mdn_str}")
    if cls:
        top = sorted(cls.items(), key=lambda kv: -kv[1])
        cls_str = "  ".join(f"{c}={p:.2f}" for c, p in top if p >= 0.02)
        print(f"      {_c('classify (cross-check):', _DIM)}  {cls_str}")
    if phys:
        d_km = phys.get("depth_km")
        clvd = phys.get("clvd")
        iso  = phys.get("iso")
        print(f"      {_c('source_physics:', _DIM)}  "
             f"depth={d_km:.1f}km  clvd={clvd:.2f}  iso={iso:.2f}")
    if stf:
        print(f"      {_c('stf_params:', _DIM)}  "
             f"fc={stf['fc_hz']:.2f}Hz  dur={stf['dur_s']:.2f}s  "
             f"centroid={stf['centroid_hz']:.2f}Hz  complexity={stf['complexity']:.2f}")


# ── onset refinement ─────────────────────────────────────────────────────────

def _refine_onsets(merged: list, all_windows: list, win_len_s: float) -> list:
    """Replace each detection's onset time with the p_event rising-edge estimate.

    ``cl[0][0]`` (first above-threshold window start) is biased ~L/2 to L
    seconds *before* the true P-arrival because that window fires as the
    event *enters* from its right edge.  The 50%-of-peak crossing on the
    ascending flank of the p_event curve corresponds to the window center
    aligning with the event onset, so ``w0_at_50pct + L/2`` is a much
    better estimate of the origin/P-arrival time.

    Requires ``all_windows`` from a threshold=0 scan (the continuous trace).
    """
    import numpy as np

    if not all_windows or not merged:
        return merged

    by_time = sorted(all_windows, key=lambda w: w[0])
    ws  = np.array([w[0] for w in by_time], dtype=np.float64)
    pes = np.array([w[1] for w in by_time], dtype=np.float32)
    half_L = win_len_s / 2.0

    result = []
    for d in merged:
        t_det  = d["time"]      # current onset = cl[0][0]
        pe_det = d["p_event"]

        # ── find the local peak in a ±1.5L search window ──────────────────
        lo = t_det - 0.5 * win_len_s   # first-window start can be up to L before onset
        hi = t_det + 1.5 * win_len_s   # peak is roughly at t_det + L/2
        mask = (ws >= lo) & (ws <= hi)
        if not mask.any():
            result.append(d)
            continue
        idx_local = np.where(mask)[0]
        i_peak = idx_local[np.argmax(pes[idx_local])]
        t_peak_w0  = ws[i_peak]
        pe_peak    = max(float(pes[i_peak]), pe_det)

        # ── walk back from peak to find 50%-of-peak crossing ──────────────
        half = pe_peak * 0.50
        left_mask = (ws >= t_peak_w0 - 2.0 * win_len_s) & (ws < t_peak_w0)
        if not left_mask.any():
            result.append(d)
            continue
        left_idx = np.where(left_mask)[0]
        below_half = left_idx[pes[left_idx] < half]
        if len(below_half) == 0:
            i_rise = left_idx[0]          # all above half → use leftmost
        else:
            i_rise = int(below_half[-1]) + 1   # first window above half
            if i_rise >= len(ws):
                i_rise = int(below_half[-1])

        # onset = centre of the half-rise window
        t_onset = float(ws[i_rise]) + half_L
        result.append({**d, "time": t_onset})

    return result


# ── per-detection seismogram section plots ───────────────────────────────────

def _plot_detection_sections(
    merged: list,
    all_windows: list,
    client,
    inv,
    stations: dict,
    L: float,
    target_sps: float,
    bandpass: tuple,
    sections_dir: str,
    remove_response: bool = True,
    pad_s: float = 20.0,
    max_stations: int = 20,
):
    """For each detection save a two-panel PNG: p_event context + Z seismogram section.

    Panels
    ------
    Top  : p_event trace plotted at window CENTRES (w0 + L/2), so the peak
           aligns with where the event energy is richest in the seismogram.
           Solid dashed line = time reference (x=0): the earliest
           pick_sequence arrival across stations when ``d["picks"]`` is
           available (a genuinely time-resolved estimate), else
           ``_refine_onsets``'s classify-head heuristic. When both exist and
           disagree, the classify-only estimate is drawn as a dotted grey
           line for comparison -- ``_refine_onsets``'s "w0_at_50pct + L/2"
           correction assumes a roughly symmetric firing box around the true
           onset, which doesn't always hold (irregular STF/coda shape), and
           can be off by tens of seconds; the pick_sequence head doesn't
           share that failure mode, so prefer it as ground truth when present.
    Bottom: Z-component seismogram for the closest ``max_stations`` stations
            that returned data (model-used stations from d["stations"] are
            always included first, then filled up by distance from the
            network centroid) -- with everything the network saw crammed
            into one figure, most traces render as an indistinguishable grey
            smear at normal viewing size even though the underlying data is
            fine; capping the count keeps each trace legible. Traces are
            MAD-normalised and clipped to ±0.45 of inter-station spacing so
            neighbouring traces never overlap. If ``d["picks"]`` is present
            (i.e. the caller ran with ``--picks``), each station with a
            pick_sequence arrival gets a black tick + shaded ±sigma band on
            its own row, offset from the shared dashed onset line by that
            station's actual moveout -- the visual complement to
            ``_print_picks``'s terminal output.

    Filtering: data is loaded with a generous extra margin on both sides so that
    the Butterworth filter transient (≈5/f_lo) is kept outside the display
    window.  The traces are then trimmed before plotting.

    Files are named ``{idx:04d}_{class}_{YYYYMMDDTHHmmss}.png``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from grapheq.inference.io import load_window_streams

    COLOR = {
        "VT":     "#2196F3",
        "LF":     "#4CAF50",
        "DLF":    "#FF9800",
        "HYBRID": "#E91E63",
        "NOISE":  "#aaaaaa",
    }

    os.makedirs(sections_dir, exist_ok=True)

    # Extra margin to let the Butterworth filter settle (≥5 / f_lo)
    margin_s = max(30.0, 5.0 / bandpass[0])

    # Network centroid for station ordering
    lats = [s["lat"] for s in stations.values()]
    lons = [s["lon"] for s in stations.values()]
    cen_lat = float(np.mean(lats)) if lats else 0.0
    cen_lon = float(np.mean(lons)) if lons else 0.0

    def _dist(key):
        s = stations.get(key, {})
        dlat_km = (s.get("lat", cen_lat) - cen_lat) * 111.2
        dlon_km = (s.get("lon", cen_lon) - cen_lon) * \
                  111.2 * np.cos(np.radians(cen_lat))
        return (dlat_km ** 2 + dlon_km ** 2) ** 0.5

    # Pre-sort all_windows for fast slicing
    aw_sorted = sorted(all_windows, key=lambda w: w[0])
    aw_t  = np.array([w[0] for w in aw_sorted])
    aw_pe = np.array([w[1] for w in aw_sorted])
    aw_ci = [w[2]           for w in aw_sorted]

    half_L = L / 2.0
    n_det  = len(merged)

    for idx, d in enumerate(merged):
        cls_name = d["class"]
        det_stas = set(d.get("stations", []))
        clr      = COLOR.get(cls_name, "#888")

        # Prefer the pick_sequence-derived arrival (earliest across stations,
        # i.e. the P-onset convention) as the section's time reference: it's
        # a genuinely time-resolved estimate, unlike d["time"] which comes
        # from _refine_onsets' heuristic on the classify head's necessarily
        # wide, window-collapsed p_event plateau. Fall back to d["time"] when
        # no picks are available (--picks wasn't used, or the checkpoint has
        # no pick_sequence head).
        picks_d = d.get("picks") or {}
        t_onset_classify = d["time"]
        t_onset = min((p["t"] for p in picks_d.values()), default=t_onset_classify)
        show_classify_ref = picks_d and abs(t_onset - t_onset_classify) > 1.0

        t_iso = str(UTCDateTime(t_onset)).replace(":", "").replace(".", "")[:15]
        fname = f"{idx:04d}_{cls_name}_{t_iso}.png"
        fpath = os.path.join(sections_dir, fname)
        print(f"  [section {idx + 1}/{n_det}] {fname}")

        # ── load waveforms with extra margin to avoid filter transients ───
        # Span both reference times (not just t_onset) so nothing relevant
        # falls outside the loaded/displayed interval when they disagree.
        t_ref_lo = min(t_onset, t_onset_classify)
        t_ref_hi = max(t_onset, t_onset_classify)
        t_load0 = t_ref_lo - pad_s - margin_s
        t_load1 = t_ref_hi + L + pad_s + margin_s
        t_disp0 = t_ref_lo - pad_s
        t_disp1 = t_ref_hi + L + pad_s

        streams = load_window_streams(
            client, inv, stations,
            t_load0, t_load1,
            target_sps, bandpass,
            remove_response=remove_response,
            zerophase=True,      # zero-phase for visual inspection; model used causal
        )
        if not streams:
            print("    no waveforms — skipping")
            continue

        # Trim away the filter-margin ends — only keep the display window
        for comps in streams.values():
            for tr in comps.values():
                tr.trim(UTCDateTime(t_disp0), UTCDateTime(t_disp1),
                        nearest_sample=False, pad=True, fill_value=0.0)

        stas_by_dist = sorted(streams.keys(), key=_dist)
        if max_stations is not None and len(stas_by_dist) > max_stations:
            # Model-used stations first (they're why this section exists at
            # all), then fill remaining slots with the nearest others.
            used = [k for k in stas_by_dist if k in det_stas]
            rest = [k for k in stas_by_dist if k not in det_stas]
            stas_ordered = sorted((used + rest)[:max_stations], key=_dist)
        else:
            stas_ordered = stas_by_dist

        # ── p_event context plotted at window CENTRES ──────────────────────
        # Each dot is at (w0 + L/2 - t_onset), so the peak aligns with the
        # time when the event is richest — matching what the seismogram shows.
        ctx_lo = t_ref_lo - L
        ctx_hi = t_ref_hi + 2.0 * L
        m = (aw_t >= ctx_lo) & (aw_t <= ctx_hi)
        ctx_rel = aw_t[m] + half_L - t_onset   # window centres, relative to onset
        ctx_pe  = aw_pe[m]
        ctx_ci  = [aw_ci[i] for i in np.where(m)[0]]
        t_rel_classify = t_onset_classify - t_onset   # 0 if no picks were used

        # ── figure ────────────────────────────────────────────────────────
        n_sta = len(stas_ordered)
        fig_h = max(5.0, 2.0 + n_sta * 0.40)
        fig, (ax_p, ax_s) = plt.subplots(
            2, 1,
            figsize=(11, fig_h),
            gridspec_kw={"height_ratios": [1.0, max(2.5, n_sta * 0.35)],
                         "hspace": 0.08},
            sharex=True,
        )

        # ── top: p_event panel ─────────────────────────────────────────────
        onset_label = "P onset (picks)" if picks_d else "onset (classify)"
        ax_p.axvline(0, color="#555", lw=1.0, ls="--", zorder=3, label=onset_label)
        if show_classify_ref:
            ax_p.axvline(t_rel_classify, color="#999", lw=0.8, ls=":", zorder=3,
                        label="classify onset (heuristic)")
        if len(ctx_rel) > 1:
            ax_p.plot(ctx_rel, ctx_pe, color="#ddd", lw=0.8, zorder=1)
            for rx, rp, rc in zip(ctx_rel, ctx_pe, ctx_ci):
                ax_p.scatter(rx, rp,
                             color=COLOR.get(CLASSES[rc], "#888"),
                             s=10, alpha=0.8, linewidths=0, zorder=2)
        # mark the detection's peak p_event — it sits at window centre + bias
        # relative to the classify onset, i.e. half_L + t_rel_classify from
        # the (possibly pick-based) reference used for this plot's x=0.
        ax_p.scatter(half_L + t_rel_classify, d["p_event"], color=clr, s=70, zorder=4,
                     edgecolors="k", linewidths=0.9, label=f"p={d['p_event']:.3f}")
        ax_p.set_ylim(-0.04, 1.04)
        ax_p.set_ylabel("p_event", fontsize=8)
        ax_p.tick_params(labelbottom=False, labelsize=7)
        ax_p.legend(fontsize=7, loc="upper right", framealpha=0.8)
        mag_str = ""
        mag = d.get("magnitude")
        if mag is not None and mag == mag:   # not NaN
            mag_str = f"  Mw≈{mag:.1f}±{d.get('magnitude_sigma', 0):.1f}"
        ax_p.set_title(
            f"#{idx + 1}/{n_det}  ·  {UTCDateTime(t_onset)}  "
            f"·  {cls_name}  n_win={d['n_windows']}  n_sta={len(det_stas)}{mag_str}",
            fontsize=9, pad=4)

        # ── bottom: seismogram section ─────────────────────────────────────
        spacing = 1.0
        yticks, ylabels = [], []
        drew_pick = False
        for si, key in enumerate(stas_ordered):
            tr_z = streams[key].get("Z")
            if tr_z is None:
                continue
            data  = np.asarray(tr_z.data, dtype=np.float64)
            t0_tr = float(tr_z.stats.starttime)
            t_rel = (np.arange(len(data)) / tr_z.stats.sampling_rate
                     + t0_tr - t_onset)
            y_off = si * spacing

            # MAD-normalise, then a SOFT clip (tanh) rather than a hard
            # np.clip: a hard clip flat-tops anything past the limit, which
            # on real (non-Gaussian, bursty) background noise reads as a
            # solid filled block for much of the trace; tanh compresses
            # large excursions smoothly, so quiet background keeps its
            # texture and only genuinely large peaks (the event itself)
            # visibly saturate. 8x (not 6x) MAD gives more headroom before
            # compression kicks in, since real background often has a
            # heavier tail than a clean Gaussian's implied 6x-MAD margin.
            mad = float(np.median(np.abs(data - np.median(data))))
            if mad > 0:
                data = data / (mad * 8.0)
            data = 0.45 * np.tanh(data)

            used  = key in det_stas
            lw    = 0.7 if used else 0.4
            alpha = 0.85 if used else 0.45
            c     = clr if used else "#aaaaaa"

            ax_s.plot(t_rel, data + y_off, color=c, lw=lw, alpha=alpha, zorder=2)
            ax_s.fill_between(t_rel, y_off, data + y_off,
                              where=(data > 0), color=c,
                              alpha=0.20 if used else 0.07, lw=0, zorder=1)

            # Per-station arrival time from --picks (pick_sequence head), if
            # present -- a black tick + shaded ±sigma band, offset from the
            # shared dashed onset line by however much moveout this station has.
            pk = picks_d.get(key)
            if pk is not None:
                t_pick_rel = pk["t"] - t_onset
                sig = pk.get("sigma", 0.0) or 0.0
                ax_s.fill_betweenx([y_off - 0.42, y_off + 0.42],
                                   t_pick_rel - sig, t_pick_rel + sig,
                                   color="black", alpha=0.15, lw=0, zorder=3)
                ax_s.vlines(t_pick_rel, y_off - 0.42, y_off + 0.42,
                           color="black", lw=1.3, zorder=5,
                           label="pick_sequence arrival ±σ" if not drew_pick else None)
                drew_pick = True

            yticks.append(y_off)
            sta_code = stations.get(key, {}).get("sta", key)
            dist_km  = _dist(key)
            ylabels.append(f"{sta_code}{'*' if used else ''}  {dist_km:.0f}km")

        if drew_pick:
            ax_s.legend(fontsize=6, loc="lower right", framealpha=0.8)

        ax_s.axvline(0, color="#555", lw=1.0, ls="--", zorder=3)
        if show_classify_ref:
            ax_s.axvline(t_rel_classify, color="#999", lw=0.8, ls=":", zorder=3)
        # Shade the actual model analysis window -- always
        # [t_onset_classify, t_onset_classify + L], regardless of which
        # reference the x-axis is zeroed on.
        ax_s.axvspan(t_rel_classify, t_rel_classify + L, color=clr, alpha=0.06, zorder=0)
        x_lo = min(-pad_s, t_rel_classify - pad_s)
        x_hi = max(L + pad_s, t_rel_classify + pad_s)
        ax_s.set_xlim(x_lo, x_hi)
        ax_s.set_ylim(-spacing * 0.6, len(stas_ordered) * spacing)
        ax_s.set_yticks(yticks)
        ax_s.set_yticklabels(ylabels, fontsize=6)
        ax_s.yaxis.set_tick_params(length=0)
        ax_s.set_xlabel("Time relative to onset (s)", fontsize=8)
        ax_s.set_ylabel("Station  Z  (* = used by model)", fontsize=8)
        ax_s.tick_params(labelsize=7)

        # Absolute UTC on the top x-axis of the seismogram panel
        ax_s2 = ax_s.twiny()
        ax_s2.set_xlim(ax_s.get_xlim())
        xt = ax_s.get_xticks()
        ax_s2.set_xticks(xt)
        ax_s2.set_xticklabels(
            [str(UTCDateTime(t_onset + x))[11:19] for x in xt],
            fontsize=6, rotation=30, ha="left")

        fig.tight_layout()
        fig.savefig(fpath, dpi=130, bbox_inches="tight")
        plt.close(fig)

    print(f"  sections saved → {sections_dir}/")


# ── optional timeline plot ────────────────────────────────────────────────────

def _plot_timeline(all_windows: list, merged: list,
                   start: str, end: str, threshold: float, out_path: str,
                   win_len_s: float = 0.0,
                   catalogs: list = None, match_tol_s: float = 60.0):
    """Plot p_event for every scanned window plus markers for detections.

    all_windows  : raw (w0, p_event, class_idx, mag_mu, mag_sig, stations)
                   where w0 is the window START time (POSIX float).
    merged       : merged detections.  d["time"] is the onset (first window start).
    win_len_s    : window length in seconds — used to draw detection spans.
    catalogs     : list of (name, [epoch_times]) — drawn in a rug subplot.
    match_tol_s  : seconds within which a detection is considered to match a
                   catalog event.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.lines as mlines

    COLOR = {"VT": "#2196F3", "LF": "#4CAF50",
             "DLF": "#FF9800", "HYBRID": "#E91E63", "NOISE": "#aaaaaa"}
    CAT_COLORS = ["#e53935", "#8E24AA", "#00897B", "#F4511E", "#3949AB"]

    t0 = float(UTCDateTime(start))
    t1 = float(UTCDateTime(end))
    dur = t1 - t0

    # Catalog times filtered to scan window
    cats_in_window: list = []
    if catalogs:
        for ci, (cname, ctimes) in enumerate(catalogs):
            in_win = [ct for ct in ctimes if t0 <= ct <= t1]
            cats_in_window.append((cname, in_win, CAT_COLORS[ci % len(CAT_COLORS)]))

    # Per-detection: is it matched by any catalog?
    det_matched = [False] * len(merged)
    if cats_in_window:
        for _cname, in_win, _ in cats_in_window:
            for j, d in enumerate(merged):
                if any(abs(d["time"] - ct) <= match_tol_s for ct in in_win):
                    det_matched[j] = True

    n_cat_rows = len(cats_in_window)
    fig_h = 3.5 + 0.55 * n_cat_rows
    fig, axes = plt.subplots(
        1 + n_cat_rows, 1,
        figsize=(max(12, dur / 100), fig_h),
        sharex=True,
        gridspec_kw={"height_ratios": [3.5] + [0.55] * n_cat_rows,
                     "hspace": 0.06},
    )
    ax = axes if n_cat_rows == 0 else axes[0]
    cat_axes = [] if n_cat_rows == 0 else list(axes[1:])

    ax.set_xlim(0, dur / 60)
    ax.set_ylabel("p_event")
    ax.set_title(f"{Path(out_path).stem}  ·  {start}  →  {end}", fontsize=9)

    # ── shade detection windows in p_event panel ──────────────────────────────
    # Each detection covers [onset, onset + win_len_s].  Shade it to show the
    # full analysis window even when the event is brief relative to win_len_s.
    if win_len_s > 0:
        for d, matched in zip(merged, det_matched):
            x0d = (d["time"] - t0) / 60.0
            x1d = x0d + win_len_s / 60.0
            fc = "#FFD600" if matched else "#cccccc"
            ax.axvspan(x0d, x1d, color=fc, alpha=0.10, zorder=0)

    # ── continuous p_event trace ───────────────────────────────────────────────
    if all_windows:
        # w[0] is now window START; shift by half win_len_s to centre the dot
        # visually on the window, or just plot at start — either is fine.
        half = win_len_s / 2.0 / 60.0 if win_len_s > 0 else 0.0
        xs       = [(w[0] - t0) / 60.0 + half for w in all_windows]
        pes      = [w[1]                        for w in all_windows]
        cls_idxs = [w[2]                        for w in all_windows]
        ax.plot(xs, pes, color="#dddddd", lw=0.6, zorder=1)
        for x, pe, ci in zip(xs, pes, cls_idxs):
            ax.scatter(x, pe, color=COLOR.get(CLASSES[ci], "#888"),
                       s=7, alpha=0.6, linewidths=0, zorder=2)

    # ── threshold line ─────────────────────────────────────────────────────────
    if threshold > 0:
        ax.axhline(threshold, color="#999", lw=0.7, ls="--",
                   label=f"thr={threshold:.4g}", zorder=3)

    # ── detection onset markers ────────────────────────────────────────────────
    # Vertical stem at onset time; dot height = peak p_event.
    # Gold border = matches a catalog event.  Black = new candidate.
    for d, matched in zip(merged, det_matched):
        x_onset = (d["time"] - t0) / 60.0
        cls = d["class"]
        pe  = d["p_event"]
        c   = COLOR.get(cls, "#888")
        ec  = "#FFD600" if matched else "k"
        lw  = 2.0 if matched else 0.8
        ax.vlines(x_onset, threshold if threshold > 0 else 0, pe,
                  color=c, lw=1.8, alpha=0.9, zorder=4)
        ax.scatter(x_onset, pe, color=c, s=70, zorder=5,
                   edgecolors=ec, linewidths=lw)
        ax.text(x_onset, min(pe + 0.02, 1.07), cls,
                fontsize=6, ha="center", color=c,
                rotation=40, va="bottom", zorder=6)

    # ── legend ────────────────────────────────────────────────────────────────
    present_cls = {CLASSES[w[2]] for w in all_windows} if all_windows else set()
    patches = [mpatches.Patch(color=COLOR[c], label=c)
               for c in CLASSES[1:] if c in present_cls]
    extra = []
    if cats_in_window:
        extra.append(mlines.Line2D([], [], marker="o", color="none",
                                   markerfacecolor="gray",
                                   markeredgecolor="#FFD600",
                                   markeredgewidth=2.0,
                                   markersize=7, label="catalog match"))
        extra.append(mpatches.Patch(color="#FFD600", alpha=0.25,
                                    label=f"match window (±{match_tol_s:.0f} s)"))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + patches + extra,
              labels=labels + [p.get_label() for p in patches + extra],
              loc="upper right", fontsize=7, framealpha=0.85)

    # ── catalog rug panels ────────────────────────────────────────────────────
    for (cname, in_win, cc), cax in zip(cats_in_window, cat_axes):
        cax.set_ylim(0, 1)
        cax.set_yticks([])
        cax.set_ylabel(cname, fontsize=7, rotation=0,
                       ha="right", va="center", labelpad=4)

        # shade ±match_tol around each detection (gold=matched, silver=new)
        for d, matched in zip(merged, det_matched):
            xd = (d["time"] - t0) / 60.0
            fc = "#FFD600" if matched else "#bbbbbb"
            cax.axvspan(xd - match_tol_s / 60.0, xd + match_tol_s / 60.0,
                        color=fc, alpha=0.25)

        # catalog event ticks — coloured by whether they fall in a gold zone
        for ct in in_win:
            xc = (ct - t0) / 60.0
            # check if this catalog event was recalled
            recalled = any(abs(d["time"] - ct) <= match_tol_s for d in merged)
            tick_c = "#1B5E20" if recalled else cc   # dark green if recalled
            cax.axvline(xc, color=tick_c, lw=1.2, alpha=0.9)

    if cat_axes:
        cat_axes[-1].set_xlabel("Minutes from start")
    else:
        ax.set_xlabel("Minutes from start")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  plot saved: {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    repo_root = Path(__file__).parent.parent
    defaults = _detect_yaml_defaults(repo_root)

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument("--ckpt",       required=True,
                   help="Checkpoint path (model.pt).")
    p.add_argument("--start",      required=True,
                   help="Scan start (ISO 8601).")
    p.add_argument("--end",        required=True,
                   help="Scan end (ISO 8601).")
    p.add_argument("--sds-root",   default=defaults.get("sds_root"),
                   help="SDS archive root.")
    p.add_argument("--inventory",  default=defaults.get("inventory"),
                   help="Glob for StationXML files.")
    p.add_argument("--threshold",  type=float, default=None,
                   help="Detection threshold (default: auto from eval/metrics.json).")
    p.add_argument("--target-sps", type=float, default=40.0)
    p.add_argument("--step-s",     type=float, default=5.0,
                   help="Sliding-window step in seconds.")
    p.add_argument("--knn-k",      type=int,   default=10,
                   help="Stations per window (kNN selection).")
    p.add_argument("--stations",   default=None, metavar="STA1,STA2,...",
                   help="Restrict the scan to only these stations (comma-"
                        "separated station codes, e.g. DEP01,DEP02,OCHT -- "
                        "network prefix optional, matched against either the "
                        "station code alone or NET.STA). Applied before "
                        "--knn-k, so with fewer stations listed than knn-k "
                        "every listed station with data is used.")
    p.add_argument("--batch-windows", type=int, default=32)
    p.add_argument("--detection-mode", choices=["threshold", "peaks"],
                   default="threshold",
                   help="'threshold' (default): merge every above-threshold "
                        "window within --merge-gap into one detection, "
                        "reported at the first window's (early-biased) time. "
                        "'peaks': local-maximum peak-picking directly on the "
                        "p_event(t) trace (scipy.signal.find_peaks) -- two "
                        "events survive as two detections whenever they're "
                        "more than --min-sep-s apart, independent of how "
                        "wide either one's above-threshold region is.")
    p.add_argument("--merge-gap",  type=float, default=30.0,
                   help="[threshold mode] cluster windows within this gap "
                        "(s) as one event.")
    p.add_argument("--min-sep-s",  type=float, default=60.0,
                   help="[peaks mode] minimum separation (s) between two "
                        "peak detections.")
    p.add_argument("--peak-prominence", type=float, default=None,
                   help="[peaks mode] optional minimum prominence "
                        "(scipy.signal.find_peaks) to suppress minor "
                        "shoulders on a broader single-event bump.")
    p.add_argument("--bandpass",   nargs=2, type=float, default=[0.2, 20.0],
                   metavar=("LO", "HI"))
    p.add_argument("--no-remove-response", action="store_true")
    p.add_argument("--device",     default="auto")
    p.add_argument("--plot",       default=None, metavar="FILE.png",
                   help="Save a timeline PNG to this path.")
    p.add_argument("--sections-dir", default=None, metavar="DIR",
                   help="Save per-detection seismogram section PNGs to this "
                        "folder. Combined with --catalog, also saves a section "
                        "for every catalogued event in the scan window that did "
                        "NOT cross the detection threshold (filename tagged "
                        "cat_<name>), so you can visually check whether a "
                        "sub-threshold p_event bump still lines up with "
                        "real event-looking waveform character.")
    p.add_argument("--sections-max-stations", type=int, default=20,
                   help="Cap stations shown per section (model-used stations "
                        "first, then nearest). With everything the network saw "
                        "crammed into one figure most traces render as an "
                        "indistinguishable grey smear at normal viewing size "
                        "even though the data itself is fine; 0 = show all.")
    p.add_argument("--catalog",    action="append", default=[],
                   metavar="NAME:PATH",
                   help="Reference catalog for comparison (repeat for multiple). "
                        "Format: name:path  (CSV, DLF .dat, QuakeML, or JSONL).")
    p.add_argument("--match-tol",  type=float, default=60.0,
                   help="Tolerance in seconds for detection↔catalog matching.")
    p.add_argument("--picks",      action="store_true",
                   help="Also print per-station arrival times for each "
                        "detection, via the pick_sequence head (AP G stack, "
                        "scoped to a small window around each detection -- "
                        "not a full second archive scan). Requires a "
                        "checkpoint trained with the 'pick_sequence' head; "
                        "silently prints nothing extra otherwise.")
    p.add_argument("--pick-margin-s", type=float, default=60.0,
                   help="[--picks] extra time (s) scanned on each side of a "
                        "detection to stack the per-station onset sequence.")
    p.add_argument("--pick-min-sep-s", type=float, default=2.0,
                   help="[--picks] minimum separation (s) between two picks "
                        "at one station.")
    p.add_argument("--pick-height", type=float, default=0.3,
                   help="[--picks] peak-detection height threshold on the "
                        "stacked per-station onset probability.")
    p.add_argument("--pick-sigma-scale", type=float, default=1.0,
                   help="[--picks] post-hoc multiplier on pick sigma -- fit "
                        "with evaluate.metrics.fit_sigma_scale on a labelled "
                        "validation set if pick_reliability shows the raw "
                        "sigma is overconfident (the ±sigma band in --plot "
                        "sections invisibly small, for example).")
    p.add_argument("--pick-b-lo-frac", type=float, default=0.10,
                   help="[--picks] lower trained-region fraction of the "
                        "window (must match training's onset_frac_range).")
    p.add_argument("--pick-b-hi-frac", type=float, default=0.80,
                   help="[--picks] upper trained-region fraction of the window.")
    p.add_argument("--classify-physics", action="store_true",
                   help="Attach class_probs/mdn_class_probs/source_physics/"
                        "stf_params to each detection (requires a checkpoint "
                        "with the source_physics/stf_params/mdn_posterior "
                        "heads, see configs/default.yaml). mdn_class_probs "
                        "-- derived from the inverted continuous source "
                        "parameters -- is the classification to trust; "
                        "class_probs (the classify head's softmax) is shown "
                        "only as a cross-check. Like --picks, this is a "
                        "small extra window+forward pass per detection, not "
                        "a second archive scan.")
    p.add_argument("--physics-onset-frac", type=float, default=0.30,
                   help="[--classify-physics] where in the built window the "
                        "detection sits (must be inside the trained "
                        "onset_frac_range).")
    p.add_argument("--physics-mdn-samples", type=int, default=4000,
                   help="[--classify-physics] Monte-Carlo samples for the "
                        "MDN class posterior.")
    return p.parse_args()


def main():
    args = parse_args()

    # ── validate ──────────────────────────────────────────────────────────────
    for name, val in [("--sds-root", args.sds_root),
                      ("--inventory", args.inventory)]:
        if not val:
            sys.exit(f"error: {name} is required "
                     f"(set inference.{name.lstrip('-').replace('-','_')} "
                     f"in configs/detect.yaml or pass it on the command line)")

    # ── threshold ─────────────────────────────────────────────────────────────
    thr_source = "manual"
    threshold = args.threshold
    if threshold is None:
        threshold = _find_threshold(args.ckpt)
        if threshold is not None:
            thr_source = "eval/metrics.json"
        else:
            threshold = 0.5
            thr_source = "default (no eval/metrics.json found)"
            print(f"  {_c('warning:', _YELL)} using threshold=0.5 — "
                  f"run evaluate.py first or pass --threshold")

    # ── load model ────────────────────────────────────────────────────────────
    device = resolve_device(args.device)
    print(f"\n{_c('[load]', _CYAN)} {args.ckpt}")
    model, T, _classes, edge_features, node_normalizer = \
        load_model_for_inference(args.ckpt, device)
    win_s = T / args.target_sps
    print(f"       window={win_s:.1f}s  T={T}  edge={edge_features}  "
          f"use_mag={getattr(model, 'use_mag', False)}  device={device}")

    # ── SDS + inventory ───────────────────────────────────────────────────────
    from obspy.clients.filesystem.sds import Client as SDSClient
    client = SDSClient(args.sds_root)

    inventory = args.inventory
    if os.path.isdir(inventory):
        inventory = os.path.join(inventory.rstrip("/"), "*.xml")
        print(f"       inventory dir → glob: {inventory}")
    inv, stations = read_inventory_meta(inventory, at_time=args.start)

    if args.stations:
        wanted = {s.strip().upper() for s in args.stations.split(",") if s.strip()}
        kept = {}
        for key, m in stations.items():
            sta_code = m.get("sta", key.split(".")[-1]).upper()
            if key.upper() in wanted or sta_code in wanted:
                kept[key] = m
        missing = wanted - {m.get("sta", k.split(".")[-1]).upper()
                            for k, m in stations.items()} - set(stations.keys())
        if missing:
            print(f"{_c('[warn]', _YELL)} --stations: not found in inventory: "
                  f"{sorted(missing)}")
        if not kept:
            print(f"{_c('[error]', _RED)} --stations matched none of the "
                  f"{len(stations)} inventory stations.")
            return
        print(f"       --stations filter: {len(stations)} -> {len(kept)} stations")
        stations = kept

    _print_header(args.ckpt, args.start, args.end, threshold, thr_source,
                  len(stations))

    # ── scan ─────────────────────────────────────────────────────────────────
    # Always scan at threshold=0 to capture the full p_event trace for the
    # plot and for diagnosing why detections may be missing. Apply the real
    # threshold afterwards to determine actual detections.
    print(_c("[scan] running …", _DIM))
    all_windows, L = scan(
        client, inv, stations, model, T, args.target_sps,
        tuple(args.bandpass), args.start, args.end,
        args.step_s, 0.0, args.batch_windows, device,
        edge_features=edge_features, node_normalizer=node_normalizer,
        knn_k=args.knn_k,
        remove_response=not args.no_remove_response,
    )
    if args.detection_mode == "peaks":
        merged = _peak_detections(all_windows, threshold, args.min_sep_s,
                                  args.step_s, prominence=args.peak_prominence)
    else:
        detections = [w for w in all_windows if w[1] >= threshold]
        merged = merge_detections(detections, args.merge_gap)
    merged = _refine_onsets(merged, all_windows, L)

    p_max = max((w[1] for w in all_windows), default=0.0)
    mode_str = (f"peaks (min_sep={args.min_sep_s:.0f}s)"
               if args.detection_mode == "peaks"
               else f"threshold (merge_gap={args.merge_gap:.0f}s)")
    print(f"       {len(all_windows)} windows scanned  "
          f"·  max p_event = {p_max:.4f}  "
          f"·  threshold = {threshold:.4g}  ·  mode = {mode_str}  "
          f"→  {len(merged)} detections\n")

    if not all_windows:
        _diagnose_streams(client, inv, stations, args.start, args.end,
                          T / args.target_sps, args.target_sps,
                          args.bandpass, not args.no_remove_response,
                          edge_features, node_normalizer)

    # ── catalog comparison ────────────────────────────────────────────────────
    catalogs = []
    for spec in args.catalog:
        try:
            name, times = load_catalog(spec)
            # keep only events inside the scan window
            t0_f = float(UTCDateTime(args.start))
            t1_f = float(UTCDateTime(args.end))
            in_win = [t for t in times if t0_f <= t <= t1_f]
            catalogs.append((name, in_win))
            print(f"[cat] {name}: {len(in_win)} events in window "
                  f"(of {len(times)} total)")
        except Exception as e:
            print(f"{_c('[warn]', _YELL)} catalog {spec!r}: {e}")

    cat_report = None
    if catalogs and merged:
        # Build report; also record which detection indices were matched
        from obspy import UTCDateTime as _UTC
        cat_report = {"catalogs": {}, "n_new_candidates": 0}
        det_sorted = sorted(enumerate(merged), key=lambda x: x[1]["time"])
        matched_det_global = set()
        for cname, in_win in catalogs:
            matched_cat = 0
            missed = []
            matched_indices = []
            for ct in in_win:
                hit_idx = None
                for j, d in det_sorted:
                    if abs(d["time"] - ct) <= args.match_tol:
                        hit_idx = j
                        break
                    if d["time"] - ct > args.match_tol:
                        break
                if hit_idx is not None:
                    matched_cat += 1
                    matched_det_global.add(hit_idx)
                    matched_indices.append(hit_idx)
                else:
                    missed.append(str(_UTC(ct)))
            recall = matched_cat / max(len(in_win), 1)
            cat_report["catalogs"][cname] = {
                "n_events": len(in_win),
                "recalled": matched_cat,
                "recall": recall,
                "missed_times": missed[:200],
                "matched_det_indices": matched_indices,
            }
            n_matched = sum(1 for d in merged
                            if any(abs(d["time"] - ct) <= args.match_tol
                                   for ct in in_win))
            print(f"[cmp] {cname}: recall {recall:.0%} "
                  f"({matched_cat}/{len(in_win)} in window)")
        cat_report["n_new_candidates"] = sum(
            1 for j in range(len(merged)) if j not in matched_det_global)

    # ── per-station arrival times (pick_sequence head) ────────────────────────
    if args.picks and merged:
        print(_c(f"[picks] computing arrival times for {len(merged)} "
                 "detection(s) …", _DIM))
        n_with_picks = 0
        for d in merged:
            d["picks"] = _station_picks_for_detection(
                model, client, inv, stations, d, T, args.target_sps,
                args.bandpass, args.step_s, edge_features, node_normalizer,
                device, args.knn_k, not args.no_remove_response, False,
                args.pick_b_lo_frac, args.pick_b_hi_frac, args.pick_margin_s,
                args.pick_min_sep_s, args.pick_height, args.pick_sigma_scale)
            if d["picks"]:
                n_with_picks += 1
        if n_with_picks == 0:
            print(f"{_c('[warn]', _YELL)} --picks: no arrival times found -- "
                  f"the checkpoint likely has no 'pick_sequence' head "
                  f"(train with it in configs/default.yaml model.heads).")

    # ── physics-inversion classification (mdn_class_probs, source_physics) ────
    if args.classify_physics and merged:
        print(_c(f"[physics] classifying {len(merged)} detection(s) …", _DIM))
        n_with_physics = 0
        for d in merged:
            phys_out = classify_event(
                model, client, inv, stations, d, T, args.target_sps,
                tuple(args.bandpass), edge_features, node_normalizer, device,
                knn_k=args.knn_k, remove_response=not args.no_remove_response,
                zerophase=False, onset_frac=args.physics_onset_frac,
                n_mdn_samples=args.physics_mdn_samples)
            d.update(phys_out)
            if phys_out:
                n_with_physics += 1
        if n_with_physics == 0:
            print(f"{_c('[warn]', _YELL)} --classify-physics: nothing "
                  f"produced -- the checkpoint likely has none of "
                  f"source_physics/stf_params/mdn_posterior (train with "
                  f"them in configs/default.yaml model.heads).")

    # ── print results ─────────────────────────────────────────────────────────
    _print_table(merged, args.start, args.end, cat_report=cat_report)

    # ── optional timeline plot ────────────────────────────────────────────────
    if args.plot:
        _plot_timeline(all_windows, merged, args.start, args.end,
                       threshold, args.plot,
                       win_len_s=L,
                       catalogs=catalogs, match_tol_s=args.match_tol)

    # ── optional per-detection seismogram sections ────────────────────────────
    if args.sections_dir:
        sections_todo = list(merged)

        # Also section catalogued events that did NOT cross the detection
        # threshold -- these are exactly the "known event, but did the model
        # even see a sub-threshold bump?" cases that raw p_event numbers or
        # the timeline plot alone can't answer; seeing the waveform next to
        # the p_event context makes it visually checkable.
        if catalogs:
            matched_times = {d["time"] for d in merged}
            n_cat_sections = 0
            for cname, in_win in catalogs:
                for ct in in_win:
                    if any(abs(ct - mt) <= args.match_tol for mt in matched_times):
                        continue  # already covered by an above-threshold detection
                    nearest = min(all_windows, key=lambda w: abs(w[0] - ct),
                                 default=None)
                    if nearest is None:
                        continue
                    sections_todo.append({
                        "time": ct,
                        "class": f"cat_{cname}",
                        "p_event": nearest[1],
                        "n_windows": 1,
                        "stations": nearest[5],
                        "magnitude": None,
                    })
                    n_cat_sections += 1
            if n_cat_sections:
                print(f"[cat] +{n_cat_sections} sub-threshold catalog sections "
                      f"(tagged cat_<name>)")

        sections_todo.sort(key=lambda d: d["time"])
        if sections_todo:
            _plot_detection_sections(
                sections_todo, all_windows,
                client, inv, stations,
                L, args.target_sps, tuple(args.bandpass),
                args.sections_dir,
                remove_response=not args.no_remove_response,
                max_stations=(args.sections_max_stations
                             if args.sections_max_stations > 0 else None),
            )


if __name__ == "__main__":
    main()
