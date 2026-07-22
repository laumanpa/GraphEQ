"""Absolute-time pick stacking + moveout association (AP G).

Replaces window-clustering (``scan.merge_detections``) with a pipeline that
matches how the ``pick_sequence`` head actually represents onsets:

  1. ``scan_and_stack``    -- sliding-window scan collecting per-station,
                              per-bin (logit, offset, logvar) instead of
                              immediately clustering window-level detections.
  2. ``stack_station_traces`` -- median-stack overlapping windows' bins onto
                              one absolute-time grid per station.
  3. ``extract_picks``     -- peak-pick the stacked trace per station, with a
                              calibrated (aleatoric + epistemic) sigma.
  4. ``associate_picks``   -- group per-station picks into events via a
                              coarse constant-velocity grid search.

``scan.scan``/``scan.merge_detections`` are left untouched (still used by
``scripts/quickscan.py``); this module is the new path for ``scripts/detect.py``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..data.io import collate_graphs, T_PRIME_STRIDE
from ..data.schema import Graph, CLASS_TO_IDX, geodesic_dist_az
from .graph import build_inference_graph, knn_stations, is_trace_ok
from .io import load_window_streams

R_EARTH_KM = 6371.0


# ---------------------------------------------------------------------------
# 1. Sliding-window scan -> per-station raw (logit, offset, logvar) bins
# ---------------------------------------------------------------------------

def _run_batch(model, graphs: List[Graph], device: str):
    """Forward a batch of inference graphs; requires a pick_sequence head."""
    b = collate_graphs(graphs)
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.no_grad():
        outputs = model(b)
    logits = outputs["logits"]
    prob = torch.softmax(logits, dim=-1)
    p_event = (1.0 - prob[:, CLASS_TO_IDX["NOISE"]]).cpu().numpy()
    pred = logits.argmax(-1).cpu().numpy()
    pick_logit = outputs.get("pick_logit")
    pick_offset = outputs.get("pick_offset")
    pick_logvar = outputs.get("pick_logvar")
    if pick_logit is None:
        raise RuntimeError(
            "Model checkpoint has no pick_sequence head output -- "
            "scan_and_stack requires a model trained with the "
            "'pick_sequence' head (see configs/default.yaml model.heads).")
    return (p_event, pred, pick_logit.cpu().numpy(),
            pick_offset.cpu().numpy(), pick_logvar.cpu().numpy())


def scan_and_stack(client, inv, stations: Dict[str, dict],
                   model, T: int, target_sps: float,
                   bandpass: Tuple[float, float],
                   start: str, end: str, step_s: float,
                   threshold: float, batch_windows: int, device: str,
                   edge_features: List[str], node_normalizer: str,
                   knn_k: int = 10,
                   output_unit: str = "VEL", remove_response: bool = True,
                   zerophase: bool = False,
                   b_lo_frac: float = 0.10, b_hi_frac: float = 0.80,
                   return_raw_p_event: bool = False,
                   ):
    """Sliding-window scan that accumulates per-station pick_sequence bins
    instead of clustering window-level detections.

    Only windows with graph-level ``p_event >= threshold`` contribute (same
    detection gate as the legacy pipeline). Within a contributing window, only
    bins inside ``[b_lo_frac, b_hi_frac]`` of the window are kept: outside that
    range the model has never seen a true onset during training
    (``onset_frac_range`` in synthesis.GenConfig), so predictions there are
    extrapolated and unreliable -- keeping them is exactly what produces wide,
    biased detection peaks in the legacy fixed-window-clustering pipeline.

    A window that fails the ``threshold`` gate leaves NO trace anywhere --
    ``station_bins``/the later stacked "p" trace just has nothing at that
    time, indistinguishable from "never scanned". ``return_raw_p_event``
    recovers exactly that: the graph-level ``p_event`` of *every* scanned
    window, gated or not, for diagnosing whether a missed event was scored
    near-zero (a real miss) or just under threshold (a calibration/threshold
    choice) -- see ``inference.detect_events``'s same-named parameter.

    Returns
    -------
    station_bins
        ``{sta: [(w0, logit_bins, offset_bins, logvar_bins, b_lo), ...]}`` --
        one entry per contributing window per station.
    dt_bin
        Bin duration in seconds (``T_PRIME_STRIDE`` encoder-output bins).
    coords
        ``{sta: (lat, lon)}`` for every station seen (input to association).
    raw_p_event
        Only when ``return_raw_p_event=True``: ``[(t_center, p_event), ...]``
        for every scanned window regardless of threshold, sorted by time.
    """
    from obspy import UTCDateTime

    L = T / target_sps
    day = 86400.0
    dt = 1.0 / target_sps
    n_bins = T // T_PRIME_STRIDE
    dt_bin = dt * T_PRIME_STRIDE
    b_lo = int(b_lo_frac * n_bins)
    b_hi = int(b_hi_frac * n_bins)

    station_bins: Dict[str, list] = {}
    coords_seen: Dict[str, Tuple[float, float]] = {}
    raw_p_event: List[Tuple[float, float]] = []

    t_day = float(UTCDateTime(start))
    t_end = float(UTCDateTime(end))

    while t_day < t_end:
        d0 = t_day
        d1 = min(t_day + day, t_end)
        streams = load_window_streams(
            client, inv, stations, d0, d1 + L, target_sps, bandpass,
            output_unit=output_unit,
            remove_response=remove_response, zerophase=zerophase)
        if streams:
            coords = {k: (stations[k]["lat"], stations[k]["lon"])
                      for k in streams}
            coords_seen.update(coords)
            win_starts = np.arange(d0, d1, step_s)
            batch_graphs: List[Graph] = []
            batch_meta: List[Tuple[float, List[str]]] = []

            def flush():
                if not batch_graphs:
                    return
                p_event, _pred, logit, offset, logvar = _run_batch(
                    model, batch_graphs, device)
                node_off = 0
                for k, (w0, stas) in enumerate(batch_meta):
                    n_nodes = batch_graphs[k].x.size(0)
                    if return_raw_p_event:
                        raw_p_event.append((float(w0) + L / 2.0, float(p_event[k])))
                    if p_event[k] >= threshold:
                        sl = slice(node_off, node_off + n_nodes)
                        lg, of, lv = logit[sl], offset[sl], logvar[sl]
                        for i, sta in enumerate(stas):
                            station_bins.setdefault(sta, []).append(
                                (float(w0), lg[i, b_lo:b_hi], of[i, b_lo:b_hi],
                                 lv[i, b_lo:b_hi], b_lo))
                    node_off += n_nodes
                batch_graphs.clear()
                batch_meta.clear()

            for w0 in win_starts:
                station_data: Dict[str, np.ndarray] = {}
                for key, comps in streams.items():
                    arrs = []
                    ok = True
                    for c in ("Z", "N", "E"):
                        seg = comps[c].slice(UTCDateTime(w0), UTCDateTime(w0 + L))
                        data = seg.data
                        if (np.ma.isMaskedArray(data) and np.ma.is_masked(data)):
                            ok = False; break
                        data = np.asarray(data, dtype=np.float32)
                        if data.size < T:
                            ok = False; break
                        arrs.append(data[:T])
                    if ok:
                        arr3 = np.stack(arrs, 0)
                        if is_trace_ok(arr3):
                            station_data[key] = arr3
                if len(station_data) < 2:
                    continue

                station_data = knn_stations(
                    station_data, {k_: coords[k_] for k_ in station_data}, k=knn_k)
                if len(station_data) < 2:
                    continue

                result = build_inference_graph(
                    station_data, {k: coords[k] for k in station_data},
                    T, dt, edge_features=edge_features,
                    node_normalizer=node_normalizer)
                if result is None:
                    continue
                g, stas = result
                batch_graphs.append(g)
                batch_meta.append((w0, stas))
                if len(batch_graphs) >= batch_windows:
                    flush()
            flush()

        print(f"[stack] {UTCDateTime(d0)} - {UTCDateTime(d1)}: "
              f"{sum(len(v) for v in station_bins.values())} station-window "
              "contributions cumulative")
        t_day += day

    if return_raw_p_event:
        raw_p_event.sort(key=lambda x: x[0])
        return station_bins, dt_bin, coords_seen, raw_p_event
    return station_bins, dt_bin, coords_seen


# ---------------------------------------------------------------------------
# 2. Median-stack overlapping windows onto one absolute-time grid per station
# ---------------------------------------------------------------------------

def stack_station_traces(station_bins: Dict[str, list], dt_bin: float,
                         t0: float, t1: float) -> Dict[str, Dict[str, np.ndarray]]:
    """Median-stack per-station window contributions onto an absolute-time
    bin grid covering ``[t0, t1)``.

    Median (not mean) aggregation is robust against isolated false-fire
    windows; ``mad`` (median absolute deviation across overlapping windows at
    the same bin, scaled to a sigma-equivalent) is the epistemic-uncertainty
    component ``extract_picks`` combines with the model's own (aleatoric)
    ``logvar``.
    """
    n_global = max(int(np.ceil((t1 - t0) / dt_bin)), 1)
    result: Dict[str, Dict[str, np.ndarray]] = {}

    for sta, entries in station_bins.items():
        buckets_p: List[List[float]] = [[] for _ in range(n_global)]
        buckets_o: List[List[float]] = [[] for _ in range(n_global)]
        buckets_lv: List[List[float]] = [[] for _ in range(n_global)]

        for w0, logit_seg, offset_seg, logvar_seg, b_lo in entries:
            p_seg = 1.0 / (1.0 + np.exp(-logit_seg))
            t_bin0 = w0 + b_lo * dt_bin
            g0 = int(round((t_bin0 - t0) / dt_bin))
            for j in range(len(p_seg)):
                gi = g0 + j
                if 0 <= gi < n_global:
                    buckets_p[gi].append(float(p_seg[j]))
                    buckets_o[gi].append(float(offset_seg[j]))
                    buckets_lv[gi].append(float(logvar_seg[j]))

        p_stack = np.full(n_global, np.nan, dtype=np.float32)
        o_stack = np.full(n_global, np.nan, dtype=np.float32)
        lv_stack = np.full(n_global, np.nan, dtype=np.float32)
        mad_stack = np.full(n_global, np.nan, dtype=np.float32)
        for gi in range(n_global):
            if buckets_p[gi]:
                arr = np.array(buckets_p[gi])
                med = float(np.median(arr))
                p_stack[gi] = med
                mad_stack[gi] = float(np.median(np.abs(arr - med)) / 0.6745)
                o_stack[gi] = float(np.median(buckets_o[gi]))
                lv_stack[gi] = float(np.median(buckets_lv[gi]))

        result[sta] = {
            "t": t0 + np.arange(n_global) * dt_bin,
            "p": p_stack, "offset": o_stack, "logvar": lv_stack, "mad": mad_stack,
        }
    return result


# ---------------------------------------------------------------------------
# 3. Peak extraction with calibrated sigma
# ---------------------------------------------------------------------------

def extract_picks(stacked: Dict[str, Dict[str, np.ndarray]], dt_bin: float,
                  min_sep_s: float = 2.0, height: float = 0.5,
                  sigma_scale: float = 1.0
                  ) -> Dict[str, List[dict]]:
    """Peak-pick each station's stacked trace.

    ``min_sep_s`` replaces ``merge_gap`` from the legacy window-clustering
    pipeline -- it now operates at bin resolution (``dt_bin``) on genuine
    per-station picks rather than at ``step_s`` resolution on window
    clusters, so a sane default is ~2s, not ~30s.

    sigma combines:
      * aleatoric: ``exp(0.5*logvar) * dt_bin`` -- the head's own uncertainty.
      * epistemic: ``mad * dt_bin`` -- disagreement across overlapping windows.

    sigma_scale
        Post-hoc multiplier on the combined sigma. The model's raw sigma can
        be systematically overconfident (a reliability check with
        ``evaluate.metrics.pick_reliability`` on a labelled validation set
        will show this: observed coverage well below the diagonal). The
        proper fix is retraining with a larger ``sigma_label_bins``, but
        ``evaluate.metrics.fit_sigma_scale`` gives an immediately-usable
        scalar correction for an already-trained checkpoint -- pass its
        output here. Default 1.0 (no correction).
    """
    from scipy.signal import find_peaks

    picks: Dict[str, List[dict]] = {}
    distance = max(int(round(min_sep_s / dt_bin)), 1)
    for sta, s in stacked.items():
        p = np.nan_to_num(s["p"], nan=0.0)
        if p.size == 0:
            picks[sta] = []
            continue
        peaks, _ = find_peaks(p, height=height, distance=distance)
        entries = []
        for pk in peaks:
            offset = s["offset"][pk] if np.isfinite(s["offset"][pk]) else 0.0
            t_hat = float(s["t"][pk] + offset * dt_bin)
            logvar = s["logvar"][pk]
            sig_aleatoric = float(np.exp(0.5 * logvar) * dt_bin) if np.isfinite(logvar) else 0.0
            mad = s["mad"][pk]
            sig_epistemic = float(mad * dt_bin) if np.isfinite(mad) else 0.0
            sigma = sigma_scale * float(np.sqrt(sig_aleatoric ** 2 + sig_epistemic ** 2))
            entries.append({"t": t_hat, "sigma": sigma, "p": float(p[pk])})
        picks[sta] = entries
    return picks


# ---------------------------------------------------------------------------
# 4. Moveout-consistency association (coarse constant-velocity grid search)
# ---------------------------------------------------------------------------

def _travel_time_s(dist_km: float, depth_km: float, vp_kms: float) -> float:
    return float(np.hypot(dist_km, depth_km) / vp_kms)


def associate_picks(picks: Dict[str, List[dict]],
                    station_coords: Dict[str, Tuple[float, float]],
                    assoc_vp_kms: float = 6.0, sigma_mult: float = 2.0,
                    min_stations: int = 3,
                    grid_extent_km: float = 60.0, grid_step_km: float = 10.0,
                    depth_range_km: Tuple[float, float] = (0.0, 40.0),
                    depth_step_km: float = 10.0) -> List[dict]:
    """Group per-station picks into events by moveout consistency under a
    constant-velocity travel-time approximation.

    This is deliberately coarse -- there is no travel-time-table
    infrastructure elsewhere in this repo for real-data association, and
    building one is out of scope here. It is enough to replace fixed
    time-gap clustering (``merge_gap``) with residual-consistency grouping
    using the calibrated per-pick ``sigma`` from ``extract_picks``, which is
    the actual point of this pipeline (AP G's "the real win" per the plan).

    Greedy: repeatedly seed on the earliest unassigned pick, grid-search over
    (lat, lon, depth) for the hypothesis explaining the most picks within
    ``sigma_mult`` sigma, keep the best hypothesis with >= ``min_stations``
    matched stations, remove its picks, repeat.
    """
    all_picks = sorted(
        [(sta, e) for sta, entries in picks.items() for e in entries],
        key=lambda x: x[1]["t"])
    if len(all_picks) < min_stations:
        return []

    offsets_km = np.arange(-grid_extent_km, grid_extent_km + 1e-6, grid_step_km)
    depths_km = np.arange(depth_range_km[0], depth_range_km[1] + 1e-6, depth_step_km)

    events: List[dict] = []
    unassigned = list(range(len(all_picks)))

    while len(unassigned) >= min_stations:
        seed_i = unassigned[0]
        seed_sta, seed_entry = all_picks[seed_i]
        if seed_sta not in station_coords:
            unassigned = unassigned[1:]
            continue
        seed_lat, seed_lon = station_coords[seed_sta]

        best = None   # (n_matched, -resid_sum, lat, lon, depth_km, t0, {sta: (idx, resid)})
        for dn in offsets_km:
            for de in offsets_km:
                g_lat = seed_lat + np.degrees(dn / R_EARTH_KM)
                g_lon = seed_lon + np.degrees(
                    de / (R_EARTH_KM * np.cos(np.radians(seed_lat))))
                for depth_km in depths_km:
                    dist_seed_m, _ = geodesic_dist_az(g_lat, g_lon, seed_lat, seed_lon)
                    tt_seed = _travel_time_s(dist_seed_m / 1000.0, depth_km, assoc_vp_kms)
                    t0 = seed_entry["t"] - tt_seed

                    cand: Dict[str, Tuple[int, float]] = {}
                    for j in unassigned:
                        sta_j, e_j = all_picks[j]
                        if sta_j not in station_coords:
                            continue
                        lat_j, lon_j = station_coords[sta_j]
                        dist_m, _ = geodesic_dist_az(g_lat, g_lon, lat_j, lon_j)
                        tt_j = _travel_time_s(dist_m / 1000.0, depth_km, assoc_vp_kms)
                        resid = abs(e_j["t"] - (t0 + tt_j))
                        if resid <= sigma_mult * max(e_j["sigma"], 1e-3):
                            if sta_j not in cand or resid < cand[sta_j][1]:
                                cand[sta_j] = (j, resid)

                    if len(cand) >= min_stations:
                        resid_sum = sum(r for _, r in cand.values())
                        key = (len(cand), -resid_sum)
                        if best is None or key > best[0]:
                            best = (key, g_lat, g_lon, depth_km, t0, cand)

        if best is None:
            unassigned = unassigned[1:]
            continue

        _, g_lat, g_lon, depth_km, t0, cand = best
        picks_out = {sta_j: {"t": all_picks[j][1]["t"],
                             "sigma": all_picks[j][1]["sigma"],
                             "p": all_picks[j][1]["p"]}
                    for sta_j, (j, _r) in cand.items()}
        events.append({
            "time": float(t0), "lat": float(g_lat), "lon": float(g_lon),
            "depth_km": float(depth_km), "picks": picks_out,
            "n_stations": len(cand),
        })
        matched_idx = {j for j, _r in cand.values()}
        unassigned = [i for i in unassigned if i not in matched_idx]

    return sorted(events, key=lambda e: e["time"])


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def detect_events(client, inv, stations: Dict[str, dict], model,
                  T: int, target_sps: float, bandpass: Tuple[float, float],
                  start: str, end: str, step_s: float, threshold: float,
                  batch_windows: int, device: str,
                  edge_features: List[str], node_normalizer: str,
                  knn_k: int = 10, output_unit: str = "VEL",
                  remove_response: bool = True, zerophase: bool = False,
                  b_lo_frac: float = 0.10, b_hi_frac: float = 0.80,
                  min_sep_s: float = 2.0, pick_height: float = 0.5,
                  sigma_scale: float = 1.0,
                  assoc_vp_kms: float = 6.0, sigma_mult: float = 2.0,
                  min_stations: int = 3,
                  classify_physics: bool = False, onset_frac: float = 0.30,
                  n_mdn_samples: int = 4000,
                  return_raw_p_event: bool = False,
                  ):
    """Full G1-G4 pipeline: scan+stack -> extract -> associate.

    sigma_scale
        Post-hoc pick-sigma correction -- see ``extract_picks``. Fit with
        ``evaluate.metrics.fit_sigma_scale`` on a labelled validation set if
        a ``pick_reliability`` check shows the raw sigma is overconfident.

    classify_physics
        If True, run ``physics.classify_event`` on each associated event --
        one extra small window build + forward pass per event (not per
        scanned window), attaching ``class_probs``/``mdn_class_probs``/
        ``source_physics``/``stf_params`` to the event dict wherever the
        checkpoint has the corresponding head. See ``physics.classify_event``
        for why ``mdn_class_probs`` (derived from the inverted continuous
        source parameters) is preferred over the ``classify`` head's
        ``class_probs`` for typing.

    return_raw_p_event
        If True, also return the graph-level ``p_event`` of every scanned
        window (gated or not) -- see ``scan_and_stack``'s same-named
        parameter. Off by default: purely additive, kept opt-in so existing
        ``events, stacked = detect_events(...)`` call sites (scripts/detect.py,
        scripts/quickscan.py) don't need to change.

    Returns ``(events, stacked)`` -- ``events`` in the G4 output format
    (``{"time", "lat", "lon", "depth_km", "picks": {...}, "n_stations"}``,
    plus the ``classify_physics`` keys above when requested), ``stacked``
    the per-station stacked traces (debug artefact -- save as ``.npz`` if
    wanted). ``(events, stacked, raw_p_event)`` when ``return_raw_p_event=True``.
    """
    from obspy import UTCDateTime

    _scan_result = scan_and_stack(
        client, inv, stations, model, T, target_sps, bandpass,
        start, end, step_s, threshold, batch_windows, device,
        edge_features, node_normalizer, knn_k=knn_k,
        output_unit=output_unit, remove_response=remove_response,
        zerophase=zerophase, b_lo_frac=b_lo_frac, b_hi_frac=b_hi_frac,
        return_raw_p_event=return_raw_p_event)
    if return_raw_p_event:
        station_bins, dt_bin, coords, raw_p_event = _scan_result
    else:
        station_bins, dt_bin, coords = _scan_result

    t0, t1 = float(UTCDateTime(start)), float(UTCDateTime(end))
    stacked = stack_station_traces(station_bins, dt_bin, t0, t1)
    picks = extract_picks(stacked, dt_bin, min_sep_s=min_sep_s, height=pick_height,
                          sigma_scale=sigma_scale)
    events = associate_picks(picks, coords, assoc_vp_kms=assoc_vp_kms,
                             sigma_mult=sigma_mult, min_stations=min_stations)

    if classify_physics and events:
        from .physics import classify_event
        for ev in events:
            ev.update(classify_event(
                model, client, inv, stations, ev, T, target_sps, bandpass,
                edge_features, node_normalizer, device, knn_k=knn_k,
                remove_response=remove_response, zerophase=zerophase,
                onset_frac=onset_frac, n_mdn_samples=n_mdn_samples))

    if return_raw_p_event:
        return events, stacked, raw_p_event
    return events, stacked
