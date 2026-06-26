"""Sliding-window detection scan + window clustering."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from ..data.io import collate_graphs
from ..data.schema import Graph, CLASSES, CLASS_TO_IDX
from .graph import build_inference_graph, knn_stations, is_trace_ok
from .io import load_window_streams


@torch.no_grad()
def infer_graphs(model, graphs: List[Graph], device: str
                  ) -> Tuple[np.ndarray, ...]:
    """Run model.forward on a batch of graphs.

    Returns
    -------
    ``(p_event, pred_class, mag_pred, mag_sigma)`` as numpy arrays of length
    ``len(graphs)``.  ``mag_pred`` / ``mag_sigma`` are filled with NaN if
    the model has no magnitude head.
    """
    b = collate_graphs(graphs)
    for k in ("x", "edge_index", "edge_attr", "y", "node_p", "node_mask",
              "node_amp", "mag", "mag_mask", "batch"):
        b[k] = b[k].to(device)
    outputs = model(b)
    logits = outputs["logits"]
    prob = torch.softmax(logits, dim=-1)
    p_event = (1.0 - prob[:, CLASS_TO_IDX["NOISE"]]).cpu().numpy()
    pred = logits.argmax(-1).cpu().numpy()

    mag_pred = outputs.get("mag_pred")
    mag_logvar = outputs.get("mag_logvar")
    if mag_pred is not None and mag_logvar is not None:
        mag_mu = mag_pred.cpu().numpy()
        mag_sig = torch.exp(0.5 * mag_logvar).cpu().numpy()
    else:
        n = p_event.size
        mag_mu = np.full(n, np.nan, dtype=np.float32)
        mag_sig = np.full(n, np.nan, dtype=np.float32)
    return p_event, pred, mag_mu, mag_sig


def scan(client, inv, stations: Dict[str, dict],
         model, T: int, target_sps: float,
         bandpass: Tuple[float, float],
         start: str, end: str, step_s: float,
         threshold: float, batch_windows: int, device: str,
         edge_features: List[str], node_normalizer: str,
         knn_k: int = 10,
         output_unit: str = "VEL", remove_response: bool = True,
         zerophase: bool = False,
         ) -> Tuple[List[Tuple], float]:
    """Sliding-window scan over a continuous time range.

    Iterates day-by-day to bound peak memory, applies the model in batches of
    ``batch_windows`` windows, and returns the list of raw detection tuples
    along with the window length L (seconds) for later clustering.

    Each detection tuple is ``(t_center, p_event, class_idx, mag_mu, mag_sig, stations)``.
    """
    from obspy import UTCDateTime

    L = T / target_sps           # window length [s]
    day = 86400.0
    detections: List[Tuple] = []
    t_day = float(UTCDateTime(start))
    t_end = float(UTCDateTime(end))
    dt = 1.0 / target_sps

    while t_day < t_end:
        d0 = t_day
        d1 = min(t_day + day, t_end)
        # Load with margin L so windows crossing the day boundary are complete
        streams = load_window_streams(
            client, inv, stations, d0, d1 + L, target_sps, bandpass,
            output_unit=output_unit,
            remove_response=remove_response, zerophase=zerophase)
        if streams:
            coords = {k: (stations[k]["lat"], stations[k]["lon"])
                      for k in streams}
            win_starts = np.arange(d0, d1, step_s)
            batch_graphs: List[Graph] = []
            batch_meta: List[Tuple[float, List[str]]] = []

            def flush():
                if not batch_graphs:
                    return
                pe, pred, mag_mu, mag_sig = infer_graphs(
                    model, batch_graphs, device)
                for k, (tc, stas) in enumerate(batch_meta):
                    if pe[k] >= threshold:
                        detections.append((tc, float(pe[k]), int(pred[k]),
                                           float(mag_mu[k]),
                                           float(mag_sig[k]), stas))
                batch_graphs.clear()
                batch_meta.clear()

            for w0 in win_starts:
                station_data: Dict[str, np.ndarray] = {}
                for key, comps in streams.items():
                    arrs = []
                    ok = True
                    for c in ("Z", "N", "E"):
                        seg = comps[c].slice(UTCDateTime(w0),
                                             UTCDateTime(w0 + L))
                        data = seg.data
                        if (np.ma.isMaskedArray(data)
                                and np.ma.is_masked(data)):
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

                # kNN selection: keep graph size in the training range
                station_data = knn_stations(
                    station_data,
                    {k_: coords[k_] for k_ in station_data}, k=knn_k)
                if len(station_data) < 2:
                    continue

                result = build_inference_graph(
                    station_data,
                    {k: coords[k] for k in station_data},
                    T, dt,
                    edge_features=edge_features,
                    node_normalizer=node_normalizer)
                if result is None:
                    continue
                g, stas = result
                batch_graphs.append(g)
                batch_meta.append((w0, stas))  # window start, not center
                if len(batch_graphs) >= batch_windows:
                    flush()
            flush()

        print(f"[scan] {UTCDateTime(d0)} - {UTCDateTime(d1)}: "
              f"{len(detections)} raw detections cumulative")
        t_day += day
    return detections, L


def merge_detections(detections: List[Tuple], merge_gap: float
                      ) -> List[Dict[str, Any]]:
    """Cluster temporally adjacent positive windows into single events.

    Within each cluster:
      * Class label = majority vote.
      * Magnitude = inverse-variance-weighted mean of per-window predictions,
        matching the heteroscedastic training loss.
      * Stations = union over the cluster.
    """
    if not detections:
        return []
    detections = sorted(detections, key=lambda d: d[0])
    clusters: List[List[Tuple]] = []
    cur = [detections[0]]
    for d in detections[1:]:
        if d[0] - cur[-1][0] <= merge_gap:
            cur.append(d)
        else:
            clusters.append(cur)
            cur = [d]
    clusters.append(cur)

    merged: List[Dict[str, Any]] = []
    for cl in clusters:
        best = max(cl, key=lambda d: d[1])   # highest p_event in cluster
        _tc, pe, _cls_idx, _mu, _sig, _stas = best
        # Use the onset (first window start) rather than the peak window as
        # the reported time.  cl is already sorted by time and each element
        # stores the window START (w0), so cl[0][0] is the earliest window
        # that fired — closest to the true P-arrival / event onset.
        tc = cl[0][0]
        cls_vote = Counter(d[2] for d in cl).most_common(1)[0][0]
        all_stas = sorted({s for d in cl for s in d[5]})

        mags = np.array([d[3] for d in cl], dtype=np.float32)
        sigs = np.array([d[4] for d in cl], dtype=np.float32)
        valid = np.isfinite(mags) & np.isfinite(sigs) & (sigs > 0)
        if valid.any():
            w = 1.0 / np.maximum(sigs[valid] ** 2, 1e-6)
            mag_cl = float((w * mags[valid]).sum() / w.sum())
            sig_cl = float(np.sqrt(1.0 / w.sum()))
        else:
            mag_cl = float("nan"); sig_cl = float("nan")
        merged.append({
            "time": float(tc), "p_event": float(pe),
            "class": CLASSES[cls_vote], "n_windows": len(cl),
            "magnitude": mag_cl, "magnitude_sigma": sig_cl,
            "stations": all_stas,
        })
    return merged
