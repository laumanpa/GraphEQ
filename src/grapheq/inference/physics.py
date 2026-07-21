"""Per-detection physics-inversion classification.

Builds a single representative inference graph for an already-found
detection and reads off the model's ``source_physics``/``stf_params``/
``mdn_posterior`` head outputs, if present -- the "classification without a
classifier" path from ``evaluate.posterior.mdn_class_posterior``: instead of
trusting the ``classify`` head's discrete 5-way softmax (which can learn a
shortcut unrelated to the physics), derive class probabilities by
integrating the model's own continuous source-parameter posterior over
class-specific physical regions (depth, CLVD/ISO, STF shape).

Gracefully degrades: any head not present in the checkpoint is simply
omitted from the returned dict, so ``classify_event`` can be called
unconditionally regardless of which heads a given checkpoint has.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from ..data.io import collate_graphs
from ..data.schema import CLASSES
from ..evaluate.posterior import mdn_class_posterior_np, CLASS_ORDER
from .graph import build_inference_graph, knn_stations, is_trace_ok
from .io import load_window_streams


@torch.no_grad()
def classify_event(model, client, inv, stations: Dict[str, dict], event: dict,
                   T: int, target_sps: float, bandpass: Tuple[float, float],
                   edge_features: List[str], node_normalizer: str, device: str,
                   knn_k: int = 10, remove_response: bool = True,
                   zerophase: bool = False, onset_frac: float = 0.30,
                   n_mdn_samples: int = 4000) -> dict:
    """Build one window for ``event`` and read off the physics/MDN heads.

    ``onset_frac`` places ``event["time"]`` at this fraction into the built
    window -- matching the convention every head here was trained under
    (``synthesis.GenConfig.onset_frac_range``); a value outside that trained
    range would put the event where the model has never seen one.

    Returns a dict with whichever of these keys the checkpoint's heads
    support (silently omitted, not an error, if a head is absent):

      ``class_probs``      ``{cls: prob}`` from the classify head (softmax) --
                            kept as an independent cross-check.
      ``mdn_class_probs``  ``{cls: prob}`` from the MDN posterior (Eq. 17),
                            the physics-derived classification.
      ``source_physics``   ``{"depth_km", "clvd", "iso"}`` point estimates.
      ``stf_params``       ``{"fc_hz", "n_falloff", "dur_s", "centroid_hz",
                            "complexity"}`` point estimates.

    Returns ``{}`` if fewer than 2 stations have usable data for this window.
    """
    from obspy import UTCDateTime

    win_s = T / target_sps
    dt = 1.0 / target_sps
    w0 = event["time"] - onset_frac * win_s
    w1 = w0 + win_s

    streams = load_window_streams(
        client, inv, stations, w0, w1, target_sps, bandpass,
        remove_response=remove_response, zerophase=zerophase)
    if not streams:
        return {}
    coords = {k: (stations[k]["lat"], stations[k]["lon"]) for k in streams}

    station_data: Dict[str, np.ndarray] = {}
    for key, comps in streams.items():
        arrs = []
        ok = True
        for c in ("Z", "N", "E"):
            seg = comps[c].slice(UTCDateTime(w0), UTCDateTime(w1))
            data = seg.data
            if np.ma.isMaskedArray(data) and np.ma.is_masked(data):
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
        return {}

    station_data = knn_stations(
        station_data, {k: coords[k] for k in station_data}, k=knn_k)
    if len(station_data) < 2:
        return {}

    result = build_inference_graph(
        station_data, {k: coords[k] for k in station_data}, T, dt,
        edge_features=edge_features, node_normalizer=node_normalizer)
    if result is None:
        return {}
    g, _stas = result

    b = collate_graphs([g])
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    outputs = model(b)

    out: dict = {}

    logits = outputs.get("logits")
    if logits is not None:
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        out["class_probs"] = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

    mdn_pi = outputs.get("mdn_pi")
    mdn_mu = outputs.get("mdn_mu")
    mdn_logvar = outputs.get("mdn_logvar")
    if mdn_pi is not None and mdn_mu is not None and mdn_logvar is not None:
        probs = mdn_class_posterior_np(
            mdn_pi.cpu().numpy(), mdn_mu.cpu().numpy(), mdn_logvar.cpu().numpy(),
            n_samples=n_mdn_samples)[0]
        out["mdn_class_probs"] = {CLASS_ORDER[i]: float(probs[i])
                                  for i in range(len(CLASS_ORDER))}

    # Inversions mirror data/io.py::build_graph_from_arrays's collate targets:
    # src_params = [log10_depth_km, clvd_frac, iso_frac]; stf_params =
    # [log10_fc, n_falloff, log10_dur, log10_centroid, complexity_logit].
    src_pred = outputs.get("src_pred")
    if src_pred is not None:
        p = src_pred[0].cpu().numpy()
        src_logvar = outputs.get("src_logvar")
        sp = {
            "depth_km": float(10.0 ** p[0]),
            "clvd": float(np.clip(p[1], 0.0, 1.0)),
            "iso": float(np.clip(p[2], 0.0, 1.0)),
        }
        if src_logvar is not None:
            sp["depth_km_sigma_log10"] = float(np.exp(0.5 * src_logvar[0, 0].item()))
        out["source_physics"] = sp

    stf_pred = outputs.get("stf_pred")
    if stf_pred is not None:
        p = stf_pred[0].cpu().numpy()
        out["stf_params"] = {
            "fc_hz": float(10.0 ** p[0]),
            "n_falloff": float(p[1]),
            "dur_s": float(10.0 ** p[2]),
            "centroid_hz": float(10.0 ** p[3]),
            "complexity": float(1.0 / (1.0 + np.exp(-p[4]))),
        }

    return out
