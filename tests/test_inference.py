"""Inference unit tests.

These tests verify that:

  * ``build_inference_graph`` builds graphs with the same schema as training
    (so loaded checkpoints don't break on shape mismatch).
  * The Schema-invariant fields (node_amp, mag_valid, edge_attr.shape[1])
    are correctly populated even without phase/magnitude labels.
  * A trained model can be loaded via ``load_model_for_inference`` and
    invoked on inference graphs without crashing.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_inference_graph_schema_matches_training(toy_dataset):
    """An inference graph must have the same field types/shapes as a training
    graph built from the same waveforms."""
    from grapheq.data.io import build_graph
    from grapheq.inference.graph import build_inference_graph

    # Pick one event from the toy dataset, build a training-style graph,
    # and then build the same data via the inference API.
    import json
    catalog = {}
    with open(os.path.join(toy_dataset, "catalog.jsonl")) as fh:
        for line in fh:
            lab = json.loads(line)
            catalog[lab["event_id"]] = lab

    eid = next(iter(catalog))
    npz_path = os.path.join(toy_dataset, f"event_{eid}.npz")
    z = np.load(npz_path, allow_pickle=True)
    data = z["data"].astype(np.float32)
    codes = [str(c) for c in z["channel_codes"]]
    dt = float(z["dt"])
    label = catalog[eid]
    T = data.shape[1]

    # 1) Training graph (npz + label)
    g_train = build_graph(npz_path, label, T)
    assert g_train is not None

    # 2) Inference graph (in-memory arrays + coords)
    #    Rebuild the per-station arrays as the inference pipeline would
    by_sta = {}
    for i, code in enumerate(codes):
        sta = code.split(".")[1]
        by_sta.setdefault(sta, [None, None, None])
        comp = code.split(".")[-1]
        idx = {"Z": 0, "N": 1, "E": 2}[comp]
        by_sta[sta][idx] = data[i]
    station_data = {sta: np.stack(rows, 0).astype(np.float32)
                    for sta, rows in by_sta.items()
                    if all(r is not None for r in rows)}
    coords = {s["sta"]: (s["lat"], s["lon"]) for s in label["stations"]}

    result = build_inference_graph(station_data, coords, T, dt,
                                    edge_features=["geodesic"])
    assert result is not None
    g_inf, stas = result

    # Schema must match: same field shapes and dtypes
    assert g_train.x.shape == g_inf.x.shape, \
        f"x shape mismatch: {g_train.x.shape} vs {g_inf.x.shape}"
    assert g_train.edge_attr.shape[1] == g_inf.edge_attr.shape[1], \
        "edge_dim mismatch"
    assert g_train.node_amp.shape == g_inf.node_amp.shape
    # Inference has no magnitude label
    assert not g_inf.mag_valid
    assert np.isnan(g_inf.mag)


def test_inference_graph_with_coherence(toy_dataset):
    """Coherence edge features must add 4 floats per edge."""
    from grapheq.inference.graph import build_inference_graph

    import json
    catalog = {}
    with open(os.path.join(toy_dataset, "catalog.jsonl")) as fh:
        for line in fh:
            lab = json.loads(line)
            catalog[lab["event_id"]] = lab

    eid = next(iter(catalog))
    npz_path = os.path.join(toy_dataset, f"event_{eid}.npz")
    z = np.load(npz_path, allow_pickle=True)
    data = z["data"].astype(np.float32)
    codes = [str(c) for c in z["channel_codes"]]
    dt = float(z["dt"])
    label = catalog[eid]
    T = data.shape[1]

    by_sta = {}
    for i, code in enumerate(codes):
        sta = code.split(".")[1]
        by_sta.setdefault(sta, [None, None, None])
        comp = code.split(".")[-1]
        idx = {"Z": 0, "N": 1, "E": 2}[comp]
        by_sta[sta][idx] = data[i]
    station_data = {sta: np.stack(rows, 0).astype(np.float32)
                    for sta, rows in by_sta.items()
                    if all(r is not None for r in rows)}
    coords = {s["sta"]: (s["lat"], s["lon"]) for s in label["stations"]}

    g_geo = build_inference_graph(station_data, coords, T, dt,
                                   edge_features=["geodesic"])[0]
    g_coh = build_inference_graph(station_data, coords, T, dt,
                                   edge_features=["geodesic", "coherence_cc"])[0]
    assert g_geo.edge_attr.shape[1] == 3      # 3 geometry features
    assert g_coh.edge_attr.shape[1] == 7      # 3 + 4 coherence features


def test_load_model_and_infer(toy_dataset, tmp_path):
    """End-to-end: train a tiny model, load it via the inference loader,
    run on in-memory arrays without crashing."""
    from scripts.train import main as train_main
    from grapheq.inference import load_model_for_inference, infer_graphs
    from grapheq.inference.graph import build_inference_graph

    # Train a tiny model
    ckpt = str(tmp_path / "model.pt")
    train_main([
        "--dataset-dir", toy_dataset,
        "--epochs", "1",
        "--batch-size", "2",
        "--emb-dim", "8",
        "--layers", "1",
        "--out", ckpt,
    ])

    # Reload via the inference path
    model, T, classes, edge_features, node_normalizer = \
        load_model_for_inference(ckpt, device="cpu")
    assert "NOISE" in classes
    assert edge_features == ["geodesic"]
    assert node_normalizer == "waveform_mad"

    # Build an inference graph and run the model
    import json
    catalog = {}
    with open(os.path.join(toy_dataset, "catalog.jsonl")) as fh:
        for line in fh:
            lab = json.loads(line)
            catalog[lab["event_id"]] = lab
    eid = next(iter(catalog))
    z = np.load(os.path.join(toy_dataset, f"event_{eid}.npz"), allow_pickle=True)
    data = z["data"].astype(np.float32)
    codes = [str(c) for c in z["channel_codes"]]
    dt = float(z["dt"])
    label = catalog[eid]

    by_sta = {}
    for i, code in enumerate(codes):
        sta = code.split(".")[1]
        by_sta.setdefault(sta, [None, None, None])
        comp = code.split(".")[-1]
        idx = {"Z": 0, "N": 1, "E": 2}[comp]
        by_sta[sta][idx] = data[i]
    station_data = {sta: np.stack(rows, 0).astype(np.float32)
                    for sta, rows in by_sta.items()
                    if all(r is not None for r in rows)}
    coords = {s["sta"]: (s["lat"], s["lon"]) for s in label["stations"]}

    result = build_inference_graph(
        station_data, coords, T, dt,
        edge_features=edge_features, node_normalizer=node_normalizer)
    assert result is not None
    g, _stas = result

    # Run model on a single-graph batch
    p_event, pred, mag_mu, mag_sig = infer_graphs(model, [g], device="cpu")
    assert p_event.shape == (1,)
    assert 0.0 <= float(p_event[0]) <= 1.0
    assert 0 <= int(pred[0]) < len(classes)
