"""Load a trained checkpoint for inference, reconstructing graph schema.

The checkpoint written by ``scripts/train.py`` stores:

  * ``model``       state_dict
  * ``T``           window length in samples
  * ``classes``     class name list
  * ``args``        the relevant training-time configuration:
                    encoder, emb_dim, layers, heads, edge_features,
                    node_normalizer, loss_terms, use_wst, wst_*

This module reconstructs a ``SeismoGNN`` with exactly the same architecture
and returns it together with the graph-construction parameters that
inference needs (T, edge_features, node_normalizer).
"""
from __future__ import annotations

from typing import Tuple

import torch

from ..data.schema import CLASSES
from ..models.gnn import SeismoGNN
from .. import registry as _reg


def load_model_for_inference(
        ckpt_path: str, device: str
) -> Tuple[SeismoGNN, int, list, list, str]:
    """Load a checkpoint and return the model + graph-schema parameters.

    Returns
    -------
    model
        ``SeismoGNN`` in ``eval()`` mode on the requested device.
    T
        Window length (samples).
    classes
        Class name list (e.g. ``["NOISE", "VT", "LF", "DLF", "HYBRID"]``).
    edge_features
        Ordered list of registered edge-feature names used at training time.
    node_normalizer
        Name of the registered node normaliser used at training time.

    The graph-schema parameters MUST match training; otherwise edge tensors
    have the wrong shape and the message-passing MLPs would crash.
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ck.get("args", {})
    T_ck = int(ck.get("T", 3600))

    # Edge features and node normaliser: prefer the new registered-name
    # format; fall back to legacy use_coherence for old checkpoints.
    edge_features = a.get("edge_features")
    if edge_features is None:
        edge_features = (["geodesic", "coherence_cc"]
                         if a.get("use_coherence", False)
                         else ["geodesic"])
    node_normalizer = a.get("node_normalizer", "waveform_mad")
    edge_dim = _reg.total_dim("edge_feature", edge_features)

    # Heads: prefer registered head specs; fall back to legacy aux/mag flags.
    heads = a.get("heads")
    if heads is None:
        heads = [{"name": "classify"}]
        if a.get("aux_weight", 0.0) > 0 or a.get("aux_head", True):
            heads.append({"name": "p_onset"})
        if a.get("use_mag", False):
            heads.append({"name": "magnitude"})

    model = SeismoGNN(
        emb_dim=a.get("emb_dim", 64),
        n_layers=a.get("layers", 3),
        edge_dim=edge_dim,
        heads=heads,
        encoder=a.get("encoder", "wave"),
        use_wst=a.get("use_wst", False),
        wst_sampling_rate=a.get("wst_sampling_rate", 40.0),
        wst_n_samples=T_ck,
        wst_dim=a.get("wst_dim", 32),
        # "mean" for checkpoints saved before mp_aggregation existed --
        # matches how they were actually trained (see evaluate/metrics.py::load_model).
        mp_aggregation=a.get("mp_aggregation", "mean"),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    classes = ck.get("classes", CLASSES)
    return model, T_ck, classes, edge_features, node_normalizer
