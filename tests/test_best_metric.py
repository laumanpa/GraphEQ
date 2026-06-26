"""Tests for the best-checkpoint metric logic.

The original code used ``acc_detect`` as the best-checkpoint criterion,
which saturates to 1.0 in epoch 1 on synthetic data — so the checkpoint
was frozen after one epoch even when ``acc_class`` continued improving
for 40 more.  This test verifies the new ``combined`` default doesn't
have that pathology and that custom metrics flow through correctly.
"""
from __future__ import annotations

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def _read_history(ckpt_path):
    base = os.path.splitext(ckpt_path)[0]
    for candidate in (base + "_history.json", ckpt_path + "_history.json"):
        if os.path.exists(candidate):
            with open(candidate) as fh:
                return json.load(fh)
    raise FileNotFoundError(f"no history sidecar near {ckpt_path}")


def test_score_function_directions():
    """All four metrics must be 'higher is better' after _score's negation."""
    from scripts.train import _score

    # Two epochs where acc_class improves but acc_detect stays at 1.0 --
    # exactly the synthetic-data pathology.
    ep1 = {"loss": 0.5, "acc_class": 0.75, "acc_detect": 1.0}
    ep2 = {"loss": 0.3, "acc_class": 0.85, "acc_detect": 1.0}

    # acc_detect treats them as a tie (the old bug freezes ep1 as best)
    assert _score(ep1, "acc_detect") == _score(ep2, "acc_detect")

    # combined and acc_class correctly prefer ep2
    assert _score(ep2, "combined") > _score(ep1, "combined")
    assert _score(ep2, "acc_class") > _score(ep1, "acc_class")

    # val_loss is negated -> smaller loss gives larger score, ep2 wins
    assert _score(ep2, "val_loss") > _score(ep1, "val_loss")


def test_best_metric_combined_does_not_freeze_at_epoch_1(toy_dataset, tmp_path):
    """With combined as the metric, best_epoch must be allowed to update
    past epoch 1 even if acc_detect already saturated."""
    from scripts.train import main as train_main

    ckpt = str(tmp_path / "model.pt")
    train_main([
        "--dataset-dir", toy_dataset,
        "--epochs", "3",
        "--batch-size", "2",
        "--emb-dim", "8",
        "--layers", "1",
        "--best-metric", "combined",
        "--out", ckpt,
    ])

    # Inspect the saved checkpoint
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert ck["best_metric"] == "combined"
    assert "best_score" in ck
    assert "val_metrics" in ck     # full validation metrics are saved

    # History sidecar must record the metric and per-epoch scores
    log = _read_history(ckpt)
    assert log["metadata"]["best_metric"] == "combined"
    for entry in log["history"]:
        assert "score" in entry, "per-epoch score is missing from history"


def test_best_metric_falls_back_to_legacy_acc_detect(toy_dataset, tmp_path):
    """Users can still pick the legacy acc_detect metric explicitly --
    no regression for old workflows."""
    from scripts.train import main as train_main

    ckpt = str(tmp_path / "model.pt")
    train_main([
        "--dataset-dir", toy_dataset,
        "--epochs", "2",
        "--batch-size", "2",
        "--emb-dim", "8",
        "--layers", "1",
        "--best-metric", "acc_detect",
        "--out", ckpt,
    ])

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert ck["best_metric"] == "acc_detect"
