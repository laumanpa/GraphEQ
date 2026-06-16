"""Smoke tests: each script's main() must complete without raising."""
from __future__ import annotations

import os
import sys

import pytest

# Make src/ importable without an editable install
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def test_train_smoke(toy_dataset, tmp_path):
    from scripts.train import main

    ckpt = str(tmp_path / "model.pt")
    main([
        "--dataset-dir", toy_dataset,
        "--epochs", "2",
        "--batch-size", "2",
        "--emb-dim", "8",
        "--layers", "1",
        "--out", ckpt,
    ])
    assert os.path.exists(ckpt), "checkpoint not written"


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
def test_evaluate_smoke(toy_dataset, tmp_path):
    import torch
    from scripts.train import main as train_main
    from scripts.evaluate import main as eval_main

    ckpt = str(tmp_path / "model.pt")
    train_main([
        "--dataset-dir", toy_dataset,
        "--epochs", "2",
        "--batch-size", "2",
        "--emb-dim", "8",
        "--layers", "1",
        "--out", ckpt,
    ])

    out_dir = str(tmp_path / "eval")
    eval_main([
        "--ckpt", ckpt,
        "--dataset-dir", toy_dataset,
        "--out-dir", out_dir,
    ])
    assert os.path.exists(os.path.join(out_dir, "metrics.json"))


# ---------------------------------------------------------------------------
# generate_noise
# ---------------------------------------------------------------------------
def test_generate_noise_smoke(toy_dataset, tmp_path):
    from scripts.generate_noise import main

    out_dir = str(tmp_path / "noise_out")
    main([
        "--dataset-dir", toy_dataset,
        "--n-events", "3",
        "--out-dir", out_dir,
    ])
    # at least one new event file should appear
    files = [f for f in os.listdir(out_dir) if f.startswith("event_")]
    assert files, "no noise events written"


# ---------------------------------------------------------------------------
# generate_dataset and extract_noise require heavy optional deps (pyrocko /
# obspy) and real external resources — only run if the deps are present.
# ---------------------------------------------------------------------------
pyrocko = pytest.importorskip("pyrocko", reason="pyrocko not installed")


def test_generate_dataset_smoke(tmp_path):
    """Minimal invocation: will fail fast on a missing store, not on import."""
    from scripts.generate_dataset import main

    with pytest.raises(SystemExit) as exc:
        main([
            # store_id intentionally omitted → should exit with a usage error,
            # NOT an ImportError or AttributeError
            "--n-events", "1",
        ])
    assert exc.value.code != 0


obspy = pytest.importorskip("obspy", reason="obspy not installed")


def test_extract_noise_smoke(tmp_path):
    """Missing required args → usage error, not an import crash."""
    from scripts.extract_noise import main

    with pytest.raises(SystemExit) as exc:
        main([
            # sds_root / inventory / start / end intentionally omitted
        ])
    assert exc.value.code != 0
