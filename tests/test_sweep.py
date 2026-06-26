"""End-to-end sweep test: 2 trials on the toy dataset.

Verifies the orchestrator behaviour without invoking real-data inference:
  * Trial config materialisation (deep_merge of overrides)
  * Subprocess isolation (each trial in its own process)
  * Results aggregation (training summary + evaluation summary)
  * Resume on re-run (skipped status)
  * Markdown report generation
"""
from __future__ import annotations

import json
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_sweep_two_trials_end_to_end(toy_dataset, tmp_path, monkeypatch):
    """Run a 2-trial sweep on the toy dataset and verify outputs."""
    from scripts.sweep import main as sweep_main

    # Build a tiny sweep spec inline so the test doesn't depend on a
    # particular configs/ file format
    out_dir = str(tmp_path / "sweep_out")
    spec_path = str(tmp_path / "sweep.yaml")
    spec = {
        "sweep": {
            "out_dir": out_dir,
            "dataset_dir": toy_dataset,
            "val_dataset_dir": toy_dataset,
            "epochs": 1,
            "device": "cpu",
            "seed": 0,
            "jobs": 1,
            "target_fpr": 0.5,
            "objective": "combined",
        },
        "trials": [
            {
                "name": "tiny_a",
                "overrides": {
                    "model": {"emb_dim": 8, "layers": 1},
                    "training": {"batch_size": 2, "epochs": 1},
                },
            },
            {
                "name": "tiny_b",
                "overrides": {
                    "model": {"emb_dim": 16, "layers": 1},
                    "training": {"batch_size": 2, "epochs": 1},
                },
            },
        ],
    }
    with open(spec_path, "w") as fh:
        yaml.safe_dump(spec, fh)

    sweep_main(["--config", spec_path])

    # Both trials produced a checkpoint and an eval/metrics.json
    for name in ("tiny_a", "tiny_b"):
        d = os.path.join(out_dir, name)
        assert os.path.isfile(os.path.join(d, "config.yaml")), \
            f"trial config not materialised for {name}"
        assert os.path.isfile(os.path.join(d, "model.pt")), \
            f"checkpoint missing for {name}"
        assert os.path.isfile(os.path.join(d, "eval", "metrics.json")), \
            f"eval metrics missing for {name}"
        assert os.path.isfile(os.path.join(d, "train.log"))
        assert os.path.isfile(os.path.join(d, "eval.log"))

    # Master report files
    results_json = os.path.join(out_dir, "sweep_results.json")
    report_md = os.path.join(out_dir, "sweep_report.md")
    assert os.path.isfile(results_json)
    assert os.path.isfile(report_md)

    with open(results_json) as fh:
        master = json.load(fh)
    assert master["n_trials"] == 2
    assert master["objective"] == "combined"
    names = {r["name"] for r in master["results"]}
    assert names == {"tiny_a", "tiny_b"}
    for r in master["results"]:
        # Training summary should be populated (read from history JSON)
        assert r["training"] is not None
        assert "best_epoch" in r["training"]
        # Evaluation summary should be populated (read from metrics.json)
        assert r["evaluation"] is not None
        assert "average_precision" in r["evaluation"]

    # Report contains both trial names
    with open(report_md) as fh:
        md = fh.read()
    assert "tiny_a" in md
    assert "tiny_b" in md
    assert "| # | trial |" in md


def test_sweep_resume_skips_completed_trials(toy_dataset, tmp_path):
    """Second invocation must mark already-finished trials as skipped."""
    from scripts.sweep import main as sweep_main

    out_dir = str(tmp_path / "sweep_resume")
    spec_path = str(tmp_path / "sweep.yaml")
    spec = {
        "sweep": {
            "out_dir": out_dir,
            "dataset_dir": toy_dataset,
            "val_dataset_dir": toy_dataset,
            "epochs": 1,
            "device": "cpu",
            "seed": 0,
            "target_fpr": 0.5,
        },
        "trials": [
            {"name": "only_one", "overrides": {
                "model": {"emb_dim": 8, "layers": 1},
                "training": {"batch_size": 2, "epochs": 1},
            }},
        ],
    }
    with open(spec_path, "w") as fh:
        yaml.safe_dump(spec, fh)

    # First run: trains and evaluates
    sweep_main(["--config", spec_path])
    ckpt = os.path.join(out_dir, "only_one", "model.pt")
    metrics = os.path.join(out_dir, "only_one", "eval", "metrics.json")
    assert os.path.isfile(ckpt)
    assert os.path.isfile(metrics)
    mtime_ckpt = os.path.getmtime(ckpt)

    # Second run: should not retrain or re-evaluate
    sweep_main(["--config", spec_path])
    # ckpt mtime unchanged -> we didn't retrain
    assert os.path.getmtime(ckpt) == mtime_ckpt

    with open(os.path.join(out_dir, "sweep_results.json")) as fh:
        master = json.load(fh)
    assert master["results"][0]["status"].startswith("skipped")


def test_sweep_dry_run(toy_dataset, tmp_path, capsys):
    """--dry-run materialises configs but doesn't train."""
    from scripts.sweep import main as sweep_main

    out_dir = str(tmp_path / "sweep_dry")
    spec_path = str(tmp_path / "sweep.yaml")
    spec = {
        "sweep": {"out_dir": out_dir, "dataset_dir": toy_dataset,
                  "val_dataset_dir": toy_dataset, "epochs": 1},
        "trials": [{"name": "t1", "overrides": {}},
                   {"name": "t2", "overrides": {}}],
    }
    with open(spec_path, "w") as fh:
        yaml.safe_dump(spec, fh)

    sweep_main(["--config", spec_path, "--dry-run"])

    # No checkpoints, but trial configs were materialised
    for name in ("t1", "t2"):
        assert os.path.isfile(os.path.join(out_dir, name, "config.yaml"))
        assert not os.path.isfile(os.path.join(out_dir, name, "model.pt"))

    out = capsys.readouterr().out
    assert "dry-run" in out
    assert "t1" in out and "t2" in out


def test_sweep_filter_with_only_flag(toy_dataset, tmp_path):
    """--only prefix filters which trials run."""
    from scripts.sweep import main as sweep_main

    out_dir = str(tmp_path / "sweep_only")
    spec_path = str(tmp_path / "sweep.yaml")
    spec = {
        "sweep": {"out_dir": out_dir, "dataset_dir": toy_dataset,
                  "val_dataset_dir": toy_dataset, "epochs": 1,
                  "device": "cpu", "target_fpr": 0.5},
        "trials": [
            {"name": "alpha_1", "overrides": {
                "model": {"emb_dim": 8, "layers": 1},
                "training": {"batch_size": 2, "epochs": 1}}},
            {"name": "beta_1", "overrides": {
                "model": {"emb_dim": 8, "layers": 1},
                "training": {"batch_size": 2, "epochs": 1}}},
        ],
    }
    with open(spec_path, "w") as fh:
        yaml.safe_dump(spec, fh)

    sweep_main(["--config", spec_path, "--only", "alpha"])
    # alpha_1 was run, beta_1 was filtered out
    assert os.path.isfile(os.path.join(out_dir, "alpha_1", "model.pt"))
    assert not os.path.isdir(os.path.join(out_dir, "beta_1")) or \
           not os.path.isfile(os.path.join(out_dir, "beta_1", "model.pt"))


def test_phase2_generator_is_deterministic(tmp_path):
    """Same seed -> identical YAML output."""
    from scripts.sweep_gen_phase2 import main as gen_main

    out1 = str(tmp_path / "p2_a.yaml")
    out2 = str(tmp_path / "p2_b.yaml")
    sys.argv = ["sweep_gen_phase2", "--n-trials", "8", "--seed", "42",
                "--best-trial-from-phase1", "001_coh", "--out", out1]
    gen_main()
    sys.argv = ["sweep_gen_phase2", "--n-trials", "8", "--seed", "42",
                "--best-trial-from-phase1", "001_coh", "--out", out2]
    gen_main()

    with open(out1) as f:
        a = f.read()
    with open(out2) as f:
        b = f.read()
    assert a == b, "generator is not deterministic for the same seed"

    # Different seed -> different output
    out3 = str(tmp_path / "p2_c.yaml")
    sys.argv = ["sweep_gen_phase2", "--n-trials", "8", "--seed", "99",
                "--best-trial-from-phase1", "001_coh", "--out", out3]
    gen_main()
    with open(out3) as f:
        c = f.read()
    assert a != c, "different seed should produce different trials"
