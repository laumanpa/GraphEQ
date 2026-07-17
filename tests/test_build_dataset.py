"""Smoke tests for the unified one-step dataset builder (build_dataset.py).

These exercise only the orchestration/validation layer — argument parsing,
config resolution, stage toggling, and the dry-run plan — none of which needs
pyrocko/obspy.  The heavy per-stage work (extract_noise, generate_dataset,
generate_real_noise_graphs) is covered where those deps are available.
"""
from __future__ import annotations

import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "src"))


def test_build_dataset_dry_run_completes():
    """--dry-run with the template config prints the plan and never raises,
    even though every required field is unset (it reports WOULD FAIL instead)."""
    from scripts.build_dataset import main

    # Must not raise: dry-run downgrades missing-required errors to warnings.
    main(["--dry-run"])


def test_build_dataset_dry_run_all_stages_skipped():
    from scripts.build_dataset import main

    main(["--dry-run", "--skip-extract", "--skip-events", "--skip-noise"])


def test_build_dataset_missing_store_id_errors(tmp_path):
    """A real (non-dry) run with events enabled but no store_id must exit with
    a usage error *before* importing pyrocko — pure validation, no heavy deps."""
    from scripts.build_dataset import main

    with pytest.raises(SystemExit) as exc:
        main(["--skip-extract", "--skip-noise", "--out", str(tmp_path / "ds")])
    assert exc.value.code != 0


def test_build_dataset_infer_T_dt(tmp_path):
    """_infer_T_dt reads (T, dt) from a generated event .npz, ignoring noise
    files — this is how the NOISE stage stays consistent with the events."""
    import numpy as np
    from scripts.build_dataset import _infer_T_dt

    assert _infer_T_dt(str(tmp_path)) is None  # nothing there yet

    np.savez_compressed(tmp_path / "event_000000.npz",
                        data=np.zeros((9, 3600), np.float32),
                        channel_codes=np.array([".S00..Z"]),
                        dt=np.float32(0.025), event_class="VT")
    # A noise file with a different length must be ignored by the inference.
    np.savez_compressed(tmp_path / "event_realnoise_000000.npz",
                        data=np.zeros((9, 1234), np.float32),
                        channel_codes=np.array([".S00..Z"]),
                        dt=np.float32(0.025), event_class="NOISE")

    T, dt = _infer_T_dt(str(tmp_path))
    assert T == 3600
    assert abs(dt - 0.025) < 1e-9
