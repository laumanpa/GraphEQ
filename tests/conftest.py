"""Shared pytest fixtures for GraphEQ tests."""
from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest


@pytest.fixture(scope="session")
def toy_dataset(tmp_path_factory):
    """Create a minimal synthetic dataset (5 events, 3 stations) for smoke tests."""
    d = tmp_path_factory.mktemp("toy_dataset")

    rng = np.random.default_rng(0)
    dt = np.float32(0.025)  # 40 Hz
    n_samples = 360          # 9-second window
    classes = ["NOISE", "VT", "LF", "DLF", "HYBRID"]

    catalog_path = d / "catalog.jsonl"
    with open(catalog_path, "w") as cat:
        for i, cls in enumerate(classes):
            eid = f"{i:06d}"
            n_sta = 3
            stations = []
            codes = []
            rows = []
            for j in range(n_sta):
                dist = 10000.0 + j * 5000.0
                az = j * 120.0
                lat = 50.40 + j * 0.05
                lon = 7.27 + j * 0.05
                sta = f"S{j:02d}"
                stations.append({"sta": sta, "lat": lat, "lon": lon,
                                  "dist_m": dist, "az_deg": az})
                for comp in "ZNE":
                    codes.append(f".{sta}..{comp}")
                    rows.append(rng.standard_normal(n_samples).astype(np.float32))

            data = np.stack(rows, axis=0)
            np.savez_compressed(
                d / f"event_{eid}.npz",
                data=data,
                channel_codes=np.array(codes),
                dt=dt,
                event_class=cls,
            )

            is_noise = cls == "NOISE"
            phases = {}
            for j, sta_m in enumerate(stations):
                tP = 1.5 + j * 0.3 if not is_noise else None
                phases[sta_m["sta"]] = {
                    "tP": tP, "tS": (tP + 1.0 if tP else None),
                    "dist_m": sta_m["dist_m"],
                }

            label = {
                "event_id": eid,
                "event_class": cls,
                "is_kinematic_resonance": cls in ("LF", "DLF", "HYBRID"),
                "depth_m": None if is_noise else 10000.0,
                "magnitude": None if is_noise else 1.0,
                "scalar_moment_Nm": None if is_noise else 1e12,
                "strike": None if is_noise else 90.0,
                "dip": None if is_noise else 45.0,
                "rake": None if is_noise else -90.0,
                "clvd_frac": None if is_noise else 0.1,
                "iso_frac": None if is_noise else 0.05,
                "stf": {"stf": "none"} if is_noise else {"stf": "triangular", "duration": 0.1},
                "snr_db": None if is_noise else 10.0,
                "bandpass_hz": [0.2, 20.0],
                "quantity": "velocity",
                "dt_s": float(dt),
                "n_channels": int(data.shape[0]),
                "n_samples": n_samples,
                "t_start_rel_source_s": None if is_noise else -1.5,
                "onset_frac": None if is_noise else 0.3,
                "stations": stations,
                "phases_rel_source_s": phases,
                "channel_codes": codes,
            }
            cat.write(json.dumps(label) + "\n")

    return str(d)
