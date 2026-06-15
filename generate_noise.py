#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_noise.py
=================

Erzeugt reine Rausch-Graphen als Negativklasse fuer den GNN-Detektor, im
*exakt gleichen Format* wie der Event-Generator (dlf_lf_waveform_generator.py):

    event_<id>.npz : data (n_channels x n_samples) float32, channel_codes,
                     dt, event_class="NOISE"
    catalog.jsonl  : eine JSON-Zeile je Event mit event_class, stations
                     (sta/lat/lon/dist_m/az_deg), leeren Phasen, snr_db=None

Noise braucht KEINEN GF-Store. Geometrie- und Aufzeichnungsparameter werden
aus dem bestehenden Event-Datensatz uebernommen (gen_config.json + ein
Beispiel-Event), damit keine triviale Trennbarkeit (Stationszahl,
Fensterlaenge, dt) entsteht.

Aufruf
------
  python generate_noise.py --dataset-dir ./synthetic_dataset \
      --n-events 500 --seed 7
  # haengt event_noise_*.npz an und ergaenzt catalog.jsonl um NOISE-Zeilen
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Tuple

import numpy as np

R_EARTH = 6371000.0


def colored_noise(n: int, dt: float, exponent: float, rng) -> np.ndarray:
    """1/f**exponent-Rauschen (0=weiss, ~1=rot), Einheits-Std."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=dt)
    scale = np.ones_like(freqs)
    nz = freqs > 0
    scale[nz] = 1.0 / np.power(freqs[nz], exponent / 2.0)
    noisy = np.fft.irfft(spec * scale, n=n)
    std = noisy.std()
    return (noisy / std if std > 0 else noisy).astype(np.float32)


def ne_to_latlon(lat0: float, lon0: float, north_m: float,
                 east_m: float) -> Tuple[float, float]:
    """Einfache equirectangular Naeherung (fuer lokale Distanzen ausreichend)."""
    lat = lat0 + np.rad2deg(north_m / R_EARTH)
    lon = lon0 + np.rad2deg(east_m / (R_EARTH * np.cos(np.deg2rad(lat0))))
    return float(lat), float(lon)


def infer_template(dataset_dir: str):
    """dt, n_samples, Komponenten + Geometrieparameter aus dem Event-Datensatz."""
    # gen_config (falls vorhanden) -> Geometrie/Fenster
    cfg = {}
    cfg_path = os.path.join(dataset_dir, "gen_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            cfg = json.load(fh).get("config", {})

    # ein Beispiel-Event -> dt, n_samples, Komponentenreihenfolge
    sample = None
    for p in sorted(glob.glob(os.path.join(dataset_dir, "event_*.npz"))):
        if "noise" in os.path.basename(p):
            continue
        sample = p
        break
    if sample is None:
        raise SystemExit(
            f"Keine Event-.npz in {dataset_dir} gefunden - erst Events erzeugen.")

    z = np.load(sample, allow_pickle=True)
    dt = float(z["dt"])
    n_samples = int(z["data"].shape[1])
    codes = [str(c) for c in z["channel_codes"]]
    comps = []
    for c in codes:                       # ".S00..Z" -> 'Z'
        comp = c.split(".")[-1]
        if comp not in comps:
            comps.append(comp)
    channels = "".join(comps) if comps else cfg.get("channels", "ZNE")

    lat0 = float(cfg.get("lat0", 50.40))
    lon0 = float(cfg.get("lon0", 7.27))
    n_stations = tuple(cfg.get("n_stations", [5, 12]))
    dist_range = tuple(cfg.get("dist_range_m", [3000.0, 60000.0]))
    noise_exp = float(cfg.get("noise_color_exponent", 1.0))
    return dict(dt=dt, n_samples=n_samples, channels=channels, lat0=lat0,
                lon0=lon0, n_stations=n_stations, dist_range=dist_range,
                noise_exp=noise_exp)


def make_noise_event(tpl, rng):
    n_sta = int(rng.integers(tpl["n_stations"][0], tpl["n_stations"][1] + 1))
    stations, data_rows, codes = [], [], []
    for i in range(n_sta):
        dist = float(rng.uniform(*tpl["dist_range"]))
        az = float(rng.uniform(0.0, 360.0))
        north = dist * np.cos(np.deg2rad(az))
        east = dist * np.sin(np.deg2rad(az))
        lat, lon = ne_to_latlon(tpl["lat0"], tpl["lon0"], north, east)
        sta = "S%02d" % i
        stations.append({"sta": sta, "lat": lat, "lon": lon,
                         "dist_m": dist, "az_deg": az})
        # leichte, stations-individuelle Rauschamplitude (nach Norm egal,
        # aber realistischer); pro Komponente eigenes Rauschen
        amp = float(10.0 ** rng.uniform(-1.0, 1.0))
        for cha in tpl["channels"]:
            nz = amp * colored_noise(tpl["n_samples"], tpl["dt"],
                                     tpl["noise_exp"], rng)
            data_rows.append(nz)
            codes.append(f".{sta}..{cha}")
    data = np.stack(data_rows, axis=0).astype(np.float32)
    return data, codes, stations


def main(argv=None):
    p = argparse.ArgumentParser(description="Pure-Noise-Graph-Generator (GNN-Negativklasse).")
    p.add_argument("--dataset-dir", required=True,
                   help="Verzeichnis mit den Event-.npz (wird ergaenzt).")
    p.add_argument("--n-events", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=None,
                   help="Zielverzeichnis (Default: dataset-dir).")
    args = p.parse_args(argv)

    out_dir = args.out_dir or args.dataset_dir
    os.makedirs(out_dir, exist_ok=True)
    tpl = infer_template(args.dataset_dir)
    print(f"[info] Template: dt={tpl['dt']}s, n_samples={tpl['n_samples']}, "
          f"channels={tpl['channels']}, stations={tpl['n_stations']}")

    rng = np.random.default_rng(args.seed)
    cat_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0
    with open(cat_path, "a") as cat:
        for i in range(args.n_events):
            eid = f"noise_{i:06d}"
            data, codes, stations = make_noise_event(tpl, rng)
            np.savez_compressed(
                os.path.join(out_dir, f"event_{eid}.npz"),
                data=data, channel_codes=np.array(codes),
                dt=np.float32(tpl["dt"]), event_class="NOISE")
            label = {
                "event_id": eid,
                "event_class": "NOISE",
                "is_kinematic_resonance": False,
                "depth_m": None, "magnitude": None, "scalar_moment_Nm": None,
                "strike": None, "dip": None, "rake": None,
                "clvd_frac": None, "iso_frac": None,
                "stf": {"stf": "none"},
                "snr_db": None,
                "quantity": None,
                "dt_s": float(tpl["dt"]),
                "n_channels": int(data.shape[0]),
                "n_samples": int(data.shape[1]),
                "t_start_rel_source_s": None,
                "stations": stations,
                "phases_rel_source_s": {},
                "channel_codes": codes,
            }
            cat.write(json.dumps(label) + "\n")
            n_ok += 1
            if (i + 1) % 50 == 0:
                print(f"[info] {i + 1}/{args.n_events} Noise-Graphen")
    print(f"[done] {n_ok} NOISE-Graphen -> {out_dir}")


if __name__ == "__main__":
    main()
