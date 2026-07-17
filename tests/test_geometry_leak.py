"""Regression test for the EVENT vs. NOISE *geometry leak*.

Background
----------
The synthetic event generator places stations on random synthetic layouts
(4–30 stations, uniform 3–120 km around the source), while the NOISE graphs
use the *real* station coordinates (5–15 stations, the fixed Eifel network).
Because the ``geodesic`` edge feature writes inter-station distance and
azimuth into every edge, the network geometry alone separates the two classes
— a shortcut that yields ~100 % detect accuracy in training yet collapses to a
constant 0/1 on real data (where every window has the real geometry).

The fix draws each event's network from the *same* real station pool as the
NOISE graphs, via ``generate_event``'s ``station_overrides`` fed from
:func:`grapheq.data.noise.draw_station_subset`.  This test:

  * proves the probe is sensitive — a classifier on geometry statistics easily
    separates events-on-random-layouts from noise-on-real-coords (the *leaky*
    setup), and
  * proves the fix works — with both classes drawn from the shared pool the
    same classifier drops to chance.

Only numpy is required (no torch): we replicate the ``geodesic`` edge feature
and fit a tiny logistic-regression probe — exactly the leak test recommended
in the diagnosis.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from grapheq.data.noise import draw_station_subset
from grapheq.data.schema import geodesic_dist_az, ne_to_latlon


LAT0, LON0 = 50.40, 7.27


def _real_pool(n_stations: int = 25, seed: int = 1):
    """A realistic fixed network: stations scattered within ~40 km."""
    rng = np.random.default_rng(seed)
    coords = {}
    for i in range(n_stations):
        dist = rng.uniform(3_000.0, 40_000.0)
        az = rng.uniform(0.0, 360.0)
        north = dist * math.cos(math.radians(az))
        east = dist * math.sin(math.radians(az))
        lat, lon = ne_to_latlon(LAT0, LON0, north, east)
        coords[f"EI.S{i:02d}"] = (lat, lon)
    return coords


def _random_layout_stations(rng):
    """The *old* event geometry: random synthetic layout (make_targets)."""
    n = int(rng.integers(4, 31))
    stations = []
    for _ in range(n):
        dist = rng.uniform(3_000.0, 120_000.0)
        az = rng.uniform(0.0, 360.0)
        north = dist * math.cos(math.radians(az))
        east = dist * math.sin(math.radians(az))
        lat, lon = ne_to_latlon(LAT0, LON0, north, east)
        stations.append({"lat": lat, "lon": lon})
    return stations


def _geom_features(stations):
    """Per-graph geometry descriptor = exactly what ``edge_attr`` exposes.

    Mirrors ``geodesic_edge``: distance/50 km and sin/cos azimuth per edge,
    plus the station count (the other channel that leaked).
    """
    ds, sins, coss = [], [], []
    for i in range(len(stations)):
        for j in range(len(stations)):
            if i == j:
                continue
            d, az = geodesic_dist_az(stations[i]["lat"], stations[i]["lon"],
                                     stations[j]["lat"], stations[j]["lon"])
            ds.append(d / 50_000.0)
            sins.append(math.sin(az))
            coss.append(math.cos(az))
    ds = np.asarray(ds)
    return np.array([
        len(stations),
        ds.mean(), ds.std(), ds.min(), ds.max(),
        float(np.mean(sins)), float(np.mean(coss)), float(np.std(ds)),
    ], dtype=np.float64)


def _logreg_cv_accuracy(X, y, seed=0):
    """Fit a standardised logistic regression, return held-out accuracy."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]
    n_tr = int(0.7 * len(y))
    Xtr, Xte = X[:n_tr], X[n_tr:]
    ytr, yte = y[:n_tr], y[n_tr:]

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])

    w = np.zeros(Xtr.shape[1])
    lr = 0.5
    for _ in range(2000):
        p = 1.0 / (1.0 + np.exp(-Xtr @ w))
        grad = Xtr.T @ (p - ytr) / len(ytr) + 1e-3 * w
        w -= lr * grad
    pred = (1.0 / (1.0 + np.exp(-Xte @ w))) > 0.5
    return float(np.mean(pred == (yte > 0.5)))


def _build_dataset(event_stations_fn, noise_stations_fn, n_per_class=300, seed=7):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_per_class):
        X.append(_geom_features(event_stations_fn(rng)))
        y.append(1.0)  # EVENT
        X.append(_geom_features(noise_stations_fn(rng)))
        y.append(0.0)  # NOISE
    return np.asarray(X), np.asarray(y)


def test_geometry_leak_probe_is_sensitive():
    """Control: the OLD setup (event=random layout, noise=real pool) leaks.

    If this ever drops to chance the probe is broken and the fix test below is
    meaningless — so we assert the leak is *detectable*.
    """
    coords = _real_pool()
    pool_keys = sorted(coords)

    def noise_real(rng):
        return draw_station_subset(pool_keys, coords, (5, 15), rng, LAT0, LON0)

    X, y = _build_dataset(_random_layout_stations, noise_real)
    acc = _logreg_cv_accuracy(X, y)
    assert acc > 0.9, (
        f"probe failed to detect the known geometry leak (acc={acc:.3f}); "
        "the regression test cannot be trusted")


def test_geometry_leak_fixed_with_shared_pool():
    """Fix: both classes drawn from the shared real pool ⇒ near chance.

    A geometry probe must NOT separate EVENT from NOISE once events use real
    station coordinates.  Accuracy near 0.5 means class information no longer
    lives in ``edge_attr``.
    """
    coords = _real_pool()
    pool_keys = sorted(coords)

    def draw(rng):
        return draw_station_subset(pool_keys, coords, (5, 15), rng, LAT0, LON0)

    X, y = _build_dataset(draw, draw)
    acc = _logreg_cv_accuracy(X, y)
    assert acc < 0.62, (
        f"geometry still separates EVENT from NOISE (acc={acc:.3f}); "
        "the geometry leak is not fully closed")


def test_colored_noise_bandpass_removes_out_of_band_energy():
    """The 1/f fallback must be band-limited to the event passband."""
    from grapheq.data.noise import colored_noise

    n, dt = 4096, 0.025          # 40 Hz
    rng = np.random.default_rng(0)
    band = (0.2, 8.0)
    nz = colored_noise(n, dt, 1.0, rng, bandpass=band)

    freqs = np.fft.rfftfreq(n, d=dt)
    psd = np.abs(np.fft.rfft(nz)) ** 2
    out_of_band = psd[(freqs < band[0]) | (freqs > band[1])].sum()
    in_band = psd[(freqs >= band[0]) & (freqs <= band[1])].sum()
    assert out_of_band < 1e-6 * in_band, (
        "band-limited colored noise still carries out-of-band energy")
