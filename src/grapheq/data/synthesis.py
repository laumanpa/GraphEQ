"""Domain-randomised synthetic waveform generator (Pyrocko GF backend).

Physical model
--------------
Wave propagation is computed via pre-built Green's function stores from
Pyrocko-GF (Fomosto).  Supported backends:

  * QSEIS  -> layered viscoelastic half-space, local/regional,
              appropriate for DLF distances (10–40 km depth, local stations)
  * QSSP   -> layered spherical earth (normal modes), very low frequencies /
              VLP / larger distances

IMPORTANT CAVEAT (kinematic source model):
QSEIS/QSSP solve *linear elastic propagation* of a point moment tensor.
The low-frequency character is produced kinematically via (a) a long/slow
source-time function and (b) a ResonatorSTF as a surrogate for fluid-crack
resonance.  There is NO coupled fluid-solid physics.  The synthetics are
only as realistic as the parameter ranges chosen here.  This is the
deliberate domain-randomisation hedge against the (disputed) real source
physics.

Prerequisites
-------------
  pip install pyrocko numpy
  + a GF store built with fomosto (qseis or qssp).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .stf import sample_stf
from .noise import RealNoisePool, apply_noise_and_snr

KM = 1.0e3


# ---------------------------------------------------------------------------
# Generator configuration
# ---------------------------------------------------------------------------

@dataclass
class GenConfig:
    # Reference source location (local Cartesian system anchored here)
    lat0: float = 50.40           # ~ Laacher See
    lon0: float = 7.27

    # Event classes and their relative weights
    class_weights: Dict[str, float] = field(default_factory=lambda: {
        "VT":    0.34,   # impulsive, broadband
        "LF":    0.22,   # shallow low-frequency, resonant
        "DLF":   0.30,   # deep low-frequency (10–40 km)
        "HYBRID": 0.14,  # brittle trigger + resonance (Woods et al.)
    })

    # Depth ranges per class [m]
    depth_ranges: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":     (1.0 * KM, 12.0 * KM),
        "LF":     (0.5 * KM,  5.0 * KM),
        "DLF":    (10.0 * KM, 42.0 * KM),
        "HYBRID": (8.0 * KM, 40.0 * KM),
    })

    # Magnitude ranges (DLF/LF are small: ML < 2)
    mag_ranges: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":     (0.5, 3.0),
        "LF":     (-0.5, 1.8),
        "DLF":    (-0.5, 2.0),
        "HYBRID": (0.0, 2.0),
    })

    # Source-time-function parameter ranges
    vt_duration_s: Tuple[float, float] = (0.05, 0.6)
    # Resonator STF: tau = decay time, fres = resonance frequency.
    # fres range guided by fc-depth observations (~2 Hz @ 10 km to ~8 Hz @ 40 km
    # for Hensch et al. 2019); LF shallower -> deeper.
    lf_fres_hz: Tuple[float, float] = (0.4, 3.0)
    lf_tau_s: Tuple[float, float] = (2.0, 14.0)
    dlf_fres_hz: Tuple[float, float] = (1.0, 8.0)
    dlf_tau_s: Tuple[float, float] = (1.5, 10.0)
    trigger_duration_s: Tuple[float, float] = (0.05, 0.3)   # brittle onset
    trigger_moment_ratio: Tuple[float, float] = (0.05, 0.4) # fraction of M0

    # Moment tensor composition (DC/CLVD/ISO fractions)
    # VT: ~pure DC; DLF/LF: dominant DC + some CLVD/ISO (Hensch et al.)
    clvd_frac: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":     (0.0, 0.10),
        "LF":     (0.0, 0.30),
        "DLF":    (0.0, 0.35),
        "HYBRID": (0.0, 0.30),
    })
    iso_frac: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "VT":     (0.0, 0.05),
        "LF":     (0.0, 0.15),
        "DLF":    (0.0, 0.15),
        "HYBRID": (0.0, 0.12),
    })
    # Normal-faulting bias for DLF/LF (Hensch et al.: extensional component)
    normal_faulting_bias: Tuple[str, ...] = ("DLF", "LF", "HYBRID")

    # Network geometry
    n_stations: Tuple[int, int] = (4, 30)
    dist_range_m: Tuple[float, float] = (3.0 * KM, 120.0 * KM)

    # Recording parameters
    quantity: str = "velocity"      # "velocity" | "displacement"
    channels: str = "ZNE"
    window_s: float = 90.0
    pre_p_s: float = 5.0            # DEPRECATED — see onset_frac_range
    bandpass: Optional[Tuple[float, float]] = (0.2, 20.0)  # (flo, fhi) Hz

    # Onset randomisation: place the P onset at a random position in the window.
    # (0.1, 0.8) allows onset between 10 % and 80 % of the window — room for
    # noise before P and for S-phase + coda after P.
    # Without randomisation the onset always lands at the same sample in
    # training (~ 5 %), causing a distribution shift on real sliding-window data.
    onset_frac_range: Tuple[float, float] = (0.10, 0.80)

    # Noise / SNR
    snr_db_range: Tuple[float, float] = (-3.0, 25.0)  # wide -> also "invisible"
    noise_color_exponent: float = 1.0  # 0=white, ~1=pink (1/f), closer to ground noise

    # Real background noise (optional)
    # Path to a directory with .npz files, each containing a 'noise' array of
    # shape (n_channels, n_samples) at the same sampling rate.
    # Create such files with scripts/extract_noise.py.
    # If set and files are present, the 1/f model is replaced by randomly drawn
    # real snippets.  real_noise_prob controls the mixing ratio.
    real_noise_dir: Optional[str] = None
    real_noise_prob: float = 0.95


# ---------------------------------------------------------------------------
# Moment tensor composition
# ---------------------------------------------------------------------------

def composite_moment_tensor(pmt, strike, dip, rake, M0, f_clvd, f_iso,
                             clvd_on_t=True):
    """Build a moment tensor with controlled DC/CLVD/ISO fractions.

    Strategy: derive the DC principal-axis system from strike/dip/rake,
    mix eigenvalue templates for DC, CLVD, and ISO in that system, rotate
    back, and renormalise to scalar moment M0.
    """
    f_clvd = float(np.clip(f_clvd, 0.0, 0.95))
    f_iso = float(np.clip(f_iso, 0.0, 0.95))
    f_dc = max(1.0 - f_clvd - f_iso, 1e-3)

    mt_dc = pmt.MomentTensor(strike=strike, dip=dip, rake=rake)
    M = mt_dc.m()
    _, evecs = np.linalg.eigh(M)
    dc = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
    iso = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    if clvd_on_t:
        clvd = np.array([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
    else:
        clvd = np.array([-2.0, 1.0, 1.0]) / np.sqrt(6.0)

    lam = f_dc * dc + f_clvd * clvd + f_iso * iso
    Mnew = evecs @ np.diag(lam) @ evecs.T

    sm = pmt.MomentTensor(m=Mnew).scalar_moment()
    if sm > 0:
        Mnew = Mnew * (M0 / sm)
    return pmt.MomentTensor(m=Mnew)


def sample_orientation(rng, event_class: str, cfg: GenConfig):
    """Sample strike/dip/rake; DLF/LF are biased towards normal faulting (rake ~ -90)."""
    strike = rng.uniform(0.0, 360.0)
    if event_class in cfg.normal_faulting_bias:
        dip = rng.uniform(35.0, 70.0)
        rake = rng.normalvariate(-90.0, 20.0)
    else:
        dip = rng.uniform(0.0, 90.0)
        rake = rng.uniform(-180.0, 180.0)
    return strike, dip, float(np.clip(rake, -180.0, 180.0))


# ---------------------------------------------------------------------------
# Station targets
# ---------------------------------------------------------------------------

def make_targets(gf, od, rng, cfg: GenConfig, store_id: str):
    n = rng.randint(*cfg.n_stations)
    targets, meta = [], []
    for i in range(n):
        dist = rng.uniform(*cfg.dist_range_m)
        az = rng.uniform(0.0, 360.0)
        north = dist * np.cos(np.deg2rad(az))
        east = dist * np.sin(np.deg2rad(az))
        lat, lon = od.ne_to_latlon(cfg.lat0, cfg.lon0, north, east)
        sta = "S%02d" % i
        meta.append({"sta": sta, "lat": float(lat), "lon": float(lon),
                     "dist_m": float(dist), "az_deg": float(az)})
        for cha in cfg.channels:
            targets.append(gf.Target(
                lat=float(lat), lon=float(lon),
                store_id=store_id,
                quantity=cfg.quantity,
                codes=("", sta, "", cha),
                interpolation="multilinear"))
    return targets, meta


def sum_traces(traces_a, traces_b):
    """Component-wise sum of two trace lists (same nslc, same dt)."""
    idx = {tr.nslc_id: tr for tr in traces_b}
    out = []
    for tr in traces_a:
        t = tr.copy()
        if tr.nslc_id in idx:
            t.add(idx[tr.nslc_id])
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# Phase picks
# ---------------------------------------------------------------------------

def pick_phase_time(store, depth, dist):
    """First P and (if available) S arrival relative to source time."""
    tP = tS = None
    for key in ("first(p|P)", "p", "P", "begin"):
        try:
            tP = store.t(key, (depth, dist))
            if tP is not None:
                break
        except Exception:
            continue
    for key in ("first(s|S)", "s", "S"):
        try:
            tS = store.t(key, (depth, dist))
            if tS is not None:
                break
        except Exception:
            continue
    return tP, tS


# ---------------------------------------------------------------------------
# Single event generation
# ---------------------------------------------------------------------------

def _f(x):
    return None if x is None else float(x)


def rng_choice(rng, items, weights):
    r = rng.random()
    acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if r <= acc:
            return it
    return items[-1]


def generate_event(gf, pmt, od, trace, engine, store, store_id,
                   cfg: GenConfig, rng, event_id: str,
                   noise_pool: Optional[RealNoisePool] = None):
    """Generate a single synthetic event.  Returns (data, chan_codes, sta_meta, dt, label)
    or None on failure."""
    classes = list(cfg.class_weights.keys())
    weights = np.array([cfg.class_weights[c] for c in classes], float)
    weights /= weights.sum()
    ev_class = rng_choice(rng, classes, weights)

    dmin, dmax = cfg.depth_ranges[ev_class]
    depth = rng.uniform(dmin, dmax)
    mag = rng.uniform(*cfg.mag_ranges[ev_class])
    M0 = pmt.magnitude_to_moment(mag)

    strike, dip, rake = sample_orientation(rng, ev_class, cfg)
    f_clvd = rng.uniform(*cfg.clvd_frac[ev_class])
    f_iso = rng.uniform(*cfg.iso_frac[ev_class])
    mt = composite_moment_tensor(pmt, strike, dip, rake, M0, f_clvd, f_iso,
                                 clvd_on_t=bool(rng.random() < 0.5))
    mnn, mee, mdd, mne, mnd, med = mt.m6()

    targets, sta_meta = make_targets(gf, od, rng, cfg, store_id)
    stf, stf_params = sample_stf(gf, rng, ev_class, cfg)

    def build_source(m6, stf_, moment_scale=1.0):
        a, b, c, d, e, f = [v * moment_scale for v in m6]
        return gf.MTSource(lat=cfg.lat0, lon=cfg.lon0, depth=depth,
                           mnn=a, mee=b, mdd=c, mne=d, mnd=e, med=f,
                           stf=stf_, stf_mode="post")

    if ev_class == "HYBRID":
        ratio = rng.uniform(*cfg.trigger_moment_ratio)
        tdur = rng.uniform(*cfg.trigger_duration_s)
        if rng.random() < 0.5:
            trig_stf = gf.TriangularSTF(duration=tdur)
            trig_name = "triangular"
        else:
            trig_stf = gf.HalfSinusoidSTF(duration=tdur)
            trig_name = "half_sinusoid"
        src_trig = build_source(mt.m6(), trig_stf, moment_scale=ratio)
        src_res = build_source(mt.m6(), stf, moment_scale=(1.0 - ratio))
        tr_trig = engine.process(src_trig, targets).pyrocko_traces()
        tr_res = engine.process(src_res, targets).pyrocko_traces()
        traces = sum_traces(tr_trig, tr_res)
        stf_params = {"stf": "hybrid", "trigger_stf": trig_name,
                      "trigger_duration": tdur, "trigger_ratio": ratio,
                      **{f"res_{k}": v for k, v in stf_params.items()}}
        source_ref = src_res
    else:
        source_ref = build_source(mt.m6(), stf)
        traces = engine.process(source_ref, targets).pyrocko_traces()

    sta_phase = {}
    first_p = np.inf
    for m in sta_meta:
        d = np.hypot(*od.latlon_to_ne(cfg.lat0, cfg.lon0, m["lat"], m["lon"]))
        tP, tS = pick_phase_time(store, depth, float(d))
        sta_phase[m["sta"]] = {"tP": _f(tP), "tS": _f(tS), "dist_m": m["dist_m"]}
        if tP is not None:
            first_p = min(first_p, tP)
    if not np.isfinite(first_p):
        first_p = 0.0

    onset_frac = rng.uniform(*cfg.onset_frac_range)
    t_start = first_p - onset_frac * cfg.window_s
    t_end = t_start + cfg.window_s
    p_windows = []
    for tr in traces:
        if cfg.bandpass is not None:
            nyq = 0.5 / tr.deltat
            flo = max(cfg.bandpass[0], 1.0e-4)
            fhi = min(cfg.bandpass[1], 0.9 * nyq)
            if flo < fhi:
                tr.bandpass(4, flo, fhi)
            elif flo < nyq:
                tr.highpass(4, flo)
        tr.chop(tr.tmin + max(0.0, t_start - tr.tmin),
                tr.tmin + max(0.0, t_end - tr.tmin), inplace=True,
                want_incomplete=True)
        p_windows.append((0, tr.ydata.size))

    snr_db = rng.uniform(*cfg.snr_db_range)
    traces = apply_noise_and_snr(traces, snr_db, cfg.noise_color_exponent,
                                 p_windows, rng,
                                 noise_pool=noise_pool,
                                 real_noise_prob=cfg.real_noise_prob)

    if not traces:
        return None
    nmin = min(tr.ydata.size for tr in traces)
    data = np.stack([tr.ydata[:nmin].astype(np.float32) for tr in traces], axis=0)
    chan_codes = [".".join(tr.nslc_id) for tr in traces]
    dt = traces[0].deltat

    label = {
        "event_id": event_id,
        "event_class": ev_class,
        "is_kinematic_resonance": ev_class in ("LF", "DLF", "HYBRID"),
        "depth_m": float(depth),
        "magnitude": float(mag),
        "scalar_moment_Nm": float(M0),
        "strike": float(strike), "dip": float(dip), "rake": float(rake),
        "clvd_frac": float(f_clvd), "iso_frac": float(f_iso),
        "stf": stf_params,
        "snr_db": float(snr_db),
        "bandpass_hz": cfg.bandpass,
        "quantity": cfg.quantity,
        "dt_s": float(dt),
        "n_channels": int(data.shape[0]),
        "n_samples": int(data.shape[1]),
        "t_start_rel_source_s": float(t_start),
        "onset_frac": float(onset_frac),
        "stations": sta_meta,
        "phases_rel_source_s": sta_phase,
        "channel_codes": chan_codes,
    }
    return data, chan_codes, sta_meta, dt, label


# ---------------------------------------------------------------------------
# Dataset generation loop
# ---------------------------------------------------------------------------

class _RNG:
    """Adapter so numpy.Generator looks like random.Random."""

    def __init__(self, gen):
        self.g = gen

    def uniform(self, a, b):
        return float(self.g.uniform(a, b))

    def random(self):
        return float(self.g.random())

    def randint(self, a, b):
        return int(self.g.integers(a, b + 1))

    def standard_normal(self, n):
        return self.g.standard_normal(n)

    def normalvariate(self, mu, sigma):
        return float(self.g.normal(mu, sigma))


def generate_dataset(cfg: GenConfig, store_id: str, store_superdir: str,
                     n_events: int, out_dir: str, seed: int = 0,
                     download_store: bool = False,
                     download_site: str = "pyrocko") -> int:
    """Run the full synthetic dataset generation loop.

    Imports Pyrocko only here so the module remains importable without Pyrocko
    installed.
    """
    from pyrocko import gf, trace
    from pyrocko import moment_tensor as pmt
    from pyrocko import orthodrome as od

    os.makedirs(out_dir, exist_ok=True)

    superdirs = [store_superdir]
    if download_store:
        target_dir = os.path.join(store_superdir, store_id)
        if not os.path.exists(target_dir):
            os.makedirs(store_superdir, exist_ok=True)
            print(f"[info] downloading GF store '{store_id}' from '{download_site}' ...")
            gf.ws.download_gf_store(site=download_site, store_id=store_id,
                                    quiet=False, path=store_superdir)

    engine = gf.LocalEngine(store_superdirs=superdirs)
    store = engine.get_store(store_id)

    noise_pool = RealNoisePool(cfg.real_noise_dir) if cfg.real_noise_dir else None

    rng = np.random.default_rng(seed)
    rw = _RNG(rng)

    catalog_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0
    with open(catalog_path, "w") as cat:
        for i in range(n_events):
            eid = f"{i:06d}"
            try:
                res = generate_event(gf, pmt, od, trace, engine, store,
                                     store_id, cfg, rw, eid,
                                     noise_pool=noise_pool)
            except Exception as exc:
                print(f"[warn] Event {eid} failed: {exc}")
                continue
            if res is None:
                continue
            data, chan_codes, sta_meta, dt, label = res
            np.savez_compressed(
                os.path.join(out_dir, f"event_{eid}.npz"),
                data=data,
                channel_codes=np.array(chan_codes),
                dt=np.float32(dt),
                event_class=label["event_class"])
            cat.write(json.dumps(label) + "\n")
            n_ok += 1
            if (i + 1) % 25 == 0:
                print(f"[info] {i + 1}/{n_events} generated ({n_ok} ok)")

    with open(os.path.join(out_dir, "gen_config.json"), "w") as fh:
        json.dump({"config": asdict(cfg), "seed": seed,
                   "store_id": store_id, "n_events": n_events,
                   "n_ok": n_ok}, fh, indent=2)
    print(f"[done] {n_ok}/{n_events} events -> {out_dir}")
    return n_ok
