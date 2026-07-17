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

Two further randomised nuisance effects are layered on top of the clean GF
synthetics, both applied in the frequency domain after Q attenuation:

  * Stochastic coda (Sato & Fehler 2012; Aki & Chouet 1975 single-isotropic-
    scattering envelope).  Causal, random-phase energy is added after each
    station's direct arrival, shaped by E(tau) = (1+tau)^-gamma *
    exp(-pi f tau / Qc), tau = lapse time since the P pick.  g0, Qc, gamma
    are randomised once per event (shared scattering medium); the noise
    realisation is independent per station.  See `apply_stochastic_coda`.

  * Per-station site response: a flat broadband gain plus a handful of
    randomised resonance peaks (impedance-contrast / soil-resonance
    amplification), independent per station but shared across its Z/N/E
    components.  See `apply_site_response`.

Both are nuisance parameters in the same spirit as Q randomisation
(Prop. 4.1): the network must learn to marginalise over them rather than
use them as spurious class-discriminating features.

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
from .noise import RealNoisePool, apply_noise_and_snr, active_signal_window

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
    #
    # Two modes:
    #   * synthetic (default): random station layouts via ``make_targets``.
    #   * real-pool (inventory_glob set): each event's network is a random
    #     subset of the *real* station coordinates — identical distribution to
    #     the NOISE graphs (see generate_real_noise_graphs).  Use this for
    #     training data, otherwise event graphs (random layouts) and NOISE
    #     graphs (the real network) are separable from ``edge_attr`` geometry
    #     alone and the GNN learns a class shortcut unrelated to the waveform
    #     (~100 % detect accuracy in training, constant 0/1 on real data).
    n_stations: Tuple[int, int] = (4, 30)
    dist_range_m: Tuple[float, float] = (3.0 * KM, 120.0 * KM)

    # Real-geometry mode (recommended for training data).
    inventory_glob: Optional[str] = None   # StationXML glob for real coordinates
    noise_pool_dir: Optional[str] = None   # restrict events to pool stations
    station_subset: Tuple[int, int] = (5, 15)  # per-event subset size; match NOISE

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
    # Lower bound extended well below 0 dB so the training set contains events
    # genuinely buried in the noise — the regime where "uncertain" is correct
    # and where a well-calibrated detector must not saturate.
    snr_db_range: Tuple[float, float] = (-12.0, 25.0)  # wide -> also "invisible"
    noise_color_exponent: float = 1.0  # 0=white, ~1=pink (1/f), closer to ground noise

    # Real background noise (optional)
    # Path to a directory with .npz files, each containing a 'noise' array of
    # shape (n_channels, n_samples) at the same sampling rate.
    # Create such files with scripts/extract_noise.py.
    # If set and files are present, the 1/f model is replaced by randomly drawn
    # real snippets.  real_noise_prob controls the mixing ratio.
    real_noise_dir: Optional[str] = None
    real_noise_prob: float = 1.0
    # Of the events using real noise, the fraction drawn as ONE synchronised
    # multi-station snapshot (RealNoisePool.sample_synced) instead of
    # independent per-trace draws. Synced draws also keep a station's Z/N/E
    # on the same real recording. Without this, event backgrounds have zero
    # cross-station correlation while NOISE-class graphs (see
    # generate_real_noise_graphs's correlated_frac) increasingly do too —
    # matching them keeps "any inter-station correlation" from being a
    # trivial detect_bce shortcut; the GNN still has to find the
    # source-consistent moveout on top of it.
    correlated_noise_prob: float = 0.5

    # Q randomisation (Proposition 4.1 — anelastic attenuation as nuisance parameter).
    # Co-randomising t* prevents the network from learning to confuse source HF
    # depletion with path attenuation, forcing it to marginalise over Q.
    # t* = travel-time / Q_path (typical crustal range: 0.01–0.20 s).
    apply_q_randomization: bool = True
    t_star_range: Tuple[float, float] = (0.01, 0.20)

    # Stochastic coda (single-isotropic-scattering approximation; Aki & Chouet
    # 1975, Sato & Fehler 2012).  Adds causal, randomly-phased scattered-wave
    # energy after each station's direct arrival, shaped by the envelope
    # E(tau) = (1+tau)^-gamma * exp(-pi f_ref tau / Qc).  g0 sets the coda-to-
    # direct peak-amplitude ratio; Qc/gamma are randomised per event (shared
    # medium across the network); the noise phase is independent per station.
    apply_stochastic_coda: bool = True
    coda_g0_range: Tuple[float, float] = (0.10, 0.50)
    coda_qc_range: Tuple[float, float] = (40.0, 300.0)
    coda_gamma_range: Tuple[float, float] = (0.5, 1.5)

    # Per-station site response: flat broadband gain + randomised resonance
    # peaks (impedance-contrast / soil resonance), one realisation per
    # station shared across its Z/N/E components.
    apply_site_response: bool = True
    site_gain_db_range: Tuple[float, float] = (-3.0, 3.0)
    site_n_peaks_range: Tuple[int, int] = (1, 3)
    site_peak_freq_range: Tuple[float, float] = (0.5, 15.0)
    site_peak_q_range: Tuple[float, float] = (2.0, 15.0)
    site_peak_gain_db_range: Tuple[float, float] = (3.0, 12.0)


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


def make_targets_from_stations(gf, od, cfg: GenConfig, store_id: str,
                               stations: List[Dict[str, Any]]):
    """Build explicit targets for a fixed list of (sta, lat, lon) — used when
    pinning synthesis to real station coordinates instead of drawing a random
    network (see ``generate_event``'s ``station_overrides``)."""
    targets, meta = [], []
    for m in stations:
        sta, lat, lon = m["sta"], float(m["lat"]), float(m["lon"])
        north, east = od.latlon_to_ne(cfg.lat0, cfg.lon0, lat, lon)
        dist = float(np.hypot(north, east))
        az = float(np.degrees(np.arctan2(east, north)) % 360.0)
        meta.append({"sta": sta, "lat": lat, "lon": lon,
                     "dist_m": dist, "az_deg": az})
        for cha in cfg.channels:
            targets.append(gf.Target(
                lat=lat, lon=lon,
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
    """Earliest P and S arrival relative to source time.

    Takes the minimum over several candidate phase-definition keys rather
    than the first that succeeds, because which key resolves depends on how
    the store was built: stores without on-the-fly travel-time-table support
    (no `fomosto ttt`) raise NoSuchPhase for generic cake syntax like
    "first(s|S)"/"s"; stores that only tabulate the turning "S" ray return
    None for any distance inside the critical distance (i.e. for most local/
    regional stations). "depth_S" — the direct up-going S leg, the S-wave
    analogue of how "begin" already combines "p,P" for P — is what actually
    resolves at short range on stores built with the project's fomosto
    template; trying it first (with graceful fallbacks for other stores)
    avoids silently dropping the S pick for the majority of stations.
    """
    def earliest(keys):
        vals = []
        for key in keys:
            try:
                t = store.t(key, (depth, dist))
            except Exception:
                continue
            if t is not None:
                vals.append(t)
        return min(vals) if vals else None

    tP = earliest(("begin", "first(p|P)", "p", "P"))
    tS = earliest(("depth_S", "first(s|S)", "s", "S"))
    return tP, tS


# ---------------------------------------------------------------------------
# Anelastic attenuation (Q randomisation)
# ---------------------------------------------------------------------------

def apply_q_attenuation(traces, t_star: float, dt: float):
    """Apply frequency-domain anelastic decay exp(-π f t*) to each trace.

    t_star = t / Q_path (total attenuation operator integral along ray path).
    Applied in the Fourier domain to avoid time-domain edge artefacts.
    """
    for tr in traces:
        n = len(tr.ydata)
        spec = np.fft.rfft(tr.ydata.astype(np.float64))
        freqs = np.fft.rfftfreq(n, d=dt)
        decay = np.exp(-np.pi * freqs * t_star)
        tr.set_ydata(np.fft.irfft(spec * decay, n=n).astype(np.float32))
    return traces


# ---------------------------------------------------------------------------
# Stochastic coda (single-isotropic-scattering envelope)
# ---------------------------------------------------------------------------

def apply_stochastic_coda(traces, tP_by_sta: Dict[str, Optional[float]],
                          g0: float, qc: float, gamma: float, f_ref: float, rng):
    """Add a causal, single-scattering-type coda to each trace.

    Random-phase noise modulated by sqrt of the energy envelope

        E(tau) = (1 + tau)^-gamma * exp(-pi * f_ref * tau / Qc),   tau = t - tP

    (Aki & Chouet 1975 / Sato & Fehler 2012 single-isotropic-scattering form,
    with the near-source singularity regularised by the "+1" term).  g0, Qc,
    gamma describe the bulk scattering medium and are shared across the
    network for one event; the random-phase realisation — and hence the
    coda waveform itself — is independent per station, approximating
    uncorrelated scattering paths.

    g0 sets the coda peak amplitude as a fraction of the trace's direct-wave
    peak amplitude (post Q-attenuation).
    """
    for tr in traces:
        tP = tP_by_sta.get(tr.station)
        if tP is None:
            continue
        n = tr.ydata.size
        t = tr.tmin + np.arange(n) * tr.deltat
        tau = np.maximum(t - tP, 0.0)
        env = np.where(t >= tP,
                       (1.0 + tau) ** (-gamma) * np.exp(-np.pi * f_ref * tau / max(qc, 1.0)),
                       0.0)
        if not np.any(env > 0.0):
            continue
        env = env / env.max()
        noise = rng.standard_normal(n)
        coda = noise * np.sqrt(env)
        coda_std = float(np.std(coda))
        if coda_std < 1e-12:
            continue
        direct_peak = float(np.max(np.abs(tr.ydata))) or 1.0
        coda = coda * (g0 * direct_peak / coda_std)
        tr.set_ydata((tr.ydata + coda).astype(np.float32))
    return traces


# ---------------------------------------------------------------------------
# Per-station site response
# ---------------------------------------------------------------------------

def apply_site_response(traces, rng,
                        gain_db_range=(-3.0, 3.0),
                        n_peaks_range=(1, 3),
                        peak_freq_range=(0.5, 15.0),
                        peak_q_range=(2.0, 15.0),
                        peak_gain_db_range=(3.0, 12.0)):
    """Apply a randomised per-station site-amplification filter.

    Flat broadband gain plus N resonance peaks (Gaussian bumps in log-
    amplitude, centred at a random frequency with random Q and gain) —
    approximates near-surface impedance-contrast resonance.  One filter
    realisation is drawn per station and shared across its Z/N/E components
    (site response is a property of the local geology, not the component);
    applied multiplicatively in the Fourier domain.
    """
    by_station: Dict[str, list] = {}
    for tr in traces:
        by_station.setdefault(tr.station, []).append(tr)

    for sta, sta_traces in by_station.items():
        gain0_db = rng.uniform(*gain_db_range)
        n_peaks = int(rng.randint(*n_peaks_range))
        peaks = [(rng.uniform(*peak_freq_range), rng.uniform(*peak_q_range),
                 rng.uniform(*peak_gain_db_range)) for _ in range(n_peaks)]

        for tr in sta_traces:
            n = tr.ydata.size
            freqs = np.fft.rfftfreq(n, d=tr.deltat)
            log_amp = np.full_like(freqs, gain0_db / 20.0 * np.log(10.0))
            for f_peak, q_peak, peak_db in peaks:
                sigma = max(f_peak / (2.0 * q_peak), 1e-3)
                log_amp = log_amp + (peak_db / 20.0 * np.log(10.0)) * \
                    np.exp(-0.5 * ((freqs - f_peak) / sigma) ** 2)
            gain = np.exp(log_amp)
            spec = np.fft.rfft(tr.ydata.astype(np.float64))
            tr.set_ydata(np.fft.irfft(spec * gain, n=n).astype(np.float32))
    return traces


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
                   noise_pool: Optional[RealNoisePool] = None,
                   station_overrides: Optional[List[Dict[str, Any]]] = None,
                   stf_family: Optional[str] = None):
    """Generate a single synthetic event.  Returns (data, chan_codes, sta_meta, dt, label)
    or None on failure.

    station_overrides
        Optional explicit list of ``{"sta", "lat", "lon"}`` dicts.  When given,
        these are used verbatim instead of drawing a random network via
        ``make_targets`` — e.g. to pin synthesis to a real station's exact
        coordinates for a synthetic-vs-real waveform comparison.  ``cfg.n_stations``
        / ``cfg.dist_range_m`` are ignored in that case.
    stf_family
        Optional registered ``stf`` name (see ``grapheq.registry``).  When
        given, forces this family with weight 1.0 instead of drawing from
        ``DEFAULT_STF_MIX[event_class]`` — e.g. for manual STF exploration.
        The family's own parameters (e.g. ``dlf_fres_hz``, ``dlf_tau_s`` on
        ``cfg``) are still drawn/sampled as usual; narrow those ranges to a
        single value (``lo == hi``) for a fully deterministic STF.
    """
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

    if station_overrides is not None:
        targets, sta_meta = make_targets_from_stations(gf, od, cfg, store_id,
                                                        station_overrides)
    else:
        targets, sta_meta = make_targets(gf, od, rng, cfg, store_id)

    # Phase picks and window placement are computed *before* GF synthesis —
    # not just for the coda's tP reference, but because they decide each
    # target's tmin/tmax (see below). Without explicit tmin/tmax, the GF
    # engine derives the synthesis window from the store's "begin"/"end"
    # phase shortcuts (typically ~[P-0.5s, 2*P_time]), which is far shorter
    # than cfg.window_s and silently truncates everything beyond it —
    # including the S arrival for most stations, and the deliberately
    # randomised onset_frac placement, which then no longer matches the
    # actual (truncated) trace length once traces get clipped to the
    # shortest one across the event in the data-stacking step further down.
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
    for tgt in targets:
        tgt.tmin = float(t_start)
        tgt.tmax = float(t_end)

    stf, stf_params = sample_stf(
        gf, rng, ev_class, cfg,
        mix={stf_family: 1.0} if stf_family else None)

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

    # Q randomisation: co-randomise path attenuation as a nuisance parameter
    if cfg.apply_q_randomization and traces:
        t_star = rng.uniform(*cfg.t_star_range)
        traces = apply_q_attenuation(traces, float(t_star), traces[0].deltat)
    else:
        t_star = float("nan")

    # Stochastic coda: causal, random-phase scattered energy after each
    # station's own direct (P) arrival.
    if cfg.apply_stochastic_coda and traces:
        coda_g0 = rng.uniform(*cfg.coda_g0_range)
        coda_qc = rng.uniform(*cfg.coda_qc_range)
        coda_gamma = rng.uniform(*cfg.coda_gamma_range)
        f_ref = (float(np.sqrt(max(cfg.bandpass[0], 0.1) * cfg.bandpass[1]))
                 if cfg.bandpass is not None else 2.0)
        tP_by_sta = {sta: vals["tP"] for sta, vals in sta_phase.items()}
        traces = apply_stochastic_coda(traces, tP_by_sta, coda_g0, coda_qc,
                                       coda_gamma, f_ref, rng)
    else:
        coda_g0 = coda_qc = coda_gamma = float("nan")

    # Per-station site response (flat gain + randomised resonance peaks).
    if cfg.apply_site_response and traces:
        traces = apply_site_response(
            traces, rng, gain_db_range=cfg.site_gain_db_range,
            n_peaks_range=cfg.site_n_peaks_range,
            peak_freq_range=cfg.site_peak_freq_range,
            peak_q_range=cfg.site_peak_q_range,
            peak_gain_db_range=cfg.site_peak_gain_db_range)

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
        p_windows.append(active_signal_window(tr.ydata, dt=tr.deltat))

    snr_db = rng.uniform(*cfg.snr_db_range)
    traces = apply_noise_and_snr(traces, snr_db, cfg.noise_color_exponent,
                                 p_windows, rng,
                                 noise_pool=noise_pool,
                                 real_noise_prob=cfg.real_noise_prob,
                                 correlated_noise_prob=cfg.correlated_noise_prob,
                                 bandpass=cfg.bandpass)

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
        "t_star_s": float(t_star),
        "coda_g0": float(coda_g0),
        "coda_qc": float(coda_qc),
        "coda_gamma": float(coda_gamma),
        "site_response_applied": bool(cfg.apply_site_response),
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
                     download_site: str = "pyrocko",
                     stf_family: Optional[str] = None) -> int:
    """Run the full synthetic dataset generation loop.

    Imports Pyrocko only here so the module remains importable without Pyrocko
    installed.

    stf_family
        Optional registered ``stf`` name (see ``grapheq.registry``). When
        given, forces this family for every event of every class instead of
        drawing from each class's ``DEFAULT_STF_MIX`` — e.g. to build a
        dataset entirely from ``brune_spectral`` STFs, whose corner
        frequency already spans tectonic-like (VT, 1-15 Hz), LF (0.4-3 Hz),
        and DLF/HYBRID (1-8 Hz) ranges via ``cfg``'s existing per-class
        frequency fields, giving a single physically consistent spectral
        model across the whole class continuum.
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

    # Real-geometry mode: draw each event's network from the *real* station
    # coordinates (optionally restricted to the noise-pool stations) so event
    # and NOISE graphs share one geometry distribution — no geometry leak.
    station_coords = None
    if cfg.inventory_glob:
        from .noise import (load_station_coords, pool_station_keys,
                            draw_station_subset)
        station_coords = load_station_coords(cfg.inventory_glob)
        if cfg.noise_pool_dir:
            keys = pool_station_keys(cfg.noise_pool_dir)
            station_coords = {k: v for k, v in station_coords.items() if k in keys}
            if not station_coords:
                raise SystemExit(
                    "inventory_glob and noise_pool_dir share no stations — "
                    "cannot build class-neutral geometry.")
        print(f"[info] real-geometry mode: {len(station_coords)} stations, "
              f"subset {cfg.station_subset} per event")

    rng = np.random.default_rng(seed)
    rw = _RNG(rng)

    catalog_path = os.path.join(out_dir, "catalog.jsonl")
    n_ok = 0
    with open(catalog_path, "w") as cat:
        for i in range(n_events):
            eid = f"{i:06d}"
            overrides = None
            if station_coords is not None:
                overrides = draw_station_subset(
                    sorted(station_coords.keys()), station_coords,
                    cfg.station_subset, rng, cfg.lat0, cfg.lon0)
            try:
                res = generate_event(gf, pmt, od, trace, engine, store,
                                     store_id, cfg, rw, eid,
                                     noise_pool=noise_pool,
                                     station_overrides=overrides,
                                     stf_family=stf_family)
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
