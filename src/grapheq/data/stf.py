"""Source-time-function families and sampling logic for synthetic waveform generation.

Adding a custom STF family
--------------------------
1. Write a function with the signature::

       @register("stf", "my_family")
       def my_stf(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
           \"\"\"Return (pyrocko_stf_object, metadata_dict).\"\"\"
           dur = rng.uniform(0.1, 2.0)
           return gf.TriangularSTF(duration=dur), {"stf": "my_family", "duration": dur}

2. Add it to the mix in your YAML config::

       synthesis:
         stf_mix:
           VT:
             my_family: 0.30
             triangular: 0.70
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from ..registry import register

# ---------------------------------------------------------------------------
# Custom discretized STF: reproduces an arbitrary precomputed sample sequence
# exactly, via Pyrocko's gf.STF.discretize_t(deltat, tref) protocol (same
# interface every built-in STF implements — see e.g. HalfSinusoidSTF).
#
# Needed because gf.MultiTriangleSTF — used historically here to carry
# arbitrary sample sequences (Brune-spectrum pulses, multi-mode resonator
# sums, multi-subevent sequences) — no longer exists in current Pyrocko
# (removed/renamed at some point after this module was written). Without
# this, brune_spectral/multimode/multi_subevent would each silently degrade
# to a single-mode ResonatorSTF fallback and lose the shape they're supposed
# to synthesize. gf.STF's base discretize_t protocol has been stable for a
# long time, so this doesn't need its own hasattr fallback.
# ---------------------------------------------------------------------------

_sampled_stf_classes: Dict[int, type] = {}


def _get_sampled_stf_cls(gf):
    """Build (and cache per Pyrocko ``gf`` module) a gf.STF subclass that
    discretizes an arbitrary precomputed sample sequence."""
    key = id(gf)
    cls = _sampled_stf_classes.get(key)
    if cls is not None:
        return cls

    class SampledSTF(gf.STF):
        """Discretized STF from precomputed time-domain samples.

        ``samples`` need not already be at the simulation's target deltat —
        discretize_t resamples (linear interpolation) and renormalises to
        unit sum, matching the moment-rate-weight convention every other
        Pyrocko STF's discretize_t follows.
        """

        def __init__(self, samples, deltat: float, anchor: float = -1.0, **kwargs):
            gf.STF.__init__(self, **kwargs)
            # Plain instance attributes -- these aren't guts-declared T()
            # properties (the base STF class declares none of its own), so
            # go through object.__setattr__ to sidestep guts' Object.__setattr__.
            object.__setattr__(self, "_samples", np.asarray(samples, dtype=float))
            object.__setattr__(self, "_deltat", float(deltat))
            object.__setattr__(self, "_anchor", float(anchor))

        @property
        def duration(self):
            return (len(self._samples) - 1) * self._deltat

        def discretize_t(self, deltat, tref):
            n = len(self._samples)
            t_native = np.arange(n) * self._deltat
            t0 = tref - self.duration * (self._anchor + 1.0) * 0.5
            times_native = t0 + t_native
            amps = self._samples.copy()
            total = amps.sum()
            if total != 0:
                amps = amps / total
            if abs(deltat - self._deltat) < 1e-9:
                return times_native, amps
            tmin, tmax = times_native[0], times_native[-1]
            nt = max(int(round((tmax - tmin) / deltat)) + 1, 1)
            times = tmin + np.arange(nt) * deltat
            amps_r = np.interp(times, times_native, amps, left=0.0, right=0.0)
            total_r = amps_r.sum()
            if total_r != 0:
                amps_r /= total_r
            return times, amps_r

    _sampled_stf_classes[key] = SampledSTF
    return SampledSTF


# ---------------------------------------------------------------------------
# Default class-specific STF mixture weights
# Override entirely via synthesis.stf_mix in the YAML config.
# ---------------------------------------------------------------------------

DEFAULT_STF_MIX: Dict[str, Dict[str, float]] = {
    "VT": {
        "triangular":    0.20,
        "half_sinusoid": 0.30,
        "yoffe":         0.40,
        "boxcar":        0.10,
    },
    "LF": {
        "brune_spectral": 0.20,
        "resonator":      0.30,
        "multimode":      0.25,
        "tremor":         0.15,
        "boxcar":         0.10,
    },
    "DLF": {
        "brune_spectral":  0.20,
        "resonator":       0.25,
        "multimode":       0.25,
        "multi_subevent":  0.20,
        "tremor":          0.10,
    },
    "HYBRID": {
        "brune_spectral":  0.15,
        "resonator":       0.35,
        "multimode":       0.30,
        "multi_subevent":  0.20,
    },
}


def rng_choice_idx(rng, weights: np.ndarray) -> int:
    """Select an index from normalised weights — compatible with _RNG."""
    r = rng.random()
    acc = 0.0
    for i, w in enumerate(weights):
        acc += float(w)
        if r <= acc:
            return i
    return len(weights) - 1


# ---------------------------------------------------------------------------
# Helpers for custom STF waveforms (used by multimode / multi_subevent)
# ---------------------------------------------------------------------------

def _stf_multimode_resonator(rng, n_modes: int, fres_base: float,
                              tau_base: float, dt: float = 0.05):
    """Multi-mode resonator: sum of damped sinusoids.

    Real fluid-filled cracks resonate in a mode series, not at a single
    frequency.  This STF approximates that via n_modes harmonics with
    randomised amplitudes.
    """
    freqs = [fres_base * (k + 1) * rng.uniform(0.9, 1.1) for k in range(n_modes)]
    taus = [tau_base / (k * 0.4 + 1.0) for k in range(n_modes)]
    amps = [1.0] + [rng.uniform(0.2, 0.6) for _ in range(n_modes - 1)]
    phases = [rng.uniform(0, 0.3 * np.pi) for _ in range(n_modes)]

    t = np.arange(0, 4 * max(taus), dt)
    y = np.zeros_like(t)
    for f, tau, A, phi in zip(freqs, taus, amps, phases):
        y += A * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + phi)
    return y.astype(np.float32), dt, dict(freqs=freqs, taus=taus,
                                          amps=amps, n_modes=n_modes)


def _stf_multi_subevent(rng, n_sub: int, fres: float, tau: float,
                        dt: float = 0.05):
    """Staggered multi-sub-event sequence: n_sub small resonator pulses.

    Represents the clustering behaviour of DLF events.
    """
    delays = sorted(rng.uniform(0, 6.0) for _ in range(n_sub))
    amps = [rng.uniform(0.4, 1.0) for _ in range(n_sub)]
    t = np.arange(0, max(delays) + 4 * tau, dt)
    y = np.zeros_like(t)
    for d, A in zip(delays, amps):
        local = np.where(t >= d,
                         A * np.exp(-(t - d) / tau) * np.sin(2 * np.pi * fres * (t - d)),
                         0.0)
        y += local
    return y.astype(np.float32), dt, dict(delays=delays, amps=amps,
                                          n_sub=n_sub, fres=fres, tau=tau)


# ---------------------------------------------------------------------------
# Spectral → time-domain reconstruction (minimum-phase cepstrum)
# ---------------------------------------------------------------------------

def _minimum_phase_from_spectrum(S_mag: np.ndarray, n_fft: int) -> np.ndarray:
    """Return a causal minimum-phase signal whose amplitude spectrum matches S_mag.

    S_mag : one-sided amplitude spectrum, length n_fft // 2 + 1.
    n_fft : FFT size (power of 2).

    Algorithm (real-cepstrum liftering):
      1.  Symmetric two-sided log-spectrum.
      2.  Inverse FFT → real cepstrum c[n].
      3.  Lifter: double the causal half, zero the anti-causal half.
      4.  FFT(c * w) → minimum-phase complex spectrum.
      5.  IRFFT → causal time-domain signal.
    """
    n_half = n_fft // 2
    log_S = np.log(np.maximum(S_mag, 1e-12))   # length n_half + 1
    # Two-sided symmetric log-spectrum (length n_fft)
    S_full = np.empty(n_fft)
    S_full[0] = log_S[0]
    S_full[1:n_half] = log_S[1:n_half]
    S_full[n_half] = log_S[n_half]
    S_full[n_half + 1:] = log_S[n_half - 1:0:-1]
    c = np.fft.ifft(S_full).real                # real cepstrum
    # Minimum-phase lifter
    w = np.zeros(n_fft)
    w[0] = 1.0
    w[1:n_half] = 2.0
    w[n_half] = 1.0
    S_mp = np.exp(np.fft.fft(c * w))           # complex minimum-phase spectrum
    s = np.fft.irfft(S_mp[:n_half + 1], n=n_fft)
    return s.astype(np.float32)


# ---------------------------------------------------------------------------
# Registered STF families
# ---------------------------------------------------------------------------

@register("stf", "triangular")
def stf_triangular(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    dur = rng.uniform(*cfg.vt_duration_s)
    return gf.TriangularSTF(duration=dur), {"stf": "triangular", "duration": dur}


@register("stf", "half_sinusoid")
def stf_half_sinusoid(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    dur = rng.uniform(*cfg.vt_duration_s)
    return gf.HalfSinusoidSTF(duration=dur), {"stf": "half_sinusoid", "duration": dur}


@register("stf", "yoffe")
def stf_yoffe(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    dur = rng.uniform(0.1, 1.5)
    if hasattr(gf, "RegularizedYoffeSTF"):
        stf_obj = gf.RegularizedYoffeSTF(effective_duration=dur)
    else:
        # Fallback for Pyrocko < 2026: HalfSinusoidSTF has comparable omega^-2 roll-off
        stf_obj = gf.HalfSinusoidSTF(duration=dur)
    return stf_obj, {"stf": "yoffe", "effective_duration": dur}


@register("stf", "boxcar")
def stf_boxcar(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    dur = rng.uniform(2.0, 15.0) if event_class != "VT" else rng.uniform(0.1, 0.8)
    return gf.BoxcarSTF(duration=dur), {"stf": "boxcar", "duration": dur}


@register("stf", "tremor")
def stf_tremor(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    # TremorSTF: Gaussian-modulated sine — finite wave packet.
    tau_range = cfg.lf_tau_s if event_class == "LF" else cfg.dlf_tau_s
    fres_range = cfg.lf_fres_hz if event_class == "LF" else cfg.dlf_fres_hz
    dur = rng.uniform(*tau_range)
    f = rng.uniform(*fres_range)
    return gf.TremorSTF(duration=dur, frequency=f), \
        {"stf": "tremor", "duration": dur, "frequency": f}


@register("stf", "resonator")
def stf_resonator(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    fres_range = cfg.lf_fres_hz if event_class == "LF" else cfg.dlf_fres_hz
    tau_range = cfg.lf_tau_s if event_class == "LF" else cfg.dlf_tau_s
    fres = rng.uniform(*fres_range)
    tau = rng.uniform(*tau_range)
    return gf.ResonatorSTF(duration=tau, frequency=fres), \
        {"stf": "resonator", "tau": tau, "fres": fres}


@register("stf", "multimode")
def stf_multimode(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    fres_range = cfg.lf_fres_hz if event_class == "LF" else cfg.dlf_fres_hz
    tau_range = cfg.lf_tau_s if event_class == "LF" else cfg.dlf_tau_s
    fres = rng.uniform(*fres_range)
    tau = rng.uniform(*tau_range)
    n_modes = int(rng.randint(2, 5))
    amps, dt, info = _stf_multimode_resonator(rng, n_modes, fres, tau)
    stf_obj = _get_sampled_stf_cls(gf)(samples=amps, deltat=dt)
    return stf_obj, {"stf": "multimode", **info}


@register("stf", "multi_subevent")
def stf_multi_subevent(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    fres = rng.uniform(*cfg.dlf_fres_hz)
    tau = rng.uniform(1.0, 4.0)
    n_sub = int(rng.randint(2, 5))
    amps, dt, info = _stf_multi_subevent(rng, n_sub, fres, tau)
    stf_obj = _get_sampled_stf_cls(gf)(samples=amps, deltat=dt)
    return stf_obj, {"stf": "multi_subevent", **info}


@register("stf", "brune_spectral")
def stf_brune_spectral(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    """Brune-type spectral STF: ŝ(ω) = 1/(1+(ω/ωc)^n) · R(ω)  [Eq. 7 in paper].

    Uses minimum-phase cepstrum reconstruction to obtain a causal time-domain
    signal from the target amplitude spectrum.  An optional Lorentzian resonance
    factor R(ω) is added with probability 0.4 for DLF/LF/HYBRID events.
    """
    dt = 0.025
    n_fft = 2048  # 51.2 s at 40 sps — long enough for any DLF/LF envelope

    if event_class == "LF":
        fc = rng.uniform(*cfg.lf_fres_hz)
    elif event_class in ("DLF", "HYBRID"):
        fc = rng.uniform(*cfg.dlf_fres_hz)
    else:
        fc = rng.uniform(1.0, 15.0)

    n_exp = rng.uniform(1.5, 3.5)  # spectral amplitude falloff exponent

    has_res = rng.random() < 0.4 and event_class in ("LF", "DLF", "HYBRID")
    if has_res:
        res_hz = rng.uniform(*(cfg.lf_fres_hz if event_class == "LF"
                                else cfg.dlf_fres_hz))
        res_Q = rng.uniform(5.0, 30.0)
    else:
        res_hz = 0.0
        res_Q = 1.0

    # Frequency axis for one-sided spectrum (n_half+1 points)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    omega = 2.0 * np.pi * freqs
    omega_c = 2.0 * np.pi * max(fc, 1e-4)

    # Brune spectral shape
    S_mag = 1.0 / (1.0 + (omega / omega_c) ** n_exp)
    S_mag[0] = 1.0  # avoid log10(0) at DC

    # Optional Lorentzian resonance R(ω)
    if has_res:
        omega_r = 2.0 * np.pi * res_hz
        denom = np.sqrt((omega_r ** 2 - omega ** 2) ** 2
                        + (omega * omega_r / max(res_Q, 1e-2)) ** 2)
        R_mag = np.where(denom > 0.0, omega_r ** 2 / denom, 1.0)
        R_max = float(R_mag.max())
        if R_max > 0.0:
            R_mag /= R_max
        S_mag *= R_mag

    S_mag /= float(S_mag.max())

    meta = {
        "stf": "brune_spectral",
        "fc_hz": float(fc),
        "n_exp": float(n_exp),
        "has_resonance": has_res,
        "res_hz": float(res_hz),
        "res_Q": float(res_Q),
    }

    s = _minimum_phase_from_spectrum(S_mag, n_fft)
    stf_obj = _get_sampled_stf_cls(gf)(samples=s, deltat=dt)

    return stf_obj, meta


# ---------------------------------------------------------------------------
# Sampling entry point
# ---------------------------------------------------------------------------

def sample_stf(gf, rng, event_class: str, cfg,
               mix: Dict[str, float] = None) -> Tuple[Any, dict]:
    """Draw an STF from the class-specific mixture and call the registered function.

    Parameters
    ----------
    mix
        Override the default class mixture.  Keys must be registered STF names.
        If None, ``DEFAULT_STF_MIX[event_class]`` is used.
    """
    if mix is None:
        mix = DEFAULT_STF_MIX[event_class]

    families = list(mix.keys())
    weights = np.array([mix[f] for f in families], dtype=float)
    weights /= weights.sum()
    family = families[rng_choice_idx(rng, weights)]

    from .. import registry
    fn = registry.lookup("stf", family)
    return fn(gf, rng, event_class, cfg)
