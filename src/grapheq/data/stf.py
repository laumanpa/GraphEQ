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
        "resonator":  0.35,
        "multimode":  0.30,
        "tremor":     0.20,
        "boxcar":     0.15,
    },
    "DLF": {
        "resonator":     0.30,
        "multimode":     0.30,
        "multi_subevent": 0.25,
        "tremor":        0.15,
    },
    "HYBRID": {
        "resonator":      0.40,
        "multimode":      0.35,
        "multi_subevent": 0.25,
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
    # RegularizedYoffeSTF: dynamically consistent, omega^-2 spectrum.
    dur = rng.uniform(0.1, 1.5)
    return gf.RegularizedYoffeSTF(effective_duration=dur), \
        {"stf": "yoffe", "effective_duration": dur}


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
    return gf.MultiTriangleSTF(deltat=dt, amplitudes=amps), \
        {"stf": "multimode", **info}


@register("stf", "multi_subevent")
def stf_multi_subevent(gf, rng, event_class: str, cfg) -> Tuple[Any, dict]:
    fres = rng.uniform(*cfg.dlf_fres_hz)
    tau = rng.uniform(1.0, 4.0)
    n_sub = int(rng.randint(2, 5))
    amps, dt, info = _stf_multi_subevent(rng, n_sub, fres, tau)
    return gf.MultiTriangleSTF(deltat=dt, amplitudes=amps), \
        {"stf": "multi_subevent", **info}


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
