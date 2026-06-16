"""Source-time-function families and sampling logic for synthetic waveform generation."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

# Probability distribution over STF families per event class.
STF_MIX: Dict[str, Dict[str, float]] = {
    "VT": {
        "triangular":    0.20,  # simple impulsive
        "half_sinusoid": 0.30,  # smooth impulsive (common in finite-fault models)
        "yoffe":         0.40,  # dynamically consistent (Brune equivalent)
        "boxcar":        0.10,  # long constant-slip window
    },
    "LF": {
        "resonator":     0.35,  # single-mode resonance
        "multimode":     0.30,  # multiple resonance modes
        "tremor":        0.20,  # Gaussian-modulated (wave packet)
        "boxcar":        0.15,  # tremor-like plateau
    },
    "DLF": {
        "resonator":     0.30,
        "multimode":     0.30,
        "multi_subevent": 0.25,  # cluster of sub-events
        "tremor":        0.15,
    },
    "HYBRID": {
        # HYBRID STF = brittle trigger + one of these (resonance/delay)
        "resonator":     0.40,
        "multimode":     0.35,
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


def _stf_multimode_resonator(rng, n_modes: int, fres_base: float,
                              tau_base: float, dt: float = 0.05):
    """Multi-mode resonator: sum of damped sinusoids.

    Real fluid-filled cracks resonate in a mode series, not at a single
    frequency.  This STF approximates that via n_modes harmonics with
    randomised amplitudes — physically closer to Chouet-type crack models
    than the single-resonator STF.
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
    """Staggered multi-sub-event sequence: n_sub small resonator pulses with
    random delays.  Represents the often-observed clustering behaviour of DLF
    events — exactly the case where step-function-based inversions fail
    (Hensch et al.).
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


def sample_stf(gf, rng, event_class: str, cfg) -> Tuple[Any, Dict]:
    """Return (stf, params) drawn from the STF-family distribution for event_class.

    Domain randomisation over STF families: instead of using a fixed STF per
    class we draw from a mixture of physically plausible families.  This makes
    the network robust against the (unknown) true source time function.
    """
    mix = STF_MIX[event_class]
    families = list(mix.keys())
    weights = np.array([mix[f] for f in families])
    weights /= weights.sum()
    family = families[rng_choice_idx(rng, weights)]

    # Pyrocko built-ins
    if family == "triangular":
        dur = rng.uniform(*cfg.vt_duration_s)
        return gf.TriangularSTF(duration=dur), {"stf": "triangular", "duration": dur}
    if family == "half_sinusoid":
        dur = rng.uniform(*cfg.vt_duration_s)
        return gf.HalfSinusoidSTF(duration=dur), {"stf": "half_sinusoid", "duration": dur}
    if family == "yoffe":
        # RegularizedYoffeSTF: dynamically consistent, omega^-2 spectrum,
        # correct high-frequency roll-off.  effective_duration ~ 1/corner_freq.
        dur = rng.uniform(0.1, 1.5)
        return gf.RegularizedYoffeSTF(effective_duration=dur), \
            {"stf": "yoffe", "effective_duration": dur}
    if family == "boxcar":
        dur = rng.uniform(2.0, 15.0) if event_class != "VT" else rng.uniform(0.1, 0.8)
        return gf.BoxcarSTF(duration=dur), {"stf": "boxcar", "duration": dur}
    if family == "tremor":
        # TremorSTF: Gaussian-modulated sine — finite wave packet.
        dur = rng.uniform(*(cfg.lf_tau_s if event_class == "LF" else cfg.dlf_tau_s))
        f = rng.uniform(*(cfg.lf_fres_hz if event_class == "LF" else cfg.dlf_fres_hz))
        return gf.TremorSTF(duration=dur, frequency=f), \
            {"stf": "tremor", "duration": dur, "frequency": f}
    if family == "resonator":
        fres = rng.uniform(*(cfg.lf_fres_hz if event_class == "LF" else cfg.dlf_fres_hz))
        tau = rng.uniform(*(cfg.lf_tau_s if event_class == "LF" else cfg.dlf_tau_s))
        return gf.ResonatorSTF(duration=tau, frequency=fres), \
            {"stf": "resonator", "tau": tau, "fres": fres}
    if family == "multimode":
        fres = rng.uniform(*(cfg.lf_fres_hz if event_class == "LF" else cfg.dlf_fres_hz))
        tau = rng.uniform(*(cfg.lf_tau_s if event_class == "LF" else cfg.dlf_tau_s))
        n_modes = int(rng.randint(2, 5))
        amps, dt, info = _stf_multimode_resonator(rng, n_modes, fres, tau)
        return gf.MultiTriangleSTF(deltat=dt, amplitudes=amps), \
            {"stf": "multimode", **info}
    if family == "multi_subevent":
        fres = rng.uniform(*cfg.dlf_fres_hz)
        tau = rng.uniform(1.0, 4.0)
        n_sub = int(rng.randint(2, 5))
        amps, dt, info = _stf_multi_subevent(rng, n_sub, fres, tau)
        return gf.MultiTriangleSTF(deltat=dt, amplitudes=amps), \
            {"stf": "multi_subevent", **info}

    raise ValueError(f"Unknown STF family: {family!r}")
