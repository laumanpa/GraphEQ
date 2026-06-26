"""STF identifiable summary statistics psi_STF.

Renders each STF family to a time-domain signal and computes five spectral
summary statistics that discriminate event classes (VT vs LF vs DLF):

    fc_hz       - median-power frequency (corner frequency proxy) [Hz]
    n_falloff   - high-frequency spectral amplitude power-law slope
    dur_s       - full-width duration at 10% of peak amplitude [s]
    centroid_hz - power-weighted spectral centroid [Hz]
    complexity  - normalised spectral entropy [0, 1]

These are stored in the Graph dataclass (schema v2) and supervised by the
STFParamHead during training.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# STF rendering — one function per family
# ---------------------------------------------------------------------------

def _render_stf(stf_dict: dict, dt: float = 0.025) -> np.ndarray:
    """Render an STF dict to a peak-normalised time-domain amplitude array."""
    family = stf_dict.get("stf", "triangular")

    if family == "triangular":
        dur = float(stf_dict.get("duration", 1.0))
        n = max(4, int(dur / dt) + 4)
        t = np.arange(n) * dt
        half = dur / 2.0
        y = np.maximum(0.0, 1.0 - np.abs(t - half) / max(half, dt))

    elif family == "half_sinusoid":
        dur = float(stf_dict.get("duration", 1.0))
        n = max(4, int(dur / dt) + 4)
        t = np.arange(n) * dt
        y = np.where(t <= dur, np.sin(np.pi * t / max(dur, dt)), 0.0)
        y = np.maximum(y, 0.0)

    elif family == "yoffe":
        # Approximate regularised Yoffe as Brune pulse: (t/tau)*exp(-t/tau)
        dur = float(stf_dict.get("effective_duration",
                                  stf_dict.get("duration", 1.0)))
        tau = max(dur / 2.0, dt)
        n = max(4, int(dur * 5 / dt))
        t = np.arange(n) * dt
        y = (t / tau) * np.exp(-t / tau)

    elif family == "boxcar":
        dur = float(stf_dict.get("duration", 1.0))
        n = max(4, int(dur / dt) + 4)
        t = np.arange(n) * dt
        y = np.where(t <= dur, 1.0, 0.0)

    elif family == "tremor":
        dur = float(stf_dict.get("duration", 2.0))
        freq = float(stf_dict.get("frequency", 1.0))
        n = max(4, int(dur * 3 / dt))
        t = np.arange(n) * dt
        sigma = max(dur / 3.0, dt)
        envelope = np.exp(-0.5 * ((t - dur) / sigma) ** 2)
        y = envelope * np.sin(2.0 * np.pi * freq * t)

    elif family == "resonator":
        tau = float(stf_dict.get("tau", 2.0))
        fres = float(stf_dict.get("fres", 1.0))
        n = max(4, int(tau * 6 / dt))
        t = np.arange(n) * dt
        y = np.exp(-t / max(tau, dt)) * np.sin(2.0 * np.pi * fres * t)

    elif family == "multimode":
        freqs = [float(v) for v in stf_dict.get("freqs", [1.0])]
        taus = [float(v) for v in stf_dict.get("taus", [2.0])]
        amps = [float(v) for v in stf_dict.get("amps", [1.0])]
        n = max(4, int(max(taus) * 6 / dt))
        t = np.arange(n) * dt
        y = np.zeros(n)
        for f, tau, A in zip(freqs, taus, amps):
            y += A * np.exp(-t / max(tau, dt)) * np.sin(2.0 * np.pi * f * t)

    elif family == "multi_subevent":
        delays = [float(v) for v in stf_dict.get("delays", [0.0])]
        amps = [float(v) for v in stf_dict.get("amps", [1.0])]
        fres = float(stf_dict.get("fres", 1.0))
        tau = float(stf_dict.get("tau", 2.0))
        n = max(4, int((max(delays) + tau * 6) / dt))
        t = np.arange(n) * dt
        y = np.zeros(n)
        for d, A in zip(delays, amps):
            mask = t >= d
            y[mask] += (A * np.exp(-(t[mask] - d) / max(tau, dt))
                        * np.sin(2.0 * np.pi * fres * (t[mask] - d)))

    elif family == "hybrid":
        trigger_family = stf_dict.get("trigger_stf", "triangular")
        trigger_dur = float(stf_dict.get("trigger_duration", 0.1))
        if trigger_family == "yoffe":
            trig_d = {"stf": "yoffe", "effective_duration": trigger_dur}
        else:
            trig_d = {"stf": trigger_family, "duration": trigger_dur}
        y_trigger = _render_stf(trig_d, dt)

        res_family = stf_dict.get("res_stf", "multi_subevent")
        if res_family == "multi_subevent":
            res_d = {
                "stf": "multi_subevent",
                "delays": stf_dict.get("res_delays", [0.0]),
                "amps": stf_dict.get("res_amps", [1.0]),
                "n_sub": stf_dict.get("res_n_sub", 1),
                "fres": float(stf_dict.get("res_fres", 1.0)),
                "tau": float(stf_dict.get("res_tau", 1.0)),
            }
        elif res_family == "resonator":
            res_d = {
                "stf": "resonator",
                "tau": float(stf_dict.get("res_tau", 1.0)),
                "fres": float(stf_dict.get("res_fres", 1.0)),
            }
        else:
            res_d = {"stf": res_family,
                     "duration": float(stf_dict.get("res_tau", 1.0))}
        y_res = _render_stf(res_d, dt)

        n_pad = max(len(y_trigger), len(y_res))
        y_t = np.pad(y_trigger, (0, n_pad - len(y_trigger)))
        y_r = np.pad(y_res, (0, n_pad - len(y_res)))
        ratio = float(stf_dict.get("trigger_ratio", 0.5))
        y = ratio * y_t + (1.0 - ratio) * y_r

    else:
        # Fallback: short triangular pulse
        dur = float(stf_dict.get("duration", stf_dict.get("tau", 1.0)))
        n = max(4, int(dur / dt) + 4)
        t = np.arange(n) * dt
        half = dur / 2.0
        y = np.maximum(0.0, 1.0 - np.abs(t - half) / max(half, dt))

    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0.0:
        y /= peak
    return y


# ---------------------------------------------------------------------------
# Spectral summary computation
# ---------------------------------------------------------------------------

def compute_stf_summary(stf_dict: dict, dt: float = 0.025,
                         fmin: float = 0.1, fmax: float = 20.0) -> dict:
    """Compute psi_STF from a catalog STF dict.

    Returns a dict with keys: fc_hz, n_falloff, dur_s, centroid_hz, complexity.
    All values NaN if the STF cannot be rendered or the spectrum is trivial.
    """
    _nan = {"fc_hz": float("nan"), "n_falloff": float("nan"),
            "dur_s": float("nan"), "centroid_hz": float("nan"),
            "complexity": float("nan")}
    if not stf_dict:
        return _nan

    try:
        y = _render_stf(stf_dict, dt=dt)
    except Exception:
        return _nan

    if len(y) < 4 or float(np.max(np.abs(y))) == 0.0:
        return _nan

    # Duration: full-width at 10% of peak amplitude
    y_abs = np.abs(y)
    thresh = 0.1 * float(y_abs.max())
    above = np.where(y_abs >= thresh)[0]
    dur_s = float((above[-1] - above[0]) * dt) if len(above) >= 2 else float(len(y) * dt)

    # Spectrum: next power of 2 >= max(len(y), 512) for speed
    n_fft = max(len(y), 512)
    n_fft = 1 << (n_fft - 1).bit_length()
    Y = np.fft.rfft(y.astype(np.float64), n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    power = np.abs(Y) ** 2

    band = (freqs >= fmin) & (freqs <= fmax) & (freqs > 0)
    if not band.any():
        return _nan

    f = freqs[band]
    p = power[band]
    p_total = float(p.sum())
    if p_total == 0.0:
        return _nan

    # fc_hz: median-power frequency (robust for both simple and resonant spectra)
    cum = np.cumsum(p)
    idx_fc = int(np.searchsorted(cum, cum[-1] * 0.5))
    fc_hz = float(f[min(idx_fc, len(f) - 1)])

    # n_falloff: amplitude spectral slope above fc in log-log space
    hi = (f >= fc_hz) & (p > 0)
    if int(hi.sum()) >= 3:
        log_f = np.log10(f[hi])
        log_p = np.log10(p[hi] + 1e-40)
        slope = float(np.polyfit(log_f, log_p, 1)[0])
        # Power slope = 2 * amplitude slope; return amplitude slope (positive = falling)
        n_falloff = float(np.clip(-slope / 2.0, -2.0, 8.0))
    else:
        n_falloff = float("nan")

    # centroid_hz: power-weighted mean frequency
    centroid_hz = float(np.sum(f * p) / p_total)

    # complexity: normalised spectral entropy
    p_norm = p / p_total
    p_norm = np.maximum(p_norm, 1e-40)
    entropy = float(-np.sum(p_norm * np.log(p_norm)))
    max_entropy = float(np.log(float(len(p))))
    complexity = float(np.clip(entropy / max_entropy, 0.0, 1.0)) if max_entropy > 0 else 0.0

    return {
        "fc_hz":       fc_hz,
        "n_falloff":   n_falloff,
        "dur_s":       dur_s,
        "centroid_hz": centroid_hz,
        "complexity":  complexity,
    }
