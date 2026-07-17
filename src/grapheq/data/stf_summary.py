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
# Spectral → time-domain helper (minimum-phase cepstrum)
# ---------------------------------------------------------------------------

def _minimum_phase_from_spectrum(S_mag: np.ndarray, n_fft: int) -> np.ndarray:
    """Reconstruct causal minimum-phase signal from one-sided amplitude spectrum.

    S_mag : length n_fft // 2 + 1.
    """
    n_half = n_fft // 2
    log_S = np.log(np.maximum(S_mag, 1e-12))
    S_full = np.empty(n_fft)
    S_full[0] = log_S[0]
    S_full[1:n_half] = log_S[1:n_half]
    S_full[n_half] = log_S[n_half]
    S_full[n_half + 1:] = log_S[n_half - 1:0:-1]
    c = np.fft.ifft(S_full).real
    w = np.zeros(n_fft)
    w[0] = 1.0
    w[1:n_half] = 2.0
    w[n_half] = 1.0
    S_mp = np.exp(np.fft.fft(c * w))
    return np.fft.irfft(S_mp[:n_half + 1], n=n_fft).astype(np.float32)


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

    elif family == "brune_spectral":
        fc = float(stf_dict.get("fc_hz", 2.0))
        n_exp = float(stf_dict.get("n_exp", 2.0))
        has_res = bool(stf_dict.get("has_resonance", False))
        res_hz = float(stf_dict.get("res_hz", 1.0))
        res_Q = float(stf_dict.get("res_Q", 10.0))
        n_fft = 2048
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        omega = 2.0 * np.pi * freqs
        omega_c = 2.0 * np.pi * max(fc, 1e-4)
        S_mag = 1.0 / (1.0 + (omega / omega_c) ** n_exp)
        S_mag[0] = 1.0
        if has_res and res_hz > 0.0:
            omega_r = 2.0 * np.pi * res_hz
            denom = np.sqrt((omega_r ** 2 - omega ** 2) ** 2
                            + (omega * omega_r / max(res_Q, 1e-2)) ** 2)
            R_mag = np.where(denom > 0.0, omega_r ** 2 / denom, 1.0)
            r_max = float(R_mag.max())
            if r_max > 0.0:
                R_mag /= r_max
            S_mag *= R_mag
        S_mag /= float(S_mag.max())
        y = _minimum_phase_from_spectrum(S_mag, n_fft)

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
