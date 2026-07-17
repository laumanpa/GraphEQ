#!/usr/bin/env -S python -m marimo edit --sandbox
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.23.3",
#     "numpy",
#     "matplotlib",
#     "pyrocko",
# ]
# ///
"""Interactive explorer for the source-time-function (STF) families used in
GraphEQ's synthesis pipeline (see src/grapheq/data/stf.py).

Run with:
    marimo edit --sandbox notebooks/stf_explorer.py
(uv installs the pinned dependencies above into an isolated sandbox venv.)
"""

import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import pyrocko.gf as gf

    return gf, mo, np, plt


@app.cell
def _(gf, np):
    # A gf.STF subclass that discretizes an arbitrary precomputed sample
    # sequence, mirroring src/grapheq/data/stf.py's `_get_sampled_stf_cls` —
    # needed so the multimode / multi_subevent / brune_spectral families (which
    # aren't backed by a Pyrocko-native STF class) can be fed to engine.process
    # below. Defined once here rather than inside the reactive compute cell so
    # the class object (and its guts registration) isn't rebuilt on every
    # slider drag.
    class SampledSTF(gf.STF):
        def __init__(self, samples, deltat: float, anchor: float = -1.0, **kwargs):
            gf.STF.__init__(self, **kwargs)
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

    return (SampledSTF,)


@app.cell
def _(mo):
    mo.md("""
    # STF explorer

    Interactively explore the source-time-function (STF) families used
    to synthesize VT / LF / DLF / HYBRID waveforms in GraphEQ. Pick a
    family below and drag its parameters — the plots update live.

    The six "built-in" families (triangular, half-sinusoid, regularized
    Yoffe, boxcar, tremor, resonator) are discretized with the real
    Pyrocko `gf.STF.discretize_t` implementation, so what you see here
    is exactly what the synthesis pipeline generates. The three
    "composite" families (multimode, multi-subevent, brune spectral) use
    the same pure-NumPy constructions as `src/grapheq/data/stf.py`.
    """)
    return


@app.cell
def _(mo):
    family = mo.ui.dropdown(
        options=[
            "triangular",
            "half_sinusoid",
            "yoffe",
            "boxcar",
            "tremor",
            "resonator",
            "multimode",
            "multi_subevent",
            "brune_spectral",
        ],
        value="triangular",
        label="STF family",
    )
    return (family,)


@app.cell
def _(mo):
    w_duration = mo.ui.slider(0.02, 20.0, step=0.01, value=1.0, show_value=True, label="duration / tau [s]")
    w_peak_ratio = mo.ui.slider(0.0, 1.0, step=0.01, value=0.5, show_value=True, label="peak_ratio")
    w_anchor = mo.ui.slider(-1.0, 1.0, step=0.1, value=0.0, show_value=True, label="anchor")
    w_exponent = mo.ui.radio(options=["1", "2"], value="1", label="exponent (half-sinusoid)")
    w_frequency = mo.ui.slider(0.1, 15.0, step=0.05, value=1.0, show_value=True, label="frequency [Hz]")
    w_n_modes = mo.ui.slider(2, 5, step=1, value=3, show_value=True, label="n_modes")
    w_n_sub = mo.ui.slider(2, 5, step=1, value=3, show_value=True, label="n_sub")
    w_fc = mo.ui.slider(0.1, 15.0, step=0.05, value=2.0, show_value=True, label="corner frequency fc [Hz]")
    w_n_exp = mo.ui.slider(1.0, 4.0, step=0.1, value=2.0, show_value=True, label="spectral falloff exponent n")
    w_has_res = mo.ui.checkbox(value=False, label="add Lorentzian resonance peak")
    w_res_hz = mo.ui.slider(0.1, 15.0, step=0.05, value=2.0, show_value=True, label="resonance frequency [Hz]")
    w_res_Q = mo.ui.slider(1.0, 50.0, step=0.5, value=10.0, show_value=True, label="resonance Q")
    w_dt = mo.ui.slider(0.005, 0.1, step=0.005, value=0.02, show_value=True, label="Δt sampling interval [s]")
    return (
        w_anchor,
        w_dt,
        w_duration,
        w_exponent,
        w_fc,
        w_frequency,
        w_has_res,
        w_n_exp,
        w_n_modes,
        w_n_sub,
        w_peak_ratio,
        w_res_Q,
        w_res_hz,
    )


@app.cell
def _(
    family,
    mo,
    w_anchor,
    w_dt,
    w_duration,
    w_exponent,
    w_fc,
    w_frequency,
    w_has_res,
    w_n_exp,
    w_n_modes,
    w_n_sub,
    w_peak_ratio,
    w_res_Q,
    w_res_hz,
):
    _controls = {
        "triangular": [w_duration, w_peak_ratio, w_anchor, w_dt],
        "half_sinusoid": [w_duration, w_anchor, w_exponent, w_dt],
        "yoffe": [w_duration, w_peak_ratio, w_anchor],
        "boxcar": [w_duration, w_anchor, w_dt],
        "tremor": [w_duration, w_frequency, w_dt],
        "resonator": [w_duration, w_frequency, w_dt],
        "multimode": [w_frequency, w_duration, w_n_modes],
        "multi_subevent": [w_frequency, w_duration, w_n_sub],
        "brune_spectral": [w_fc, w_n_exp, w_has_res, w_res_hz, w_res_Q],
    }
    controls = mo.vstack([family, mo.hstack(_controls[family.value], wrap=True, gap=1.5)])
    controls
    return


@app.cell
def _(mo):
    mo.md("""
    | family | description |
    | --- | --- |
    | `triangular` | Symmetric/asymmetric triangular pulse — simple VT rupture model. `peak_ratio` sets where the peak sits within the duration. |
    | `half_sinusoid` | Half-sine (or half-sine-squared for `exponent=2`) pulse. |
    | `yoffe` | Regularized Yoffe STF (Tinti et al. 2005) — kinematically consistent rupture pulse with a sharp onset and long tail; `peak_ratio` controls onset sharpness. |
    | `boxcar` | Constant-rate pulse over `duration`. |
    | `tremor` | Cosine-tapered sinusoid wave packet — volcanic tremor. |
    | `resonator` | Exponentially decaying sinusoid `exp(-t/tau)·sin(2πft)` — fluid resonance in a crack. |
    | `multimode` | Sum of `n_modes` damped-sinusoid resonances at ~harmonic frequencies (randomized amplitudes/phases each redraw). |
    | `multi_subevent` | `n_sub` staggered resonator sub-pulses — clustered DLF-like sequence (randomized timing/amplitude each redraw). |
    | `brune_spectral` | Minimum-phase time-domain pulse reconstructed from an ω⁻ⁿ Brune-type amplitude spectrum, with an optional Lorentzian resonance peak. |
    """)
    return


@app.cell
def _(
    SampledSTF,
    family,
    gf,
    np,
    w_anchor,
    w_dt,
    w_duration,
    w_exponent,
    w_fc,
    w_frequency,
    w_has_res,
    w_n_exp,
    w_n_modes,
    w_n_sub,
    w_peak_ratio,
    w_res_Q,
    w_res_hz,
):
    def _multimode_resonator(rng, n_modes, fres_base, tau_base, dt=0.05):
        freqs = [fres_base * (k + 1) * rng.uniform(0.9, 1.1) for k in range(n_modes)]
        taus = [tau_base / (k * 0.4 + 1.0) for k in range(n_modes)]
        amps = [1.0] + [rng.uniform(0.2, 0.6) for _ in range(n_modes - 1)]
        phases = [rng.uniform(0, 0.3 * np.pi) for _ in range(n_modes)]
        t = np.arange(0, 4 * max(taus), dt)
        y = np.zeros_like(t)
        for f, tau, A, phi in zip(freqs, taus, amps, phases):
            y += A * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + phi)
        return t, y

    def _multi_subevent(rng, n_sub, fres, tau, dt=0.05):
        delays = sorted(rng.uniform(0, 6.0) for _ in range(n_sub))
        amps = [rng.uniform(0.4, 1.0) for _ in range(n_sub)]
        t = np.arange(0, max(delays) + 4 * tau, dt)
        y = np.zeros_like(t)
        for d, A in zip(delays, amps):
            local = np.where(
                t >= d, A * np.exp(-(t - d) / tau) * np.sin(2 * np.pi * fres * (t - d)), 0.0
            )
            y += local
        return t, y

    def _minimum_phase_from_spectrum(S_mag, n_fft):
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
        return np.fft.irfft(S_mp[: n_half + 1], n=n_fft).astype(np.float32)

    def _brune_spectral(fc, n_exp, has_res, res_hz, res_Q, dt=0.025, n_fft=2048):
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        omega = 2.0 * np.pi * freqs
        omega_c = 2.0 * np.pi * max(fc, 1e-4)
        S_mag = 1.0 / (1.0 + (omega / omega_c) ** n_exp)
        S_mag[0] = 1.0
        if has_res:
            omega_r = 2.0 * np.pi * res_hz
            denom = np.sqrt((omega_r**2 - omega**2) ** 2 + (omega * omega_r / max(res_Q, 1e-2)) ** 2)
            R_mag = np.where(denom > 0.0, omega_r**2 / denom, 1.0)
            R_max = float(R_mag.max())
            if R_max > 0.0:
                R_mag /= R_max
            S_mag *= R_mag
        S_mag /= float(S_mag.max())
        s = _minimum_phase_from_spectrum(S_mag, n_fft)
        t = np.arange(len(s)) * dt
        return t, s

    _fam = family.value
    _rng = np.random.default_rng(0)
    _meta = {}

    if _fam == "triangular":
        _dt = w_dt.value
        _stf = gf.TriangularSTF(duration=w_duration.value, peak_ratio=w_peak_ratio.value, anchor=w_anchor.value)
        times, amplitudes = _stf.discretize_t(_dt, tref=0.0)
        amp = amplitudes / _dt
        y_label = "moment rate density [1/s]  (∫ = 1)"
        _meta = {"duration": w_duration.value, "peak_ratio": w_peak_ratio.value, "anchor": w_anchor.value,
                 "effective_duration": _stf.effective_duration}
    elif _fam == "half_sinusoid":
        _dt = w_dt.value
        _stf = gf.HalfSinusoidSTF(duration=w_duration.value, anchor=w_anchor.value, exponent=int(w_exponent.value))
        times, amplitudes = _stf.discretize_t(_dt, tref=0.0)
        amp = amplitudes / _dt
        y_label = "moment rate density [1/s]  (∫ = 1)"
        _meta = {"duration": w_duration.value, "anchor": w_anchor.value, "exponent": int(w_exponent.value),
                 "effective_duration": _stf.effective_duration}
    elif _fam == "yoffe":
        _dt = 0.01
        _stf = gf.RegularizedYoffeSTF(effective_duration=w_duration.value, peak_ratio=w_peak_ratio.value, anchor=w_anchor.value)
        times, amplitudes = _stf.discretize_t(_dt, tref=0.0)
        amp = amplitudes / _dt
        y_label = "moment rate density [1/s]  (∫ = 1)"
        _meta = {"duration": w_duration.value, "peak_ratio": w_peak_ratio.value, "anchor": w_anchor.value}
    elif _fam == "boxcar":
        _dt = w_dt.value
        _stf = gf.BoxcarSTF(duration=w_duration.value, anchor=w_anchor.value)
        times, amplitudes = _stf.discretize_t(_dt, tref=0.0)
        amp = amplitudes / _dt
        y_label = "moment rate density [1/s]  (∫ = 1)"
        _meta = {"duration": w_duration.value, "anchor": w_anchor.value}
    elif _fam == "tremor":
        _dt = w_dt.value
        _stf = gf.TremorSTF(duration=w_duration.value, frequency=w_frequency.value)
        times, amplitudes = _stf.discretize_t(_dt, tref=0.0)
        amp = amplitudes / _dt
        y_label = "amplitude (unnormalized) [1/s]"
        _meta = {"duration": w_duration.value, "frequency": w_frequency.value}
    elif _fam == "resonator":
        _dt = w_dt.value
        _stf = gf.ResonatorSTF(duration=w_duration.value, frequency=w_frequency.value)
        times, amplitudes = _stf.discretize_t(_dt, tref=0.0)
        amp = amplitudes
        y_label = "amplitude (unnormalized)"
        _meta = {"tau": w_duration.value, "frequency": w_frequency.value}
    elif _fam == "multimode":
        _dt = 0.05
        times, amp = _multimode_resonator(_rng, int(w_n_modes.value), w_frequency.value, w_duration.value, dt=_dt)
        y_label = "amplitude (peak-normalized, arb. units)"
        _meta = {"fres_base": w_frequency.value, "tau_base": w_duration.value, "n_modes": int(w_n_modes.value)}
    elif _fam == "multi_subevent":
        _dt = 0.05
        times, amp = _multi_subevent(_rng, int(w_n_sub.value), w_frequency.value, w_duration.value, dt=_dt)
        y_label = "amplitude (peak-normalized, arb. units)"
        _meta = {"fres": w_frequency.value, "tau": w_duration.value, "n_sub": int(w_n_sub.value)}
    else:  # brune_spectral
        times, amp = _brune_spectral(w_fc.value, w_n_exp.value, w_has_res.value, w_res_hz.value, w_res_Q.value)
        y_label = "amplitude (peak-normalized, arb. units)"
        _meta = {"fc_hz": w_fc.value, "n_exp": w_n_exp.value, "has_resonance": w_has_res.value,
                 "res_hz": w_res_hz.value if w_has_res.value else None,
                 "res_Q": w_res_Q.value if w_has_res.value else None}
        _dt = 0.025

    times = np.asarray(times, dtype=float)
    amp = np.asarray(amp, dtype=float)
    _peak = np.max(np.abs(amp))
    if _fam in ("multimode", "multi_subevent", "brune_spectral") and _peak > 0:
        amp = amp / _peak

    # A real pyrocko gf.STF object usable by engine.process further down: the
    # built-in families already constructed one (`_stf`); the composite
    # families need their raw samples wrapped via SampledSTF.
    if _fam in ("multimode", "multi_subevent", "brune_spectral"):
        stf_obj = SampledSTF(samples=amp, deltat=_dt)
    else:
        stf_obj = _stf

    meta = {"stf": _fam, **_meta}
    dt_used = _dt
    return amp, dt_used, meta, stf_obj, times, y_label


@app.cell
def _(amp, dt_used, meta, np, plt, times, y_label):
    fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(10, 3.5))

    ax_t.plot(times, amp, color="tab:blue", lw=1.5)
    ax_t.axhline(0, color="0.7", lw=0.8, zorder=0)
    ax_t.set_xlabel("time [s]")
    ax_t.set_ylabel(y_label)
    ax_t.set_title(meta["stf"])

    n_fft = max(1024, int(2 ** np.ceil(np.log2(max(len(amp) * 4, 1024)))))
    spec = np.abs(np.fft.rfft(amp, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=dt_used)
    spec = spec / max(spec.max(), 1e-30)
    ax_f.loglog(freqs[1:], spec[1:], color="tab:orange", lw=1.2)
    ax_f.set_xlabel("frequency [Hz]")
    ax_f.set_ylabel("normalized amplitude spectrum")
    ax_f.set_xlim(max(freqs[1], 1e-2), 1 / (2 * dt_used))
    ax_f.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig
    return


@app.cell
def _(meta, mo):
    mo.md(f"**parameters:** `{meta}`")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Waveform modeling with a Green's function store

    Model the waveform this STF would produce at a station, using a real
    Pyrocko Green's function store (`gf.LocalEngine.process`). This
    section does **not** recompute automatically as you move the STF
    sliders above — it only (re)runs when you press **Run**, since GF
    synthesis is comparatively expensive.
    """)
    return


@app.cell
def _(mo):
    w_store_superdir = mo.ui.text(
        value="/home/plaumann/MT_Moersdorf/gf_stores", label="store_superdir", full_width=True
    )
    w_store_id = mo.ui.text(value="eifel_hao", label="store_id")
    w_quantity = mo.ui.dropdown(
        options=["displacement", "velocity", "acceleration"], value="displacement", label="quantity"
    )
    w_channels = mo.ui.multiselect(options=["Z", "N", "E"], value=["Z", "N", "E"], label="channels")
    w_dist_km = mo.ui.slider(0.1, 50.0, step=0.1, value=5.0, show_value=True, label="distance [km]")
    w_az_deg = mo.ui.slider(0.0, 360.0, step=1.0, value=0.0, show_value=True, label="azimuth [deg]")
    w_depth_km = mo.ui.slider(0.05, 15.0, step=0.05, value=1.5, show_value=True, label="source depth [km]")
    w_magnitude = mo.ui.slider(-1.0, 4.0, step=0.1, value=1.0, show_value=True, label="magnitude Mw")
    w_strike = mo.ui.slider(0.0, 360.0, step=1.0, value=30.0, show_value=True, label="strike [deg]")
    w_dip = mo.ui.slider(0.0, 90.0, step=1.0, value=60.0, show_value=True, label="dip [deg]")
    w_rake = mo.ui.slider(-180.0, 180.0, step=1.0, value=-90.0, show_value=True, label="rake [deg]")
    run_button = mo.ui.run_button(label="▶ Run waveform modeling")
    return (
        run_button,
        w_az_deg,
        w_channels,
        w_depth_km,
        w_dip,
        w_dist_km,
        w_magnitude,
        w_quantity,
        w_rake,
        w_store_id,
        w_store_superdir,
        w_strike,
    )


@app.cell
def _(
    mo,
    run_button,
    w_az_deg,
    w_channels,
    w_depth_km,
    w_dip,
    w_dist_km,
    w_magnitude,
    w_quantity,
    w_rake,
    w_store_id,
    w_store_superdir,
    w_strike,
):
    mo.vstack(
        [
            mo.hstack([w_store_superdir], widths="equal"),
            mo.hstack([w_store_id, w_quantity, w_channels], gap=1.5),
            mo.hstack([w_dist_km, w_az_deg, w_depth_km], gap=1.5),
            mo.hstack([w_magnitude, w_strike, w_dip, w_rake], gap=1.5),
            run_button,
        ]
    )
    return


@app.cell
def _(
    family,
    gf,
    mo,
    np,
    run_button,
    stf_obj,
    w_az_deg,
    w_channels,
    w_depth_km,
    w_dip,
    w_dist_km,
    w_magnitude,
    w_quantity,
    w_rake,
    w_store_id,
    w_store_superdir,
    w_strike,
):
    mo.stop(
        not run_button.value,
        mo.md("_Click **Run waveform modeling** above to synthesize a waveform with the STF currently selected."
              " Changing sliders afterwards will not update this section until Run is pressed again._"),
    )

    import pyrocko.moment_tensor as pmt

    wf_error = None
    wf_traces = []
    try:
        engine = gf.LocalEngine(store_superdirs=[w_store_superdir.value])
        store = engine.get_store(w_store_id.value)

        M0 = pmt.magnitude_to_moment(w_magnitude.value)
        mt = pmt.MomentTensor(strike=w_strike.value, dip=w_dip.value, rake=w_rake.value, scalar_moment=M0)
        mnn, mee, mdd, mne, mnd, med = mt.m6()

        az_rad = np.deg2rad(w_az_deg.value)
        dist_m = w_dist_km.value * 1000.0
        north, east = dist_m * np.cos(az_rad), dist_m * np.sin(az_rad)

        source = gf.MTSource(
            lat=0.0, lon=0.0, depth=w_depth_km.value * 1000.0,
            mnn=mnn, mee=mee, mdd=mdd, mne=mne, mnd=mnd, med=med,
            stf=stf_obj, stf_mode="post",
        )
        wf_targets = [
            gf.Target(
                lat=0.0, lon=0.0, north_shift=north, east_shift=east,
                store_id=w_store_id.value, quantity=w_quantity.value,
                codes=("", "SYN", "", cha), interpolation="multilinear",
            )
            for cha in w_channels.value
        ]
        if not wf_targets:
            wf_error = "Select at least one channel."
        else:
            wf_traces = engine.process(source, wf_targets).pyrocko_traces()
    except Exception as e:
        wf_error = f"{type(e).__name__}: {e}"

    wf_title = f"{family.value} @ dist={w_dist_km.value:.1f} km, az={w_az_deg.value:.0f}°, depth={w_depth_km.value:.2f} km, Mw={w_magnitude.value:.1f}"
    return wf_error, wf_title, wf_traces


@app.cell
def _(mo, plt, wf_error, wf_title, wf_traces):
    # NB: the branch output must be assigned to a variable and displayed as
    # the cell's own last top-level statement — marimo's auto-display only
    # looks at the last top-level expression, it does not reach into if/else
    # branches, so `fig2` (or `mo.md(...)`) left dangling inside a branch is
    # silently dropped rather than shown.
    if wf_error is not None:
        wf_output = mo.md(f"**Waveform modeling failed:** `{wf_error}`")
    elif not wf_traces:
        wf_output = mo.md("_No traces to show._")
    else:
        fig2, axes2 = plt.subplots(len(wf_traces), 1, figsize=(9, 1.8 * len(wf_traces)), sharex=True)
        axes2 = [axes2] if len(wf_traces) == 1 else list(axes2)
        for _ax, _tr in zip(axes2, wf_traces):
            _t = _tr.get_xdata()
            _ax.plot(_t, _tr.ydata, color="tab:green", lw=1.0)
            _ax.set_ylabel(_tr.channel)
            _ax.axhline(0, color="0.7", lw=0.6, zorder=0)
        axes2[-1].set_xlabel("time [s]")
        axes2[0].set_title(wf_title, fontsize=10)
        fig2.tight_layout()
        wf_output = fig2
    wf_output
    return


if __name__ == "__main__":
    app.run()
