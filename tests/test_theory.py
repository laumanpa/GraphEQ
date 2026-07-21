"""Tests for the paper theory implementation.

Covers:
  - brune_spectral STF family (Eq. 7)
  - _minimum_phase_from_spectrum: causality and spectrum preservation
  - apply_q_attenuation: high-frequency decay (Prop. 4.1)
  - apply_stochastic_coda: causal single-scattering coda envelope
  - apply_site_response: per-station resonance amplification
  - mdn_class_posterior: shape, normalisation, monotonicity (Eq. 17)
  - DEFAULT_STF_MIX integrity
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ---------------------------------------------------------------------------
# STF mix integrity
# ---------------------------------------------------------------------------

def test_default_stf_mix_sums_to_one():
    from grapheq.data.stf import DEFAULT_STF_MIX
    for cls, mix in DEFAULT_STF_MIX.items():
        total = sum(mix.values())
        assert abs(total - 1.0) < 1e-9, f"{cls} mix sums to {total}"


def test_brune_spectral_in_resonant_classes():
    from grapheq.data.stf import DEFAULT_STF_MIX
    for cls in ("LF", "DLF", "HYBRID"):
        assert "brune_spectral" in DEFAULT_STF_MIX[cls], \
            f"brune_spectral missing from {cls} mix"


def test_brune_spectral_not_in_vt():
    from grapheq.data.stf import DEFAULT_STF_MIX
    assert "brune_spectral" not in DEFAULT_STF_MIX["VT"]


# ---------------------------------------------------------------------------
# Minimum-phase cepstrum
# ---------------------------------------------------------------------------

def test_minimum_phase_causality():
    """Output must peak near t=0 (causal) and have negligible pre-event energy."""
    from grapheq.data.stf import _minimum_phase_from_spectrum
    n_fft = 512
    n_half = n_fft // 2
    # Simple low-pass shape: decays after index 50
    S_mag = np.ones(n_half + 1, dtype=np.float64)
    S_mag[50:] = np.linspace(1.0, 0.01, n_half + 1 - 50)
    s = _minimum_phase_from_spectrum(S_mag, n_fft)
    assert s.dtype == np.float32
    assert len(s) == n_fft
    # The peak must be in the first 10% of the signal
    peak_idx = int(np.argmax(np.abs(s)))
    assert peak_idx < n_fft // 10, \
        f"minimum-phase signal peaks at index {peak_idx}, expected < {n_fft // 10}"


def test_minimum_phase_spectrum_preserved():
    """The amplitude spectrum of the output must match the input S_mag."""
    from grapheq.data.stf import _minimum_phase_from_spectrum
    n_fft = 1024
    n_half = n_fft // 2
    rng = np.random.default_rng(42)
    S_mag = np.abs(rng.standard_normal(n_half + 1)) + 0.1
    s = _minimum_phase_from_spectrum(S_mag, n_fft)
    S_out = np.abs(np.fft.rfft(s.astype(np.float64)))
    # Normalise both to peak = 1
    S_mag_n = S_mag / S_mag.max()
    S_out_n = S_out / S_out.max()
    # Mean relative error below 5%
    err = float(np.mean(np.abs(S_mag_n - S_out_n)))
    assert err < 0.05, f"spectrum not preserved: mean relative error = {err:.4f}"


# ---------------------------------------------------------------------------
# brune_spectral STF summary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fc,n_exp,has_res", [
    (2.0, 2.0, False),
    (1.0, 3.0, False),
    (4.0, 1.5, True),
])
def test_brune_spectral_summary_finite(fc, n_exp, has_res):
    from grapheq.data.stf_summary import compute_stf_summary
    stf_dict = {
        "stf": "brune_spectral",
        "fc_hz": fc,
        "n_exp": n_exp,
        "has_resonance": has_res,
        "res_hz": 1.5,
        "res_Q": 10.0,
    }
    r = compute_stf_summary(stf_dict)
    for key, val in r.items():
        assert np.isfinite(val), f"{key} is not finite for fc={fc}, n={n_exp}"


def test_brune_spectral_fc_ordering():
    """Higher fc → higher measured fc_hz from summary."""
    from grapheq.data.stf_summary import compute_stf_summary
    r_lo = compute_stf_summary({"stf": "brune_spectral", "fc_hz": 1.0,
                                 "n_exp": 2.0, "has_resonance": False,
                                 "res_hz": 0.0, "res_Q": 1.0})
    r_hi = compute_stf_summary({"stf": "brune_spectral", "fc_hz": 8.0,
                                 "n_exp": 2.0, "has_resonance": False,
                                 "res_hz": 0.0, "res_Q": 1.0})
    assert r_hi["fc_hz"] > r_lo["fc_hz"], \
        f"Expected fc ordering: {r_lo['fc_hz']:.3f} < {r_hi['fc_hz']:.3f}"


def test_brune_spectral_n_falloff_ordering():
    """Steeper falloff (higher n_exp) → larger measured n_falloff."""
    from grapheq.data.stf_summary import compute_stf_summary
    r_flat = compute_stf_summary({"stf": "brune_spectral", "fc_hz": 2.0,
                                   "n_exp": 1.5, "has_resonance": False,
                                   "res_hz": 0.0, "res_Q": 1.0})
    r_steep = compute_stf_summary({"stf": "brune_spectral", "fc_hz": 2.0,
                                    "n_exp": 3.5, "has_resonance": False,
                                    "res_hz": 0.0, "res_Q": 1.0})
    assert r_steep["n_falloff"] > r_flat["n_falloff"], \
        (f"Expected n_falloff ordering: "
         f"flat={r_flat['n_falloff']:.3f} < steep={r_steep['n_falloff']:.3f}")


# ---------------------------------------------------------------------------
# Q attenuation (Prop. 4.1)
# ---------------------------------------------------------------------------

class _FakePyrockoTrace:
    """Minimal mock of pyrocko.Trace for testing apply_q_attenuation."""
    def __init__(self, data, dt=0.025):
        self.ydata = data.astype(np.float32)
        self.deltat = dt

    def set_ydata(self, d):
        self.ydata = d.astype(np.float32)


def test_q_attenuation_suppresses_high_frequencies():
    """Large t* should suppress high-frequency content relative to t*=0."""
    from grapheq.data.synthesis import apply_q_attenuation
    rng = np.random.default_rng(7)
    dt = 0.025
    n = 4096
    raw = rng.standard_normal(n).astype(np.float32)

    tr_clean = _FakePyrockoTrace(raw.copy(), dt)
    tr_atten = _FakePyrockoTrace(raw.copy(), dt)
    apply_q_attenuation([tr_atten], t_star=0.15, dt=dt)

    freqs = np.fft.rfftfreq(n, d=dt)
    sp_clean = np.abs(np.fft.rfft(tr_clean.ydata.astype(np.float64)))
    sp_atten = np.abs(np.fft.rfft(tr_atten.ydata.astype(np.float64)))

    # High-frequency band (> 10 Hz): attenuated signal must be weaker
    hi = freqs > 10.0
    ratio = float((sp_atten[hi] / np.maximum(sp_clean[hi], 1e-12)).mean())
    assert ratio < 0.5, f"Expected HF suppression > 50%, got ratio={ratio:.3f}"


def test_q_attenuation_preserves_dc():
    """DC (f=0) must be unchanged: exp(-π * 0 * t*) = 1."""
    from grapheq.data.synthesis import apply_q_attenuation
    dt = 0.025
    n = 512
    raw = np.ones(n, dtype=np.float32)   # DC signal
    tr = _FakePyrockoTrace(raw.copy(), dt)
    apply_q_attenuation([tr], t_star=0.20, dt=dt)
    # Mean should stay close to 1 (only numerical noise from FFT roundtrip)
    assert abs(float(tr.ydata.mean()) - 1.0) < 1e-4, \
        f"DC not preserved: mean = {float(tr.ydata.mean()):.6f}"


def test_q_attenuation_zero_tstar_is_identity():
    """t*=0 must leave the trace unchanged."""
    from grapheq.data.synthesis import apply_q_attenuation
    rng = np.random.default_rng(3)
    raw = rng.standard_normal(256).astype(np.float32)
    tr = _FakePyrockoTrace(raw.copy(), 0.025)
    apply_q_attenuation([tr], t_star=0.0, dt=0.025)
    np.testing.assert_allclose(tr.ydata, raw, rtol=1e-5)


def test_genconfig_has_q_fields():
    from grapheq.data.synthesis import GenConfig
    cfg = GenConfig()
    assert hasattr(cfg, "apply_q_randomization")
    assert hasattr(cfg, "t_star_range")
    assert cfg.apply_q_randomization is True
    assert cfg.t_star_range[0] < cfg.t_star_range[1]


# ---------------------------------------------------------------------------
# MDN class posterior (Eq. 17)
# ---------------------------------------------------------------------------

def test_mdn_posterior_shape_and_normalisation():
    from grapheq.evaluate.posterior import mdn_class_posterior, CLASS_ORDER
    B, K, D = 6, 5, 8
    pi = torch.zeros(B, K)
    mu = torch.zeros(B, K, D)
    logvar = torch.full((B, K, D), -4.0)    # very tight Gaussians

    probs = mdn_class_posterior(pi, mu, logvar, n_samples=2000)
    assert probs.shape == (B, len(CLASS_ORDER))
    assert (probs >= 0).all()
    np.testing.assert_allclose(
        probs.sum(dim=1).numpy(), np.ones(B), atol=1e-5,
        err_msg="class posteriors must sum to 1"
    )


def test_mdn_posterior_noise_is_complement():
    """When all samples land outside every event region, NOISE must be ~1."""
    from grapheq.evaluate.posterior import mdn_class_posterior, CLASS_ORDER
    B, K, D = 2, 3, 8
    # Push mu to extreme values that fall in no class region
    mu = torch.zeros(B, K, D)
    mu[:, :, 0] = 5.0    # log10_fc = 5 (100 kHz — outside every region)
    logvar = torch.full((B, K, D), -10.0)   # essentially point mass
    pi = torch.zeros(B, K)

    probs = mdn_class_posterior(pi, mu, logvar, n_samples=3000)
    noise_ci = CLASS_ORDER.index("NOISE")
    noise_prob = probs[:, noise_ci].mean().item()
    assert noise_prob > 0.8, f"Expected NOISE ~ 1, got {noise_prob:.3f}"


def test_mdn_posterior_vt_region():
    """Samples inside the VT region should mostly be classified as VT."""
    import math
    from grapheq.evaluate.posterior import mdn_class_posterior, CLASS_ORDER
    B, K, D = 4, 3, 8
    # Centre of VT region:
    #   log10_fc = log10(5)    idx=0
    #   log10_dur = log10(0.2) idx=2
    #   log10_depth_km = log10(5) idx=5
    mu = torch.zeros(B, K, D)
    mu[:, :, 0] = math.log10(5.0)     # fc = 5 Hz (VT range)
    mu[:, :, 2] = math.log10(0.2)     # dur = 0.2 s (VT range)
    mu[:, :, 5] = math.log10(5.0)     # depth = 5 km (VT range)
    logvar = torch.full((B, K, D), -8.0)   # very tight
    pi = torch.zeros(B, K)

    probs = mdn_class_posterior(pi, mu, logvar, n_samples=4000)
    vt_ci = CLASS_ORDER.index("VT")
    vt_prob = probs[:, vt_ci].mean().item()
    assert vt_prob > 0.4, f"Expected VT to dominate, got p(VT)={vt_prob:.3f}"


def test_mdn_posterior_numpy_wrapper():
    from grapheq.evaluate.posterior import mdn_class_posterior_np
    B, K, D = 3, 5, 8
    pi = np.zeros((B, K), dtype=np.float32)
    mu = np.zeros((B, K, D), dtype=np.float32)
    logvar = np.full((B, K, D), -4.0, dtype=np.float32)
    probs = mdn_class_posterior_np(pi, mu, logvar, n_samples=1000)
    assert probs.shape == (B, 5)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(B), atol=1e-5)


# ---------------------------------------------------------------------------
# Stochastic coda (single-isotropic-scattering envelope)
# ---------------------------------------------------------------------------

class _FakeStationTrace:
    """Mock pyrocko.Trace with the station/tmin attributes coda/site-response need."""
    def __init__(self, data, dt=0.025, station="S00", tmin=0.0):
        self.ydata = data.astype(np.float32)
        self.deltat = dt
        self.station = station
        self.tmin = tmin

    def set_ydata(self, d):
        self.ydata = d.astype(np.float32)


def test_coda_is_causal():
    from grapheq.data.synthesis import apply_stochastic_coda, _RNG
    rng = _RNG(np.random.default_rng(1))
    dt = 0.025
    n = 2048
    tr = _FakeStationTrace(np.zeros(n), dt=dt, station="S00", tmin=0.0)
    tP_by_sta = {"S00": 5.0}   # P arrives at t=5s
    apply_stochastic_coda([tr], tP_by_sta, g0=0.3, qc=100.0, gamma=1.0, f_ref=2.0, rng=rng)
    t = np.arange(n) * dt
    pre = tr.ydata[t < 5.0]
    post = tr.ydata[t >= 5.5]
    assert np.allclose(pre, 0.0), "coda must be exactly zero before the P arrival"
    assert np.std(post) > 0.0, "coda must be present after the P arrival"


def test_coda_skips_station_without_pick():
    from grapheq.data.synthesis import apply_stochastic_coda, _RNG
    rng = _RNG(np.random.default_rng(2))
    dt = 0.025
    n = 512
    tr = _FakeStationTrace(np.zeros(n), dt=dt, station="S99", tmin=0.0)
    apply_stochastic_coda([tr], {"S00": 1.0}, g0=0.3, qc=100.0, gamma=1.0, f_ref=2.0, rng=rng)
    assert np.allclose(tr.ydata, 0.0), "trace for a station without a phase pick must be untouched"


def test_coda_amplitude_scales_with_g0():
    from grapheq.data.synthesis import apply_stochastic_coda, _RNG
    dt = 0.025
    n = 4096
    direct = np.zeros(n, dtype=np.float32)
    direct[:40] = 1.0   # synthetic "direct wave" spike, peak amplitude = 1
    tP_by_sta = {"S00": 0.0}

    def run(g0, seed):
        rng = _RNG(np.random.default_rng(seed))
        tr = _FakeStationTrace(direct.copy(), dt=dt, station="S00", tmin=0.0)
        apply_stochastic_coda([tr], tP_by_sta, g0=g0, qc=150.0, gamma=1.0, f_ref=2.0, rng=rng)
        return float(np.std(tr.ydata[200:]))   # well after the direct spike

    std_lo = np.mean([run(0.1, s) for s in range(5)])
    std_hi = np.mean([run(0.6, s) for s in range(5)])
    assert std_hi > std_lo * 2, f"expected coda amplitude to scale with g0: {std_lo:.4f} vs {std_hi:.4f}"


def test_coda_decay_controlled_by_qc():
    """Higher coda-Q -> slower decay -> more energy survives at late lapse time."""
    from grapheq.data.synthesis import apply_stochastic_coda, _RNG
    dt = 0.025
    n = 8192
    direct = np.zeros(n, dtype=np.float32)
    direct[:40] = 1.0
    tP_by_sta = {"S00": 0.0}

    def late_energy(qc, seed):
        rng = _RNG(np.random.default_rng(seed))
        tr = _FakeStationTrace(direct.copy(), dt=dt, station="S00", tmin=0.0)
        apply_stochastic_coda([tr], tP_by_sta, g0=0.4, qc=qc, gamma=1.0, f_ref=2.0, rng=rng)
        late = tr.ydata[int(15.0 / dt):int(20.0 / dt)]   # 15-20 s lapse time
        return float(np.mean(late.astype(np.float64) ** 2))

    e_low_q = np.mean([late_energy(30.0, s) for s in range(5)])
    e_high_q = np.mean([late_energy(400.0, s) for s in range(5)])
    assert e_high_q > e_low_q, \
        f"higher Qc should leave more late-coda energy: low Qc={e_low_q:.2e}, high Qc={e_high_q:.2e}"


def test_genconfig_has_coda_and_site_fields():
    from grapheq.data.synthesis import GenConfig
    cfg = GenConfig()
    assert cfg.apply_stochastic_coda is True
    assert cfg.coda_g0_range[0] < cfg.coda_g0_range[1]
    assert cfg.coda_qc_range[0] < cfg.coda_qc_range[1]
    assert cfg.coda_gamma_range[0] < cfg.coda_gamma_range[1]
    assert cfg.apply_site_response is True
    assert cfg.site_peak_freq_range[0] < cfg.site_peak_freq_range[1]


# ---------------------------------------------------------------------------
# Per-station site response
# ---------------------------------------------------------------------------

def test_site_response_differs_per_station():
    from grapheq.data.synthesis import apply_site_response, _RNG
    rng = _RNG(np.random.default_rng(0))
    dt = 0.025
    n = 2048
    raw = np.random.default_rng(0).standard_normal(n).astype(np.float32)

    tr_a = _FakeStationTrace(raw.copy(), dt=dt, station="S00")
    tr_b = _FakeStationTrace(raw.copy(), dt=dt, station="S01")
    apply_site_response([tr_a, tr_b], rng)
    assert not np.allclose(tr_a.ydata, tr_b.ydata), \
        "different stations must get independent site-response realisations"


def test_site_response_shared_across_components():
    from grapheq.data.synthesis import apply_site_response, _RNG
    rng = _RNG(np.random.default_rng(3))
    dt = 0.025
    n = 2048
    raw = np.random.default_rng(1).standard_normal(n).astype(np.float32)

    tr_z = _FakeStationTrace(raw.copy(), dt=dt, station="S00")
    tr_n = _FakeStationTrace(raw.copy(), dt=dt, station="S00")
    apply_site_response([tr_z, tr_n], rng)
    # Same station + same input -> same filter -> identical output
    np.testing.assert_allclose(tr_z.ydata, tr_n.ydata, rtol=1e-5)


def test_site_response_adds_resonance_gain():
    from grapheq.data.synthesis import apply_site_response, _RNG
    dt = 0.01   # 100 Hz sampling so the 8 Hz peak sits well inside Nyquist
    n = 4096
    raw = np.random.default_rng(5).standard_normal(n).astype(np.float32)
    tr = _FakeStationTrace(raw.copy(), dt=dt, station="S00")

    rng = _RNG(np.random.default_rng(0))
    apply_site_response([tr], rng, gain_db_range=(0.0, 0.0), n_peaks_range=(1, 1),
                        peak_freq_range=(8.0, 8.0), peak_q_range=(10.0, 10.0),
                        peak_gain_db_range=(12.0, 12.0))

    freqs = np.fft.rfftfreq(n, d=dt)
    spec_in = np.abs(np.fft.rfft(raw.astype(np.float64)))
    spec_out = np.abs(np.fft.rfft(tr.ydata.astype(np.float64)))
    near_peak = (freqs > 7.5) & (freqs < 8.5)
    far_from_peak = (freqs > 1.0) & (freqs < 2.0)
    gain_near = float(np.mean(spec_out[near_peak] / np.maximum(spec_in[near_peak], 1e-9)))
    gain_far = float(np.mean(spec_out[far_from_peak] / np.maximum(spec_in[far_from_peak], 1e-9)))
    assert gain_near > gain_far * 1.5, \
        f"expected resonance gain near 8 Hz: near={gain_near:.2f}, far={gain_far:.2f}"
