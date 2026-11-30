"""Tests for the EXPERIMENTAL periodic-motion pipeline (phantom_periodic).

All signals are synthetic. Nothing here touches recordings or serial ports.
"""
import numpy as np
import pytest

import phantom_periodic as pp

FS = pp.NOMINAL_RATE_HZ


def _run(freq=0.25, snr=12.0, dur=60.0, seed=0, **kw):
    d = pp.make_synthetic(freq_hz=freq, snr_db=snr, dur_s=dur, seed=seed, **kw)
    return d, pp.analyze_window(d["t_s"], d["amp"], d["phase"])


# ------------------------------------------------------- known-frequency recovery

@pytest.mark.parametrize("freq", [0.15, 0.25, 0.4, 0.55])
def test_known_frequency_recovery_high_snr(freq):
    """High-SNR injected components are recovered within 0.02 Hz."""
    _, r = _run(freq=freq, snr=12.0)
    assert r["status"] == "candidate", r.get("reasons")
    assert abs(r["freq_hz"] - freq) < 0.02
    assert r["agreement"] >= pp.MIN_AGREEMENT


# ------------------------------------------------------------------ rejections

def test_pure_noise_rejected_mostly():
    """Pure-noise controls must almost never produce a candidate."""
    det = sum(_run(freq=None, snr=0.0, seed=s)[1]["status"] == "candidate"
              for s in range(20))
    assert det / 20 <= 0.15


def test_motion_burst_rejected():
    """Motion-only bursts (0.6-2 Hz) trigger the broadband motion gate or fail
    to lock a candidate-band component."""
    det = 0
    reasons = []
    for s in range(12):
        d, r = _run(freq=None, snr=0.0, seed=100 + s, motion_bursts=True)
        if r["status"] == "candidate":
            det += 1
        reasons.append(" ".join(r.get("reasons", [])))
    assert det / 12 <= 0.2
    assert any("motion" in x or "spectral peak" in x for x in reasons)


def test_short_window_rejected():
    """Windows below the bandpass edge-safety minimum are rejected by quality gate."""
    d = pp.make_synthetic(freq_hz=0.25, snr_db=12.0, dur_s=8.0, seed=3)
    r = pp.analyze_window(d["t_s"], d["amp"], d["phase"])
    assert r["status"] == "unreliable"
    assert any("too short" in x for x in r["reasons"])


def test_gap_rejection():
    """A large sample gap fails the quality gate."""
    d = pp.make_synthetic(freq_hz=0.25, snr_db=12.0, dur_s=30.0, seed=4)
    t = d["t_s"].copy()
    t[len(t) // 2:] += 2.0  # 2 s gap
    r = pp.analyze_window(t, d["amp"], d["phase"])
    assert r["status"] == "unreliable"
    assert any("gap" in x for x in r["reasons"])


# ------------------------------------------------------------------ agreement

def test_agreement_score_behavior():
    """Coherent multi-subcarrier component -> high agreement; independent
    per-subcarrier junk -> low agreement."""
    d = pp.make_synthetic(freq_hz=0.25, snr_db=12.0, dur_s=60.0, seed=7)
    sel, _ = pp.select_subcarriers(d["amp"], FS)
    ch = pp.make_channels(d["amp"], d["phase"], sel, FS)
    xc = ch["amplitude"]
    sp = pp.spectral_peak(pp.pca_combine(xc)[0], FS)
    agree, _ = pp.subcarrier_agreement(xc, sp["period_s"], FS)
    assert agree >= 0.75
    rng = np.random.default_rng(0)
    junk = np.column_stack([
        np.sin(2 * np.pi * rng.uniform(0.1, 0.6) * d["t_s"] + rng.uniform(0, 6.28))
        + 0.3 * rng.standard_normal(len(d["t_s"])) for _ in range(12)])
    sp_j = pp.spectral_peak(pp.pca_combine(junk)[0], FS)
    agree_j, _ = pp.subcarrier_agreement(junk, sp_j["period_s"], FS)
    assert agree_j < agree


# ------------------------------------------------------------------ bandpass

def test_bandpass_edges():
    """In-band tone passes; out-of-band tones (0.02 Hz, 2 Hz) are attenuated."""
    t = np.arange(int(120 * FS)) / FS
    y_in = pp.bandpass(np.sin(2 * np.pi * 0.3 * t), FS)
    y_lo = pp.bandpass(np.sin(2 * np.pi * 0.02 * t), FS)
    y_hi = pp.bandpass(np.sin(2 * np.pi * 2.0 * t), FS)
    rms = lambda y: float(np.sqrt(np.mean(y[int(10 * FS):-int(10 * FS)] ** 2)))
    assert rms(y_in) > 0.5
    assert rms(y_lo) < 0.05 * rms(y_in) + 0.05
    assert rms(y_hi) < 0.05 * rms(y_in) + 0.05


def test_bandpass_too_short_raises():
    with pytest.raises(ValueError):
        pp.bandpass(np.zeros(10), FS)


# ------------------------------------------------------------------ autocorr

def test_autocorrelation_period_and_harmonic():
    t = np.arange(int(60 * FS)) / FS
    x = np.sin(2 * np.pi * 0.25 * t)
    period, strength, harmonic = pp.autocorr_period(pp.bandpass(x, FS), FS)
    assert abs(period - 4.0) < 0.35
    assert strength > 0.5


def test_spectral_entropy_confidence():
    """Tonal signal has lower normalized spectral entropy than noise in-band."""
    t = np.arange(int(60 * FS)) / FS
    tone = pp.spectral_peak(pp.bandpass(np.sin(2 * np.pi * 0.3 * t), FS), FS)
    assert tone is not None and tone["entropy_norm"] < 0.7
    noise = pp.spectral_peak(
        pp.bandpass(np.random.default_rng(1).standard_normal(len(t)), FS), FS)
    # noise may or may not find a peak, but if it does its prominence is low
    if noise is not None:
        assert noise["prominence_db"] < tone["prominence_db"]


# ------------------------------------------------------------------ drift/gate

def test_gain_drift_still_detected():
    """Slow gain drift must not destroy a medium/high-SNR component."""
    _, r = _run(freq=0.4, snr=12.0, gain_drift=True, seed=9)
    assert r["status"] == "candidate"
    assert abs(r["freq_hz"] - 0.4) < 0.03


def test_quality_gate_snr_field():
    d = pp.make_synthetic(freq_hz=0.25, snr_db=12.0, dur_s=30.0, seed=2)
    q = pp.quality_gate(d["t_s"], d["amp"], FS)
    assert q["passed"]
    assert q["gap_frac"] < 0.01
    assert np.isfinite(q["snr_db"])
