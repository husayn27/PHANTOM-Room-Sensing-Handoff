"""Unit tests for phantom_csi_reps (Phase 2 sigproc-01 representation library)."""
import math

import numpy as np
import pytest

import phantom_csi20 as csi20
import phantom_csi_reps as reps

FS = reps.FS
rng = np.random.default_rng(42)


def _win(duration_s=4.0, n_sub=reps.N_SUB, iq=True):
    T = int(duration_s * FS)
    spec = rng.uniform(5, 31, (T, n_sub))
    h = spec * np.exp(1j * rng.uniform(-math.pi, math.pi, (T, n_sub)))
    return spec, (h if iq else None)


# ------------------------------------------------------------------ shape / sanity
@pytest.mark.parametrize("name", list(reps.REPRESENTATIONS))
def test_index_series_shape_and_finite(name):
    spec, iq = _win(duration_s=60.0)
    idx = reps.motion_index_series(name, spec, iq)
    n_exp = (len(spec) - int(reps.WINDOW_S * FS)) // int(reps.HOP_S * FS) + 1
    assert idx.shape == (n_exp,)
    assert np.all(np.isfinite(idx))


def test_iq_required_reps_reject_none():
    spec, _ = _win(duration_s=8.0)
    for name, (_, needs_iq, _) in reps.REPRESENTATIONS.items():
        if needs_iq:
            with pytest.raises(ValueError):
                reps.motion_index_series(name, spec, None)


def test_64carrier_iq_input_accepted():
    spec, iq56 = _win(duration_s=8.0)
    iq64 = np.zeros((len(spec), 64), dtype=complex)
    iq64[:, [k % 64 for k in reps.CARRIERS]] = iq56
    idx = reps.motion_index_series("sanitized_phase", spec, iq64)
    assert np.all(np.isfinite(idx))


# --------------------------------------------------------------------- invariants
def test_gain_normalized_invariant_to_scalar_gain():
    spec, _ = _win(duration_s=20.0)
    a = reps.motion_index_series("amp_gain_normalized", spec, None)
    b = reps.motion_index_series("amp_gain_normalized", 3.7 * spec, None)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_common_mode_removed_invariant_to_gain_and_common_offset():
    spec, _ = _win(duration_s=20.0)
    a = reps.motion_index_series("common_mode_removed", spec, None)
    b = reps.motion_index_series("common_mode_removed", 2.0 * spec, None)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_phase_diff_invariant_to_common_phase_offset():
    spec, iq = _win(duration_s=20.0)
    off = np.exp(1j * rng.uniform(-math.pi, math.pi, len(spec)))[:, None]
    a = reps.motion_index_series("phase_diff_adjacent", spec, iq)
    b = reps.motion_index_series("phase_diff_adjacent", spec, iq * off)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)
    a = reps.motion_index_series("phase_diff_reference", spec, iq)
    b = reps.motion_index_series("phase_diff_reference", spec, iq * off)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


def test_sanitized_phase_matches_csi20_convention():
    """Per-window sanitize must equal csi20.sanitize_phase_iq on the same window."""
    _, iq56 = _win(duration_s=4.0)
    iq64 = np.zeros((len(iq56), 64), dtype=complex)
    iq64[:, [k % 64 for k in reps.CARRIERS]] = iq56
    ours = reps._phase_window(iq56)
    theirs = csi20.sanitize_phase_iq(iq64)
    assert np.allclose(ours, theirs, atol=1e-12)


# ------------------------------------------------------------------------ wavelets
def test_haar_roundtrip():
    x = rng.normal(size=(64, 8))
    rec = reps._haar_idwt_levels(reps._haar_dwt_levels(x))
    assert np.allclose(rec[:len(x)], x, atol=1e-12)


def test_haar_band_rejects_out_of_band_tone():
    t = np.arange(256) / FS
    fast = np.sin(2 * np.pi * 8.0 * t)[:, None]      # 8 Hz, far above motion band
    slow = np.sin(2 * np.pi * 0.8 * t)[:, None]      # 0.8 Hz, inside motion band
    rec_fast = reps.haar_reconstruct_band(fast, FS)
    rec_slow = reps.haar_reconstruct_band(slow, FS)
    assert rec_fast.var() < 0.1 * fast.var()   # Haar has octave leakage; loose bound
    assert rec_slow.var() > 0.2 * slow.var()


# ---------------------------------------------------------------- feature behavior
def test_cusum_detects_injected_step():
    T = int(8.0 * FS)
    spec = rng.uniform(15, 25, (T, reps.N_SUB))
    spec[T // 2:] *= 2.0                              # step in motion-index level
    c_step = reps.feat_cusum(spec, None, FS)
    c_flat = reps.feat_cusum(rng.uniform(15, 25, (T, reps.N_SUB)), None, FS)
    assert c_step > c_flat
    assert c_step > 1.0


def test_spectral_entropy_orders_tone_vs_noise():
    t = np.arange(int(4 * FS)) / FS
    tone = np.sin(2 * np.pi * 1.0 * t)[:, None] * np.ones((1, reps.N_SUB))
    noise = rng.normal(size=(len(t), reps.N_SUB))
    # feature returns negative entropy; tonal -> higher (less negative)
    assert (reps.feat_spectral_entropy(tone + 5, None, FS)
            > reps.feat_spectral_entropy(noise, None, FS))


def test_motion_bandpower_picks_up_injected_doppler():
    T = int(60 * FS)
    t = np.arange(T) / FS
    base = 20 + rng.normal(0, 0.5, (T, reps.N_SUB))
    moving = base + 1.5 * np.sin(2 * np.pi * 1.0 * t)[:, None]
    assert (reps._motion_bandpower(moving, FS)
            > 10 * reps._motion_bandpower(base, FS))


def test_bandpass_respects_band_edges():
    T = int(8 * FS)
    t = np.arange(T) / FS
    inb = np.sin(2 * np.pi * 1.0 * t)[:, None]
    outb = np.sin(2 * np.pi * 8.0 * t)[:, None]
    assert reps._bandpass_fft(inb, FS).var() > 0.5 * inb.var()
    assert reps._bandpass_fft(outb, FS).var() < 1e-3


# ----------------------------------------------------------- synthetic evaluation
def test_synthetic_csi_shapes_and_mask():
    spec, iq, mask, f_m = reps.synthetic_csi(duration_s=20.0, seed=1)
    assert spec.shape == (400, reps.N_SUB)
    assert iq.shape == spec.shape
    assert mask.dtype == bool and mask.any() and not mask.all()
    assert 0.3 <= f_m <= 2.0
    assert np.allclose(spec, np.abs(iq), atol=1e-9)


def test_synthetic_perturbations_apply():
    spec0, _, _, _ = reps.synthetic_csi(duration_s=20.0, seed=1, motion=False)
    spec1, _, _, _ = reps.synthetic_csi(duration_s=20.0, seed=1, motion=False,
                                        perturbation="gain_step")
    assert spec1[-1].mean() > 1.2 * spec0[-1].mean()


def test_evaluate_synthetic_runs_small():
    out = reps.evaluate_synthetic(seeds=(5,), duration_s=40.0)
    assert set(out) == set(reps.REPRESENTATIONS)
    for name, r in out.items():
        assert np.isfinite(r["dprime_clean"])
        for p in reps.PERTURBATIONS:
            assert np.isfinite(r["retention_db"][p])
            assert np.isfinite(r["inflation"][p]) and r["inflation"][p] > 0


# ------------------------------------------------------------------ cost harness
def test_measure_cost_smoke():
    cost = reps.measure_cost(reps_timing=3)
    for name, c in cost.items():
        assert c["mac_ms"] > 0 and c["peak_kib"] > 0
        assert len(c["pi5_ms_estimate"]) == 2
