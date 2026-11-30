"""Tests for phantom_stationary (Phase 3 stationary-presence study). Pure synthetic; no data."""
import math

import numpy as np
import pytest

import phantom_stationary as PS


def synthetic_csi(n=20, n_sub=56, fs=5.0, seed=0, motion_hz=None, motion_depth=0.0,
                  drift_hz=0.07, drift_depth=0.0, gain=30.0):
    """Gain-normalizable CSI window. Optional subtle periodic motion on a subcarrier subset,
    and/or a slow common-mode drift (the B01-style environmental mover)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)/fs
    shape = 1+0.3*rng.standard_normal(n_sub)
    amp = gain*np.tile(shape, (n, 1))
    amp = amp*(1+0.02*rng.standard_normal((n, n_sub)))
    if drift_depth > 0:
        amp = amp*(1+drift_depth*np.sin(2*np.pi*drift_hz*t[:, None]))
    if motion_hz is not None and motion_depth > 0:
        k = max(2, n_sub//6)
        moving = rng.choice(n_sub, k, replace=False)
        mod = motion_depth*np.sin(2*np.pi*motion_hz*t[:, None]+rng.uniform(0, 6.28, k))
        amp[:, moving] *= 1+mod
    return np.maximum(amp, 1e-3)


# --------------------------------------------------------------------- channel extraction
def test_window_channels_shape_and_finiteness():
    amp = synthetic_csi()
    ch = PS.window_channels(amp, 5.0)
    assert ch.shape == (len(PS.CHANNELS),)
    assert np.all(np.isfinite(ch))


def test_channels_gain_invariant():
    amp = synthetic_csi(seed=1, motion_hz=0.3, motion_depth=0.15)
    a = PS.window_channels(amp, 5.0)
    b = PS.window_channels(7.3*amp, 5.0)
    idx = [i for i, c in enumerate(PS.CHANNELS)
           if c not in ("spec_entropy", "ac_strength", "stft_slow_ratio", "long_stft_slow_ratio")]
    assert np.allclose(a[idx], b[idx], rtol=1e-6, atol=1e-12)
    # normalized-shape channels are gain-invariant by construction too
    assert np.allclose(a, b, rtol=1e-6, atol=1e-12)


def test_subtle_motion_beats_drift_on_motion_channels():
    """A 0.3 Hz subtle-motion window must score higher on motion-sensitive channels than a
    pure slow-drift window with the same gain structure (the B01 confusion axis)."""
    move = PS.window_channels(synthetic_csi(seed=2, motion_hz=0.3, motion_depth=0.25), 5.0)
    drift = PS.window_channels(synthetic_csi(seed=2, drift_depth=0.25), 5.0)
    for name in ("pca_resid_energy", "fv_1s", "bg_dev"):
        i = PS.CHANNELS.index(name)
        assert move[i] > drift[i], name


def test_long_window_fallback_and_use():
    amp = synthetic_csi()
    short_long = PS.window_channels(amp, 5.0, long_amp=amp[:10])   # < LONG_MIN_PACKETS
    full = PS.window_channels(amp, 5.0)
    assert np.allclose(short_long, full)  # declared fallback to the 4 s values
    long_amp = synthetic_csi(n=150, seed=3, motion_hz=0.2, motion_depth=0.2)
    ch = PS.window_channels(amp, 5.0, long_amp=long_amp)
    assert np.all(np.isfinite(ch))


def test_ac_strength_gating():
    """Quality-gated autocorrelation on the trailing 30 s window: a clean 0.3 Hz oscillation
    on a subcarrier subset scores far above white noise."""
    rng = np.random.default_rng(0)
    n_long = 150
    noise = np.abs(rng.standard_normal((n_long, 56)))*30
    quiet = synthetic_csi(seed=5)
    ch_noise = PS.window_channels(quiet, 5.0, long_amp=noise)
    t = np.arange(n_long)/5.0
    tonal = 30*np.ones((n_long, 56))
    tonal[:, :12] *= 1+0.4*np.sin(2*np.pi*0.3*t[:, None])  # tone on a subcarrier subset
    ch_tonal = PS.window_channels(quiet, 5.0, long_amp=tonal)
    assert ch_tonal[PS.CHANNELS.index("ac_strength")] > 0.3
    assert ch_tonal[PS.CHANNELS.index("ac_strength")] > 2*ch_noise[PS.CHANNELS.index("ac_strength")]


# ----------------------------------------------------------------------- emission fitting
def test_emission_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    xe = np.exp(rng.normal(0, 0.3, (200, 4)))
    xp = np.exp(rng.normal(1.5, 0.3, (200, 4)))
    em = PS.GaussianEmissions().fit(xe, xp)
    ll = em.log_likelihood(np.concatenate([xe[:5], xp[:5]]))
    assert ll.shape == (10, 2)
    assert (ll[:5, 0] > ll[:5, 1]).all()   # empty windows prefer EMPTY
    assert (ll[5:, 1] > ll[5:, 0]).all()   # present windows prefer PRESENT


def test_emission_regularization_keeps_finite():
    xe = np.ones((10, 3))
    xp = np.ones((8, 3))*2
    em = PS.GaussianEmissions().fit(xe, xp)
    ll = em.log_likelihood(xe)
    assert np.all(np.isfinite(ll))


# ------------------------------------------------------------------ bayes filter behavior
def test_bayes_filter_transitions_and_stationarity():
    # neutral evidence (llr = 0): posterior must stay at the prior
    ll = np.zeros((6, 2))
    post, llr = PS.bayes_filter(ll, 0.9)
    assert np.allclose(post, 0.5)
    assert np.allclose(llr, 0.0)


def test_bayes_filter_converges_with_evidence():
    ll = np.tile(np.array([0.0, 4.0]), (10, 1))   # strongly PRESENT
    post, _ = PS.bayes_filter(ll, 0.9)
    assert post[-1, 1] > 0.99
    # stickiness: a single ambiguous window does not flip a confident state
    ll2 = np.vstack([np.tile(np.array([0.0, 4.0]), (6, 1)), np.array([[0.0, 0.0]])])
    post2, _ = PS.bayes_filter(ll2, 0.95)
    assert post2[-1, 1] > 0.5


def test_unknown_degradation_never_guesses_empty():
    ll = np.array([[0.0, 0.1], [0.0, 5.0], [0.0, -5.0]])
    post, _ = PS.bayes_filter(ll, 0.9)
    dec = PS.presence_decisions(ll, post, 0.5)
    assert dec == ["UNKNOWN", "PRESENT", "EMPTY"]
    # an all-ambiguous stream is all UNKNOWN, never EMPTY
    dec2 = PS.presence_decisions(np.zeros((4, 2)), *PS.bayes_filter(np.zeros((4, 2)), 0.9), 0.5)
    assert dec2 == ["UNKNOWN"]*4


def test_hmm_viterbi_decodes_persistent_state():
    ll = np.vstack([np.tile(np.array([3.0, 0.0]), (3, 1)),
                    np.tile(np.array([0.0, 3.0]), (5, 1))])
    path = PS.hmm_viterbi(ll, 0.9)
    assert (path[:3] == 0).all() and (path[3:] == 1).all()
    dec = PS.presence_decisions(ll, path, 0.5, is_path=True)
    assert dec[:3] == ["EMPTY"]*3 and dec[3:] == ["PRESENT"]*5


# --------------------------------------------------------------- adaptive threshold self-ref
def test_adaptive_threshold_self_referencing():
    rng = np.random.default_rng(1)
    n_ch = len(PS.CHANNELS)
    ref = np.exp(rng.normal(0, 0.2, (400, n_ch)))
    th = PS.AdaptivePresenceThreshold(0.95).fit(ref)
    quiet = np.exp(rng.normal(0, 0.2, (10, n_ch)))
    loud = ref.copy()
    idx = [PS.CHANNELS.index(c) for c in PS.ADAPTIVE_CHANNELS]
    loud[:, idx] *= 30.0
    dec_quiet = th.decide(quiet)
    dec_loud = th.decide(loud)
    assert (dec_quiet == "EMPTY").mean() >= 0.9     # self-referenced quiet stays EMPTY
    assert (dec_loud == "PRESENT").all()
    # a global level shift in the reference moves the threshold (self-referencing property)
    th2 = PS.AdaptivePresenceThreshold(0.95).fit(ref*5.0)
    assert not math.isclose(th.threshold_, th2.threshold_)


def test_adaptive_threshold_rejects_bad_quantile():
    with pytest.raises(ValueError):
        PS.AdaptivePresenceThreshold(1.5)
