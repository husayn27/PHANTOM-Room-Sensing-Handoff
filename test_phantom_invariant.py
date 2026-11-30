"""Tests for phantom_invariant.py: transform invariants and shift-machinery sanity.

Pure-function tests on synthetic data only; no recordings are read, so the suite runs
anywhere (`python3 -m pytest -q test_phantom_invariant.py`).
"""
import numpy as np
import pytest

import phantom_invariant as I
import phantom_wifi_crossroom as C


def rng(seed=0):
    return np.random.default_rng(seed)


# ----------------------------------------------------------------- rank map

def test_rank_map_monotone_and_uniform_on_reference():
    r = rng(1)
    x = r.gamma(2.0, 3.0, size=(500, 4))
    ref = I.rank_map_fit(x)
    u = I.rank_map_apply(x, ref)
    # reference maps to (approximately) uniform
    assert abs(float(np.mean(u))-0.5) < 0.03
    for j in range(u.shape[1]):
        hist, _ = np.histogram(u[:, j], bins=10, range=(0, 1))
        assert max(hist)-min(hist) < 0.4*len(x)/10
        assert 0 < u[:, j].min() and u[:, j].max() < 1
    # monotonicity: sorted input -> nondecreasing output
    xs = np.sort(x, axis=0)
    us = I.rank_map_apply(xs, ref)
    assert np.all(np.diff(us, axis=0) >= -1e-12)


def test_rank_perroom_collapses_marginal_shift():
    r = rng(2)
    a = r.normal(0, 1, size=(300, 5))
    b = r.normal(4, 3, size=(400, 5))  # very different room
    ua, ub = I.rank_perroom(a, b)
    # both uniforms -> standardized shift ~ 0 for every feature
    for j in range(5):
        s = C.standardized_shift(ua[:, j], ub[:, j])
        assert abs(s) < 0.15


def test_rank_source_preserves_within_room_order():
    r = rng(3)
    a = r.normal(0, 1, size=(200, 3))
    b = r.normal(2, 1, size=(200, 3))
    _, ub = I.apply_feature_transform("rank_source", a, b)
    # mapping bedroom through the (fixed) source ECDF is non-decreasing per column,
    # so within-bedroom ranks are essentially unchanged (motion-retention mechanism);
    # plateaus between adjacent source grid points can create rare ties.
    from scipy.stats import spearmanr
    for j in range(3):
        assert spearmanr(b[:, j], ub[:, j]).statistic > 0.95


# ----------------------------------------------------------------- robust scaling

def test_robust_perroom_aligns_median_and_iqr():
    r = rng(4)
    a = r.normal(0, 1, size=(400, 6))
    b = r.normal(10, 5, size=(400, 6))
    ta, tb = I.apply_feature_transform("robust_perroom", a, b)
    assert np.allclose(np.median(ta, 0), np.median(tb, 0), atol=1e-8)
    iqr = lambda x: np.quantile(x, .75, axis=0)-np.quantile(x, .25, axis=0)
    assert np.allclose(iqr(ta), iqr(tb), rtol=1e-8)


# ----------------------------------------------------------------- CORAL

def test_coral_source_whitens_source():
    r = rng(5)
    cov = np.array([[2.0, 0.9], [0.9, 1.0]])
    a = r.multivariate_normal([3, -2], cov, size=2000)
    b = r.multivariate_normal([0, 0], cov*3, size=500)
    ta, _ = I.coral_source(a, b)
    assert np.allclose(ta.mean(0), 0, atol=0.15)
    assert np.allclose(np.cov(ta.T), np.eye(2), atol=0.15)


def test_coral_perroom_matches_first_two_moments():
    r = rng(6)
    a = r.multivariate_normal([1, 2, 0], np.diag([1.0, 4.0, 0.5]), size=3000)
    b = r.multivariate_normal([-3, 0, 5], [[2, .5, 0], [.5, 1, .2], [0, .2, 3]], size=3000)
    ta, tb = I.coral_perroom(a, b)
    # closed form: recolored source mean/cov == target mean/cov (up to eigenvalue floor)
    assert np.allclose(ta.mean(0), tb.mean(0), atol=0.15)
    assert np.allclose(np.cov(ta.T), np.cov(tb.T), atol=0.3)
    # target untouched
    assert ta.shape == a.shape and np.shares_memory(tb, b) is False


def test_coral_perroom_collapses_gaussian_shift():
    r = rng(7)
    a = r.normal(0, 1, size=(800, 4))
    b = r.normal(6, 2, size=(800, 4))
    ta, tb = I.coral_perroom(a, b)
    for j in range(4):
        s = C.standardized_shift(ta[:, j], tb[:, j])
        assert abs(s) < 0.15


# ----------------------------------------------------------------- raw transforms

def synth_window(r, n=20, k=56, gain=10.0):
    shape = r.uniform(0.5, 1.5, size=k)
    a = gain*shape[None, :]*(1+0.05*r.normal(size=(n, k)))
    a = np.maximum(a, 1e-3)
    z = a*np.exp(1j*r.uniform(-np.pi, np.pi, size=(n, k)))
    t = -4.0+np.arange(n)/5.0
    return dict(t=t, amp=a, rssi=-40+2*r.normal(size=n), z=z)


def test_ratio_gain_invariant_by_construction():
    r = rng(8)
    w = synth_window(r)
    w2 = dict(w, amp=w["amp"]*2.5, z=w["z"]*2.5)
    t1 = I.transform_window(w, "ratio", ref_carrier=7)["amp"]
    t2 = I.transform_window(w2, "ratio", ref_carrier=7)["amp"]
    assert np.allclose(t1, t2, rtol=1e-10)
    # reference carrier maps to exactly 1
    assert np.allclose(t1[:, 7], 1.0)


def test_subcarrier_norm_window_mean_one():
    r = rng(9)
    w = synth_window(r)
    out = I.transform_window(w, "subcarrier_norm")["amp"]
    assert np.allclose(out.mean(0), 1.0, rtol=1e-10)


def test_subcarrier_norm_removes_constant_level_offset():
    r = rng(10)
    w = synth_window(r)
    w2 = dict(w, amp=w["amp"]+30.0)  # room-absolute level offset on every subcarrier
    # not identical (offset distorts shape), but the mean shape is 1 in both
    assert np.allclose(I.transform_window(w2, "subcarrier_norm")["amp"].mean(0), 1.0)


def test_temporal_diff_shapes_and_static_collapse():
    r = rng(11)
    w = synth_window(r)
    out = I.transform_window(w, "temporal_diff")
    assert out["amp"].shape == (len(w["t"])-1, 56)
    assert out["z"].shape == (len(w["t"])-1, 56)
    assert len(out["t"]) == len(w["t"])-1
    # a perfectly static window differences to zero
    static = dict(w, amp=np.tile(w["amp"][0], (len(w["t"]), 1)))
    assert np.allclose(I.transform_window(static, "temporal_diff")["amp"], 0.0)
    # phase differences: angle of z[t+1]*conj(z[t]) equals the wrapped phase increment
    z = w["z"]
    expected = np.angle(np.exp(1j*(np.angle(z[1:])-np.angle(z[:-1]))))
    assert np.allclose(np.angle(out["z"]), expected, atol=1e-10)


def test_pca_residual_removes_rank1_common_mode():
    r = rng(12)
    n, k = 40, 56
    temporal = np.sin(2*np.pi*0.13*np.arange(n)/5.0)
    carrier = r.uniform(0.5, 1.5, size=k)
    common = np.outer(temporal, carrier)          # rank-1 common mode
    noise = 0.02*r.normal(size=(n, k))
    gain = 8.0
    nmat = 1.0+common+noise                        # gain-normalized amplitudes
    a = gain*nmat
    w = dict(t=np.arange(n)/5.0, amp=a, rssi=-40*np.ones(n),
             z=a*np.exp(1j*r.uniform(-1, 1, size=(n, k))))
    out = I.transform_window(w, "pca_residual")["amp"]
    outn = out/out.mean(1, keepdims=True)
    # after removal, the injected sinusoid's variance across time should be mostly gone
    resid_var = float(np.var(outn.mean(1)))
    assert resid_var < 0.05*float(np.var(nmat.mean(1)))


def test_perturbation_gain_step_scales_everything():
    r = rng(13)
    w = synth_window(r)
    out = I.apply_perturbation(w, "gain_step")
    assert np.allclose(out["amp"], w["amp"]*1.5)
    out = I.apply_perturbation(w, "gain_drift")
    assert out["amp"].shape == w["amp"].shape
    out = I.apply_perturbation(w, "common_mode")
    assert np.all(out["amp"] > 0)


def test_unknown_names_raise():
    w = dict(t=np.arange(4), amp=np.ones((4, 56)), rssi=np.ones(4), z=np.ones((4, 56), dtype=complex))
    with pytest.raises(ValueError):
        I.transform_window(w, "nope")
    with pytest.raises(ValueError):
        I.apply_perturbation(w, "nope")
    with pytest.raises(ValueError):
        I.apply_feature_transform("nope", np.ones((3, 2)), np.ones((3, 2)))


# ----------------------------------------------------------------- shift machinery sanity

def test_shift_computation_synthetic_two_rooms():
    r = rng(14)
    same1 = r.normal(0, 1, size=(200, 70))
    same2 = r.normal(0, 1, size=(200, 70))
    far = r.normal(8, 1, size=(200, 70))
    s_same = C.feature_shift(same1, same2)
    s_far = C.feature_shift(same1, far)
    med_same = np.median([abs(d["standardized_mean_shift"]) for d in s_same])
    med_far = np.median([abs(d["standardized_mean_shift"]) for d in s_far])
    assert med_same < 0.2
    assert med_far > 6.0
    assert np.median([d["ks"] for d in s_same]) < 0.15
    assert np.median([d["ks"] for d in s_far]) > 0.95


def test_dispersion_ratio_flags_collapse():
    r = rng(15)
    x = r.normal(0, 1, size=(200, 10))
    collapsed = x*0.01
    assert I.dispersion_ratio(collapsed, x) == pytest.approx(0.01, rel=1e-6)
    assert I.dispersion_ratio(x, x) == pytest.approx(1.0)


def test_median_iqr_floor_protects_degenerate_columns():
    x = np.column_stack([np.ones(50), np.arange(50.0)])
    med, iqr = I.robust_params(x)
    out = I.robust_apply(x, med, iqr)
    assert np.all(np.isfinite(out))
