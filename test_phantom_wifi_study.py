"""Synthetic checks for the run-03 CSI study feature functions."""
import numpy as np
import pytest

import phantom_wifi_study as S

K = np.r_[np.arange(-28, 0), np.arange(1, 29)]


def synthetic_window(seed=0, packets=20, motion=.05):
    rng = np.random.default_rng(seed)
    t = np.linspace(-3.8, 0, packets)
    amp = 20+5*np.cos(K/9.)[None, :]+motion*rng.standard_normal((packets, 56))*20
    phase = .3*np.sin(K/7.)[None, :]+motion*rng.standard_normal((packets, 56))
    z = amp*np.exp(1j*phase)
    return dict(t=t, amp=np.abs(z), rssi=-60+rng.standard_normal(packets), z=z)


def test_base_feature_shapes_and_finite():
    groups, aux = S.base_features(synthetic_window())
    sizes = dict(levels=2, amp=6, norm=8, var=11, corr=7, fft=8, phase=11)
    assert {k: len(v) for k, v in groups.items()} == sizes
    assert all(np.all(np.isfinite(v)) for v in groups.values())
    assert aux["g"].shape == (20, 56) and aux["shape_db"].shape == (56,) and aux["sd"].shape == (56,)


def test_fold_transform_uses_only_training_empty_windows():
    windows = [S.base_features(synthetic_window(i, motion=.02 if i < 4 else .2))[1] for i in range(8)]
    labels = [0, 0, 0, 0, 1, 1, 2, 2]
    fold = S.FoldTransform().fit(windows, labels)
    assert fold.n_reference_windows == 4
    np.testing.assert_allclose(fold.ref_shape, np.median([w["shape_db"] for w in windows[:4]], 0))
    # Corrupting non-EMPTY training windows must not move the background reference.
    corrupted = [dict(w, shape_db=w["shape_db"]+50, sd=w["sd"]*100) if y else w for w, y in zip(windows, labels)]
    again = S.FoldTransform().fit(corrupted, labels)
    np.testing.assert_allclose(again.ref_shape, fold.ref_shape)
    np.testing.assert_allclose(again.ref_sd, fold.ref_sd)
    out = fold.transform(windows[5])
    assert len(out["pca"]) == 7 and len(out["bg"]) == 12
    # A test window is only transformed, never used to refit.
    before = fold.pca.components_.copy()
    fold.transform(S.base_features(synthetic_window(99, motion=1.))[1])
    np.testing.assert_array_equal(before, fold.pca.components_)


def test_fold_transform_requires_empty_reference():
    windows = [S.base_features(synthetic_window(i))[1] for i in range(3)]
    with pytest.raises(ValueError):
        S.FoldTransform().fit(windows, [1, 2, 1])


def test_phase_sanitization_removes_injected_linear_slope():
    w = synthetic_window(3)
    rng = np.random.default_rng(1)
    slope, offset = rng.uniform(-.4, .4, (20, 1)), rng.uniform(-np.pi, np.pi, (20, 1))
    shifted = dict(w, z=w["z"]*np.exp(1j*(slope*K[None, :]+offset)))
    a, b = S.sanitize_phase(w["z"]), S.sanitize_phase(shifted["z"])
    np.testing.assert_allclose(np.angle(np.exp(1j*(a-b))), 0, atol=1e-9)
    np.testing.assert_allclose(S.base_features(w)[0]["phase"], S.base_features(shifted)[0]["phase"], atol=1e-9)
    # The injected slope would otherwise dominate the raw phase temporal spread.
    raw = S.circular_std(np.angle(shifted["z"]), 0).mean()
    assert raw > 5*S.circular_std(b, 0).mean()


def test_amplitude_features_are_gain_invariant_except_levels():
    w = synthetic_window(4)
    scaled = dict(w, amp=w["amp"]*3.7, z=w["z"]*3.7)
    g1, g2 = S.base_features(w)[0], S.base_features(scaled)[0]
    for k in ("norm", "var", "corr", "phase"):
        np.testing.assert_allclose(g1[k], g2[k], atol=1e-9)
    assert not np.allclose(g1["levels"], g2["levels"])


def test_band_energy_locates_a_tone():
    t = np.arange(20)/S.FS
    bands, total = S.band_energy(np.sin(2*np.pi*1.25*t)[:, None])
    assert np.argmax(bands[:, 0]) == 2
    assert bands[:, 0].sum() <= total[0]+1e-9


def test_cluster_bootstrap_is_deterministic_and_stratified():
    y = np.repeat([0, 0, 1, 1, 2, 2], 4)
    clusters = np.repeat(list("abcdef"), 4)
    pred = y.copy()
    pred[:4] = 1
    a = S.cluster_bootstrap(y, clusters, dict(m=pred), reps=200)
    b = S.cluster_bootstrap(y, clusters, dict(m=pred), reps=200)
    np.testing.assert_array_equal(a["m"], b["m"])
    assert S.fast_macro_f1(y, y) == 1.
    assert a["m"].max() <= 1. and a["m"].min() >= 0.
