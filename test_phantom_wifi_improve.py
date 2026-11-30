"""Synthetic checks for the improve-01 helpers: window-parameterized features, decision rules,
smoothing, permutation importance. No recordings, no serial, no deployment files are touched."""
import numpy as np
import pytest

import phantom_adaptive as A
import phantom_wifi_improve as I
import phantom_wifi_study as S


def synthetic_points(n=24, rate_hz=5., seed=0, end_ns=10_000_000_000):
    rng = np.random.default_rng(seed)
    step = int(1e9/rate_hz)
    pts = []
    for k in range(n):
        amp = 30+10*rng.random(56)
        pts.append(dict(host_ns=end_ns-(n-1-k)*step,
                        values=dict(spectrum=amp.tolist(), rssi=-65+float(rng.standard_normal()))))
    return pts


def test_csi_features_window_matches_deployed_at_4s():
    pts = synthetic_points()
    end = pts[-1]["host_ns"]
    mine, info_mine = I.csi_features_window(pts, end, A.WINDOW_NS)
    theirs, info_theirs = A.csi_features(pts, end, "dynamic")
    np.testing.assert_allclose(mine, theirs, atol=1e-12)
    assert info_mine["packets"] == info_theirs["packets"]
    assert info_mine["expected"] == info_theirs["expected"]


def test_window_length_scales_requirements_and_packets():
    pts = synthetic_points()
    end = pts[-1]["host_ns"]
    f2, i2 = I.csi_features_window(pts, end, 2_000_000_000)
    f8, i8 = I.csi_features_window(pts, end, 8_000_000_000)
    assert i2["expected"] == 10 and i8["expected"] == 40
    assert i2["packets"] <= i2["expected"] and i2["packets"] > 0
    assert len(f2) == len(f8) == len(I.EXISTING_FEATURES)
    # A 1 s window with only ~5 packets of data meets the scaled minimum; 0 packets fails.
    few = pts[:2]
    f, info = I.csi_features_window(few, few[-1]["host_ns"], 8_000_000_000)
    assert f is None and info["packets"] < info["required"]


def test_hysteresis_occupied_asymmetric():
    p_empty = np.array([.9, .6, .45, .55, .65, .40, .70])
    occ = I.hysteresis_occupied(p_empty, enter_empty=.5, exit_empty=.65)
    assert occ.tolist() == [False, False, True, True, False, True, False]
    # Trivial rule (enter == exit == .5) equals the plain threshold.
    plain = I.hysteresis_occupied(p_empty, .5, .5)
    assert plain.tolist() == (p_empty <= .5).tolist()
    with pytest.raises(ValueError):
        I.hysteresis_occupied(p_empty, .7, .5)


def test_threshold_and_hysteresis_labels():
    p = np.array([[.8, .1, .1], [.4, .5, .1], [.4, .1, .5], [.2, .3, .5]])
    assert I.threshold_labels(p, .5).tolist() == [0, 1, 2, 2]
    assert I.threshold_labels(p, .3).tolist() == [0, 0, 0, 2]
    # Hysteresis keeps a middle window occupied instead of flipping on one noisy window.
    seq = np.array([[.9, .05, .05], [.4, .5, .1], [.55, .4, .05], [.7, .2, .1]])
    labels = I.hysteresis_labels(seq, .5, .65)
    assert labels.tolist() == [0, 1, 1, 0]


def test_ewma_halves_step_response_in_half_life():
    x = np.concatenate([np.zeros(5), np.ones(15)])
    y = I.ewma(x, hop_s=.4, half_life_s=1.6)
    assert y[0] == 0. and y[-1] > .9
    after = y[5:]
    k = int(round(1.6/.4))
    assert after[k-1] == pytest.approx(.5, abs=.02)
    np.testing.assert_array_equal(I.ewma(x, .4, 0.), x)


def test_permutation_importance_finds_the_relevant_feature():
    rng = np.random.default_rng(0)
    n = 300
    signal = rng.standard_normal(n)
    X = np.stack([signal, rng.standard_normal(n), rng.standard_normal(n)], 1)
    y = (signal > 0).astype(int)
    m = I.train_rf(X, y)
    imp = I.permutation_importance(m, X, y, I.occupancy_accuracy_score, reps=4)
    assert imp[0] > .2 and imp[1] < .05 and imp[2] < .05


def test_variant_decision_rules_and_per_trial_reset():
    v = I.VariantModel("baseline", model=None, tau=.6)
    p = np.array([[.7, .2, .1], [.4, .5, .1]])
    assert v.labels(p).tolist() == [0, 1]
    h = I.VariantModel("baseline", model=None, hysteresis=(.5, .65))
    # One trial: .4 enters occupied, .6 persists, .7 exits. Two trials: the state resets at the
    # trial boundary, so trial b never enters occupied (its first window is .6 > enter .5).
    seq = np.array([[.7, .2, .1], [.4, .5, .1], [.6, .3, .1], [.7, .2, .1]])
    assert h.labels(seq).tolist() == [0, 1, 1, 0]
    assert h.labels(seq, trials=["a", "a", "b", "b"]).tolist() == [0, 1, 0, 0]
