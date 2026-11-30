"""Synthetic checks for the corr-01 study helpers: feature extraction, invariance metrics,
calibration binning, per-block breakdown, z-shift. No recordings, no serial, no deployment
files are touched."""
import numpy as np
import pytest

import phantom_adaptive as A
import phantom_corr_study as C
import phantom_wifi_study as S


def synthetic_points(n=24, rate_hz=5., seed=0, end_ns=10_000_000_000):
    rng = np.random.default_rng(seed)
    step = int(1e9/rate_hz)
    return [dict(host_ns=end_ns-(n-1-k)*step,
                 values=dict(spectrum=(30+10*rng.random(56)).tolist(),
                             rssi=-65+float(rng.standard_normal())))
            for k in range(n)]


def test_deployed_dynamic_features_match_deployed_engine_definition():
    pts = synthetic_points()
    end = pts[-1]["host_ns"]
    pts = [p for p in pts if end-A.WINDOW_NS < p["host_ns"] <= end]
    amp = np.array([p["values"]["spectrum"] for p in pts])
    rssi = np.array([p["values"]["rssi"] for p in pts])
    mine = C.deployed_dynamic_features(amp, rssi)
    theirs, _ = A.csi_features(pts, end, "dynamic")
    np.testing.assert_allclose(mine, theirs, atol=1e-12)
    assert len(mine) == 20


def test_variant_vector_slices_and_names_align():
    rng = np.random.default_rng(1)
    base = dict(corr=np.arange(7.), amp=np.arange(6.), phase=np.arange(11.), fft=np.arange(8.))
    v = C.variant_vector(base, ("corr", "temporal_cv", "fft"))
    np.testing.assert_array_equal(v[:7], base["corr"])
    np.testing.assert_array_equal(v[7:10], base["amp"][1:4])
    np.testing.assert_array_equal(v[10:], base["fft"])
    names = C.variant_feature_names(("corr", "temporal_cv", "fft"))
    assert len(names) == len(v) == 7+3+8
    assert names[7:10] == list(C.TEMPORAL_CV_FEATURES)


def test_synthetic_window_feeds_base_features():
    w = C.synthetic_window(seed=3, occupancy=.6)
    assert w["amp"].shape == (20, 56) and w["z"].shape == (20, 56)
    groups, aux = S.base_features(w)
    assert len(groups["corr"]) == 7 and len(groups["fft"]) == 8 and len(groups["phase"]) == 11
    assert np.isfinite(groups["corr"]).all()


def test_gain_scaling_leaves_corr_and_deployed_features_invariant():
    w = C.synthetic_window(seed=5, occupancy=.6)
    corr_sens = C.gain_sensitivity(C.corr_features, w)
    dep_sens = C.gain_sensitivity(C.deployed_features, w)
    # Both families normalize per-packet gain, so both are exactly gain-invariant.
    assert corr_sens.max() < 1e-9
    assert dep_sens.max() < 1e-9


def test_subcarrier_permutation_breaks_deployed_bands_but_not_symmetric_corr():
    w = C.synthetic_window(seed=11, occupancy=.3)
    corr_sens = dict(zip(C.CORR_FEATURES, C.permutation_sensitivity(C.corr_features, w, n_perms=6)))
    dep_sens = C.permutation_sensitivity(C.deployed_features, w, n_perms=6)
    # Symmetric aggregates (eigenvalues, off-diagonal means, lag-1 mean, motion index) are
    # permutation-invariant; only diag1_mean (adjacent pairs) may move.
    for k in ("offdiag_mean", "offdiag_abs_mean", "share_abs_gt_0p5", "top_eig_share",
              "motion_index", "lag1_autocorr"):
        assert corr_sens[k] < 1e-9, k
    # The deployed band features depend on subcarrier position, so they move under permutation.
    assert dep_sens.max() > 1e-3


def test_calibration_table_perfect_and_biased():
    p = np.array([1., 1., 0., 0., 1., 0.])
    y = np.array([1., 1., 0., 0., 1., 0.])
    tab = C.calibration_table(p, y, n_bins=10)
    assert tab["n"] == 6 and tab["expected_calibration_error"] == pytest.approx(0., abs=1e-12)
    assert sum(b["n"] for b in tab["bins"]) == 6
    # A systematically over-confident model has positive ECE.
    p_bad = np.array([.85, .85, .85, .85])
    y_bad = np.array([0., 0., 0., 0.])
    tab_bad = C.calibration_table(p_bad, y_bad, n_bins=10)
    assert tab_bad["expected_calibration_error"] == pytest.approx(.85, abs=1e-12)
    # Empty bins are reported with n=0 and no stats.
    assert any(b["n"] == 0 and b["mean_pred"] is None for b in tab["bins"])


def test_per_block_breakdown_matches_macro_f1_and_lists_errors():
    records = []
    for b, pairs in ((1, [(0, 0), (0, 1), (1, 1), (2, 2)]),
                     (2, [(0, 0), (1, 1), (2, 2), (2, 1)])):
        for i, (y, pred) in enumerate(pairs):
            records.append(dict(block=b, trial=f"B{b:02d}-t{i}", end_ns=i, label=y, pred=pred))
    out = C.per_block_breakdown(records)
    assert set(out) == {"B01", "B02"}
    y1 = np.array([p[0] for p in [(0, 0), (0, 1), (1, 1), (2, 2)]])
    p1 = np.array([p[1] for p in [(0, 0), (0, 1), (1, 1), (2, 2)]])
    assert out["B01"]["macro_f1"] == pytest.approx(S.fast_macro_f1(y1, p1))
    assert len(out["B01"]["errors"]) == 1
    assert out["B01"]["errors"][0]["true"] == "EMPTY" and out["B01"]["errors"][0]["pred"] == "STATIONARY"
    assert out["B01"]["confusion_matrix"][0][1] == 1
    assert out["B02"]["per_class_recall"]["EMPTY"] == 1.


def test_z_shift_against_reference_rows():
    ref = np.array([[1., 2.], [3., 4.]])
    z = C.z_shift(np.array([[5., 6.]]), ref)
    np.testing.assert_allclose(z[0], [3., 3.])
    # Zero-variance reference columns use the 1e-9 sd floor (improve-01 semantics): finite, large z.
    ref2 = np.array([[2., 2.], [2., 4.]])
    z2 = C.z_shift(np.array([[4., 6.]]), ref2)
    assert np.isfinite(z2).all() and z2[0, 1] == pytest.approx(3.) and z2[0, 0] > 1e8
