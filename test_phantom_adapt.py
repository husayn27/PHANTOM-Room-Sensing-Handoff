"""Tests for phantom_wifi_adapt pure functions (synthetic arrays only; no recordings)."""
import numpy as np
import pytest

import phantom_wifi_adapt as A


def test_group_of():
    assert A.group_of("var:sd_band_5") == "var"
    assert A.group_of("bg:rms_shape_dev_db") == "bg"
    assert A.group_of("phase:circular_std_median") == "phase"


def _shift_row(feature, shift, ks):
    return dict(feature=feature, standardized_mean_shift=shift, ks=ks)


def test_summarize_by_group_aggregates_and_orders():
    rows = [_shift_row("phase:a", 2., .5), _shift_row("amp:x", 1., .1),
            _shift_row("amp:y", 3., .3), _shift_row("bg:z", -4., .9)]
    out = A.summarize_by_group(rows)
    assert [g["group"] for g in out] == ["amp", "bg", "phase"]
    amp = out[0]
    assert amp["n_features"] == 2
    assert amp["median_abs_standardized_shift"] == pytest.approx(2.)
    assert amp["median_ks"] == pytest.approx(.2)
    assert amp["fold_dependent"] is False
    bg = out[1]
    assert bg["median_abs_standardized_shift"] == pytest.approx(4.)  # abs of negative shift
    assert bg["fold_dependent"] is True


def test_summarize_by_group_handles_none():
    rows = [_shift_row("var:a", None, None), _shift_row("var:b", 2., .4)]
    out = A.summarize_by_group(rows)
    assert out[0]["median_abs_standardized_shift"] == pytest.approx(2.)
    assert out[0]["n_features"] == 2


def test_fraction_above():
    assert A.fraction_above([1, 2, 3, 4], 2) == pytest.approx(.5)
    assert A.fraction_above([1, 2], 10) == 0.
    assert A.fraction_above([], 1) is None
    assert A.fraction_above([None, 5], 1) == 1.


def test_fraction_outside_range():
    assert A.fraction_outside_range([1, 2, 3, 4], 2, 3) == pytest.approx(.5)
    assert A.fraction_outside_range([2, 3], 2, 3) == 0.
    assert A.fraction_outside_range([], 0, 1) is None


def test_per_feature_outside_fraction_synthetic():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, size=(200, 2))
    same = rng.normal(0, 1, size=(200, 2))
    shifted = same.copy()
    shifted[:, 1] += 10.  # second feature far outside the reference band
    names = ["amp:a", "var:b"]
    real_names = A.C.feature_names
    A.C.feature_names = lambda: names
    try:
        rows, med = A.per_feature_outside_fraction(ref, shifted)
    finally:
        A.C.feature_names = real_names
    assert [r["feature"] for r in rows] == names
    assert rows[0]["fraction_outside"] == pytest.approx(.10, abs=.06)  # ~10% outside p5-p95
    assert rows[1]["fraction_outside"] > .9
    assert med == pytest.approx(np.median([rows[0]["fraction_outside"], rows[1]["fraction_outside"]]))


def test_split_half_threshold_stationary():
    rng = np.random.default_rng(1)
    v = rng.normal(0, 1, size=2000)
    r = A.split_half_threshold(v, .95)
    assert r["n_first"] == r["n_second"] == 1000
    assert 0. < r["in_sample_flag_fraction"] <= .10
    assert 0. < r["held_out_flag_fraction"] <= .10
    assert abs(r["optimism_gap"]) < .05


def test_split_half_threshold_detects_drift():
    first = np.zeros(500)
    second = np.ones(500)*10.  # second half far above anything in the first
    r = A.split_half_threshold(np.concatenate([first, second]), .95)
    assert r["in_sample_flag_fraction"] <= .06
    assert r["held_out_flag_fraction"] == 1.
    assert r["optimism_gap"] > .9


def test_split_half_threshold_too_short():
    with pytest.raises(ValueError):
        A.split_half_threshold([1., 2., 3.], .95)


def test_fold_dependent_groups_are_exactly_pca_and_bg():
    assert set(A.FOLD_DEPENDENT_GROUPS) == {"pca", "bg"}
    # every declared group is a real feature-group prefix in the 70-feature vector
    names = A.C.feature_names()
    assert {A.group_of(n) for n in names} == set(A.GROUP_ORDER)
