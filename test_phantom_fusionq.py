"""Tests for fusionq-01: probability calibrator and advisory fusion-quality indicators.

ADVISORY ONLY: every test here asserts the deployed fusion and decision paths stay
bit-identical; the calibrator only adds display values and indicators.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import phantom_app as PA
import phantom_fusionq as FQ

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def app_instance():
    app = PA.create_app()
    app.decide_once()
    yield app
    app.close()


# ---------------------------------------------------------------- calibrator math

def test_isotonic_monotonic_and_bounded():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 500)
    y = (raw + rng.normal(0, .15, 500) > .5).astype(float)
    cal = FQ.fit(raw, y)
    grid = np.linspace(0, 1, 2001)
    out = FQ.predict(cal, grid)
    assert np.all(np.diff(out) >= -1e-12), "calibrator must be monotonic nondecreasing"
    assert out.min() >= 0. and out.max() <= 1., "calibrator must map [0,1] -> [0,1]"
    assert cal["method"] == "isotonic"


def test_degenerate_input_falls_back_to_platt():
    cal = FQ.fit(np.full(50, .7), np.r_[np.ones(40), np.zeros(10)])
    assert cal["method"] == "platt"
    out = FQ.predict(cal, np.linspace(0, 1, 101))
    assert np.all(np.diff(out) >= -1e-12)
    assert out.min() >= 0. and out.max() <= 1.


def test_artifact_roundtrip(tmp_path):
    raw = np.array([.05, .1, .2, .3, .5, .6, .8, .9, .95])
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1])
    cal = FQ.fit(raw, y)
    path = FQ.save(cal, tmp_path/"calibrator.json",
                   metadata=dict(n=len(raw), source_study="20261130-corr-01"))
    loaded, info = FQ.load(path)
    assert info["status"] == "loaded"
    assert info["n"] == len(raw)
    assert info["source_study"] == "20261130-corr-01"
    grid = np.linspace(0, 1, 500)
    assert np.allclose(FQ.predict(loaded, grid), FQ.predict(cal, grid))


def test_load_missing_is_graceful(tmp_path):
    cal, info = FQ.load(tmp_path/"nope.json")
    assert cal is None and info["status"] == "missing"
    bad = tmp_path/"bad.json"
    bad.write_text("{not json")
    cal, info = FQ.load(bad)
    assert cal is None and info["status"] == "missing"


def test_committed_artifact_is_valid():
    cal, info = FQ.load(FQ.DEFAULT_ARTIFACT)
    assert info["status"] == "loaded"
    assert info["training_fold_ece_raw"] >= info["training_fold_ece_calibrated"]
    grid = np.linspace(0, 1, 1001)
    out = FQ.predict(cal, grid)
    assert np.all(np.diff(out) >= -1e-12) and out.min() >= 0. and out.max() <= 1.


# ------------------------------------------------------------- rolling indicators

def test_rolling_disagreement_stats():
    now = 10_000_000_000
    hist = [dict(t=now-60*i*1_000_000_000, disagreement=(i % 5 == 0),
                 wifi=dict(confidence=.3 if i % 10 == 0 else .9))
            for i in range(60)]  # one per minute, 60 minutes
    s = FQ.rolling_disagreement_stats(hist, now_ns=now, window_s=1800.)
    assert s["decisions"] == 31  # trailing 30 minutes inclusive
    assert s["disagreements"] == sum(1 for i in range(31) if i % 5 == 0)
    assert 0. <= s["disagreement_rate"] <= 1.
    assert s["low_confidence_fraction"] is not None
    assert FQ.rolling_disagreement_stats([])["disagreements"] == 0


# ----------------------------------------------------------------- app behavior

def test_app_fusion_quality_block_and_json_safe(app_instance):
    st = app_instance.state()
    fq = st["fusion_quality"]
    assert fq["advisory"] == "ADVISORY / EXPERIMENTAL"
    assert fq["calibrator"]["status"] == "loaded"
    assert fq["calibrator"]["training_fold_ece_raw"] >= fq["calibrator"]["training_fold_ece_calibrated"]
    assert fq["reference_ece_corr01"]["corr_only_rf"] == pytest.approx(.053, abs=.01)
    assert fq["reference_ece_corr01"]["deployed_features_rf"] == pytest.approx(.103, abs=.01)
    assert set(fq["rolling_disagreement"]) >= {"decisions", "disagreements",
                                               "disagreement_rate", "low_confidence_fraction"}
    json.dumps(st)  # whole state must stay JSON-safe


def test_decisions_bit_identical_without_calibrator(app_instance):
    with_cal = app_instance.comparison
    assert with_cal is not None
    saved = app_instance.fusion_calibrator
    try:
        app_instance.fusion_calibrator = None
        app_instance.decide_once()
        st = app_instance.state()
        # Labels and occupancy are identical with and without the artifact.
        for k in ("wifi", "radar", "combined"):
            assert st["comparison"]["predictions"][k]["label"] == with_cal["predictions"][k]["label"]
            assert st["comparison"]["predictions"][k]["occupancy"] == with_cal["predictions"][k]["occupancy"]
            assert st["comparison"]["predictions"][k]["p_occupied"] == with_cal["predictions"][k]["p_occupied"]
        assert st["comparison"]["predictions"]["wifi"]["p_occupied_calibrated"] is None
        assert st["fusion_quality"]["calibrator"]["status"] == "loaded"  # info is loaded at init
    finally:
        app_instance.fusion_calibrator = saved


def test_fresh_app_without_artifact_reports_missing():
    app = PA.create_app()
    try:
        app.fusion_calibrator, app.fusion_calibrator_info = FQ.load(HERE/"does-not-exist.json")
        app.decide_once()
        st = app.state()
        assert st["fusion_quality"]["calibrator"]["status"] == "missing"
        assert st["comparison"]["predictions"]["wifi"]["p_occupied_calibrated"] is None
        json.dumps(st)
    finally:
        app.close()


def test_calibrated_value_present_on_wifi_path_only(app_instance):
    st = app_instance.state()
    preds = st["comparison"]["predictions"]
    assert "p_occupied_calibrated" in preds["wifi"]
    assert "p_occupied_calibrated" not in preds["radar"]
    assert "p_occupied_calibrated" not in preds["combined"]
    cal = preds["wifi"]["p_occupied_calibrated"]
    if cal is not None:
        assert 0. <= cal <= 1.
    row = st["decision_history"][-1]
    assert "p_occupied_calibrated" in row["wifi"]
    assert "p_occupied_calibrated" not in row["radar"]
    assert "p_occupied_calibrated" not in row["combined"]
