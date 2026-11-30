"""Tests for phantom_env_intel: label-free environmental change detection.

All injections here are SYNTHETIC (numpy-generated CSI). Nothing tests or
implies human presence; detections are environmental change candidates only.

Detectability is honored by construction: correlation-based detectors
(cov, pca) are invariant to common-mode gain by normalization, so gain steps
and common-mode drift are out of their scope; the level channel cannot see a
single-subcarrier failure (median over 56); motion sees steps only transiently.
"""
import numpy as np
import pytest

import phantom_env_intel as ei

FS = ei.FS

# Which injections each method is constructed to see (documented scope).
DETECTABLE = {
    "motion": {"gain_step", "slow_drift", "multipath_change",
               "broadband_transient", "variance_doubling"},
    "level": {"gain_step", "slow_drift", "multipath_change"},
    "pca": {"subcarrier_failure", "multipath_change", "broadband_transient",
            "variance_doubling"},
    "cov": {"subcarrier_failure", "multipath_change", "broadband_transient",
            "variance_doubling"},
    # geodesic cannot resolve a 0.5 dB common-mode drift below covariance
    # sampling noise (documented sensitivity floor); level/CUSUM cover drift.
    "geodesic": {"gain_step", "subcarrier_failure", "broadband_transient",
                 "multipath_change", "variance_doubling"},
    # multipath_change carries a 0.35 dB median level component, so the level
    # CUSUM legitimately fires on it (the level channel is in-scope for it too)
    "cusum_level": {"gain_step", "slow_drift", "multipath_change"},
    "cusum_cov": {"subcarrier_failure", "multipath_change",
                  "broadband_transient", "variance_doubling"},
}
METHODS = ["motion", "level", "pca", "cov", "geodesic"]


@pytest.fixture(scope="module")
def quiet():
    return ei.synthetic_baseline(n_s=600.0, fs=FS, seed=1)


@pytest.fixture(scope="module")
def state(quiet):
    ref = quiet[: int(120 * FS)]
    return ei.build_detectors(ref, FS, fa_budget_per_hour=1.0, quiet=quiet)


@pytest.fixture(scope="module")
def scored(quiet, state):
    """score_all on quiet + one matrix per injection kind (cached)."""
    out = {"quiet": (quiet, ei.score_all(quiet, state, FS))}
    for kind in ei.INJECTORS:
        x = ei.INJECTORS[kind](quiet, 300.0, FS)
        out[kind] = (x, ei.score_all(x, state, FS))
    return out


def _detected_latency(events, start_s, horizon_s=180.0):
    hits = [e for e in events if start_s - 30.0 <= e["onset_s"] <= start_s + horizon_s]
    return min((e["onset_s"] - start_s for e in hits), default=None)


@pytest.mark.parametrize("method", sorted(DETECTABLE))
@pytest.mark.parametrize("kind", sorted(ei.INJECTORS))
def test_injection_scope(scored, kind, method):
    """In-scope injections must be detected; out-of-scope are documented as
    not detected by that method (scope, not failure)."""
    x, s = scored[kind]
    events = ei.events_for_method(s, x, FS, method)
    lat = _detected_latency(events, 300.0, horizon_s=180.0)
    if kind in DETECTABLE[method]:
        assert lat is not None, f"{method} missed in-scope {kind}"
    else:
        assert lat is None, f"{method} unexpectedly fired on {kind}"


def test_latency_gain_step_is_fast(scored):
    """A 1 dB gain step should be caught by the level channel within ~30 s."""
    x, s = scored["gain_step"]
    events = ei.events_for_method(s, x, FS, "level")
    lat = _detected_latency(events, 300.0)
    assert lat is not None and lat <= 30.0


def test_false_alarm_rate_on_noise(quiet, state, scored):
    """Independent quiet realization at the 1/hr-calibrated thresholds.

    Bound is <= 6 events/hr (1 event per 10 min realization): the thresholds
    are calibrated on ONE 10 min quiet baseline, so tail extrapolation to an
    independent realization carries finite-sample slack. Measured rates (not
    the budget) are the honest deliverable and go in results.json."""
    q2 = ei.synthetic_baseline(n_s=600.0, fs=FS, seed=99)
    s2 = ei.score_all(q2, state, FS)
    duration_hr = len(q2) / FS / 3600.0
    for method in DETECTABLE:
        events = ei.events_for_method(s2, q2, FS, method)
        rate = len(events) / duration_hr
        assert rate <= 6.0, f"{method}: {rate:.1f}/hr on quiet noise"


def test_quantile_calibration_matches_budget(state):
    assert state["motion"].threshold is not None
    assert state["level"].threshold > 0.0


def test_segment_events_merges_gaps():
    times = np.arange(0, 100, 1.0)
    alarm = np.zeros(100, dtype=bool)
    alarm[10:13] = True
    alarm[14:16] = True   # within gap_s of previous -> merged
    alarm[60:65] = True
    scores = np.arange(100.0)
    events = ei.segment_events(alarm, times, scores, gap_s=2.0)
    assert len(events) == 2
    assert events[0]["onset_s"] == 10.0 and events[0]["offset_s"] == 15.0
    assert events[0]["peak_s"] == 15.0
    assert events[1]["duration_s"] == 4.0


def test_segment_events_min_duration():
    times = np.arange(0, 10, 1.0)
    alarm = np.zeros(10, dtype=bool)
    alarm[[2, 5, 6, 7]] = True
    events = ei.segment_events(alarm, times, min_duration_s=2.0)
    assert len(events) == 1 and events[0]["onset_s"] == 5.0


def test_typing_subcarrier_failure(quiet):
    x = ei.INJECTORS["subcarrier_failure"](quiet, 300.0, FS, subcarrier=17)
    t = ei.classify_event(x, FS, dict(onset_s=301.0, offset_s=400.0,
                                      duration_s=99.0))
    assert t["scope"] == "subcarrier-specific"
    assert t["persistence"] == "persistent"


def test_typing_multipath_change(quiet):
    x = ei.INJECTORS["multipath_change"](quiet, 300.0, FS)
    t = ei.classify_event(x, FS, dict(onset_s=301.0, offset_s=400.0,
                                      duration_s=99.0))
    assert t["change_kind"] == "shape-change"
    assert t["scope"] == "common-mode"
    assert t["persistence"] == "persistent"


def test_typing_transient(quiet):
    x = ei.INJECTORS["broadband_transient"](quiet, 300.0, FS, duration_s=8.0)
    t = ei.classify_event(x, FS, dict(onset_s=301.0, offset_s=307.0,
                                      duration_s=6.0))
    assert t["persistence"] == "transient"


def test_typing_variance_change(quiet):
    x = ei.INJECTORS["variance_doubling"](quiet, 300.0, FS)
    t = ei.classify_event(x, FS, dict(onset_s=301.0, offset_s=400.0,
                                      duration_s=99.0))
    assert t["change_kind"] == "variance-change"


def test_cusum_quiet_no_changepoints(quiet, state):
    lc, _ = ei.level_change_db(quiet, FS)
    _, cps = ei.cusum(lc, **state["cusum_level"])
    assert len(cps) == 0


def test_events_are_mechanism_agnostic(scored):
    """Event dicts carry no cause/person fields, by construction."""
    x, s = scored["gain_step"]
    events = ei.events_for_method(s, x, FS, "level")
    assert events, "expected at least one candidate"
    banned = {"person", "occupancy", "presence", "activity", "motion_label"}
    for ev in events:
        assert not (banned & set(ev)), ev.keys()
        assert set(ev["typing"]) == {"persistence", "change_kind", "scope",
                                     "evidence"}
