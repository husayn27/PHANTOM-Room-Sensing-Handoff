#!/usr/bin/env python3
"""HDI metric definition tests (small simulated pair lists, marked
simulated - these validate the math, never the system)."""
from hdi_evaluate import (counting, degradation_curve, detection_pr,
                          event_pr_latency, macro_f1, recovery_times,
                          zone_accuracy)


def test_counting_mae_and_exact():
    out = counting([0, 1, 2, 3, 1], [0, 1, 2, 2, 2])
    assert out["mae"] == 0.4 and out["exact_accuracy"] == 0.6 and out["n"] == 5


def test_macro_f1_perfect_and_partial():
    labels = ["sitting", "walking"]
    assert macro_f1(labels, labels, labels)["macro_f1"] == 1.0
    out = macro_f1(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert out["per_class"]["a"] == 0.6667 and out["per_class"]["b"] == 0.8
    assert out["macro_f1"] == 0.7333


def test_detection_pr_and_false_alarm():
    out = detection_pr([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert out["precision"] == 0.5 and out["recall"] == 0.5
    assert out["false_alarm_rate"] == 0.3333
    none_pred = detection_pr([1, 0], [0, 0])
    assert none_pred["precision"] is None and none_pred["false_alarm_rate"] == 0.0


def test_zone_accuracy():
    out = zone_accuracy(["desk_1", "aisle", "desk_2"], ["desk_1", "desk_1", "desk_2"])
    assert out["zone_accuracy"] == 0.6667


def test_event_pr_latency_window_matching():
    out = event_pr_latency([10.0, 20.0, 30.0], [12.0, 21.0, 60.0],
                           match_window_s=5.0)
    assert out["matched"] == 2 and out["missed"] == 1 and out["spurious"] == 1
    assert out["latency_s_mean"] == 1.5
    assert out["precision"] == 0.6667 and out["recall"] == 0.6667


def test_recovery_times():
    out = recovery_times([100.0, 200.0], [130.0, 250.0])
    assert out["recovery_s_mean"] == 40.0 and out["recovered"] == 2


def test_degradation_curve():
    out = degradation_curve({3: 0.9, 2: 0.8, 1: 0.55})
    assert out["curve"][0]["n_links"] == 3
    assert out["drop_vs_full"] == 0.35
    assert degradation_curve({})["drop_vs_full"] is None
