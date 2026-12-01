#!/usr/bin/env python3
"""HDI training skeleton tests (simulated mechanics only, marked)."""
import json

import pytest

from hdi_training import (AwaitingData, TASKS, evaluation_protocol,
                          feature_guard, train_task, trial_label_index)


def test_all_ten_tasks_declared_with_baselines():
    assert len(TASKS) == 10
    for name, spec in TASKS.items():
        assert spec["model"] and spec["baseline"] and spec["inputs"], name
    mods = {s["modality"] for s in TASKS.values()}
    assert "human-wifi" in mods and "device-telemetry" in mods


def test_feature_guard_blocks_leakage():
    ok = ["amp_mean_l1", "phase_std_l3", "rssi_phone01_n2", "zone_incidence_2"]
    assert feature_guard(ok) == ok
    for bad in ("trial_id", "label_sitting", "file_path", "split",
                "instruction_text", "time_of_day", "occupant_count"):
        with pytest.raises(ValueError):
            feature_guard(ok + [bad])


def test_trial_label_index_requires_data(tmp_path):
    with pytest.raises(AwaitingData):
        trial_label_index(str(tmp_path))
    (tmp_path / "hdi-trials.jsonl").write_text(json.dumps({
        "trial_id": "A01", "status": "done", "split": "train",
        "truth": {"occupants": 0}}) + "\n")
    idx = trial_label_index(str(tmp_path))
    assert idx["A01"]["split"] == "train"


def test_train_task_real_path_honest_about_missing_data(tmp_path):
    with pytest.raises(AwaitingData):
        train_task("occupant_count", folder=str(tmp_path))
    with pytest.raises(AwaitingData):
        train_task("activity", folder=str(tmp_path), acquisition_dir=None)


def test_train_task_dry_run_mechanics_marked_simulated():
    rep = train_task("occupant_count", dry_run=True, seed=1)
    assert rep["simulated"] is True
    assert "SIMULATED" in rep["note"]
    mech = rep["mechanics"]
    assert mech["loss_finite"] is True
    assert mech["baseline_fit"] is True
    assert mech["model_params"] < 250_000          # mission size budget
    assert "accuracy" not in rep and "f1" not in rep  # nothing claimed


def test_device_task_dry_run_baseline_only():
    rep = train_task("device_presence", dry_run=True, seed=2)
    assert rep["mechanics"]["baseline_fit"] is True
    assert "model_params" not in rep["mechanics"]    # RF task, no NN claim


def test_evaluation_protocol_is_binding():
    p = evaluation_protocol()
    assert "paired" in p["comparisons"]
    assert "SPENT" in p["blind"]
    assert "whole trials" in p["partitioning"]
