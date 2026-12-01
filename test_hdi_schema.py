#!/usr/bin/env python3
"""HDI data-architecture tests."""
import json

import pytest

from hdi_schema import (LAYOUT, validate_csi_frame, validate_dataset,
                        validate_sensor_health, validate_trial_record)


def test_csi_frame_validation():
    good = {"t_ns": 1, "tx_id": "N1", "rx_id": "N2", "seq": 7,
            "amplitude": [1.0, 0.9], "phase": [0.1, -0.2], "rssi_dbm": -48}
    assert validate_csi_frame(good) is good
    with pytest.raises(ValueError):
        validate_csi_frame(dict(good, amplitude=[1.0]))     # length mismatch
    with pytest.raises(ValueError):
        validate_csi_frame(dict(good, amplitude=[], phase=[]))
    with pytest.raises(ValueError):
        validate_csi_frame(dict(good, rssi_dbm=-300))
    with pytest.raises(ValueError):
        validate_csi_frame({"t_ns": 1})


def test_sensor_health_validation():
    assert validate_sensor_health({"t_ns": 1, "sensor_id": "N2",
                                   "status": "AVAILABLE", "loss_frac": 0.1})
    with pytest.raises(ValueError):
        validate_sensor_health({"t_ns": 1, "sensor_id": "N2",
                                "status": "X", "loss_frac": 1.5})


def _trial(**kw):
    base = {"trial_id": "A01", "status": "done", "planned": {"labels": {}},
            "start_ns": 10, "end_ns": 20, "duration_actual_s": 10.0,
            "truth": {"occupants": 0}, "annotations": []}
    base.update(kw)
    return base


def test_trial_record_separation_and_prediction_ban():
    assert validate_trial_record(_trial())
    with pytest.raises(ValueError):
        validate_trial_record(_trial(truth={"predicted_occupants": 2}))
    with pytest.raises(ValueError):
        validate_trial_record(_trial(truth={"model_output": "walking"}))
    with pytest.raises(ValueError):
        validate_trial_record(_trial(end_ns=5))               # end < start
    with pytest.raises(ValueError):
        validate_trial_record(_trial(annotations=[{"kind": "doorway_enter"}]))
    with pytest.raises(ValueError):
        validate_trial_record(_trial(blind=True, sealed=False))  # no reveal ts
    assert validate_trial_record(
        _trial(blind=True, sealed=False, revealed_utc="2026-12-01T00:00:00Z"))


def test_dataset_audit_incremental(tmp_path):
    rep = validate_dataset(str(tmp_path))
    assert rep["complete"] is False            # empty folder: honest gaps
    (tmp_path / "hdi-manifest.json").write_text("{}")
    (tmp_path / "hdi-trials.jsonl").write_text(
        json.dumps(_trial()) + "\n" + json.dumps(_trial(
            trial_id="A02", truth={"prediction": 1})) + "\n")
    rep = validate_dataset(str(tmp_path))
    trials_chk = next(c for c in rep["checks"] if c["name"] == "trials_valid")
    assert trials_chk["ok"] is False and "1 invalid" in trials_chk["detail"]


def test_layout_documents_raw_streams_and_partitions():
    assert set(LAYOUT["partitions"]) == {"train", "dev", "test"}
    assert "csi_frame" in LAYOUT["raw_streams"]
    assert "device_obs" in LAYOUT["raw_streams"]
    assert "immutability" in LAYOUT
