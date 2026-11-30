"""Tests for the sensing-mode registry and its Studio integration."""
import json
from pathlib import Path

import pytest

import phantom_app as PA
import phantom_sensing_modes as SM

HERE = Path(__file__).resolve().parent


def test_registry_loads_with_resolved_evidence():
    reg = SM.load_registry(HERE)
    assert set(reg) == {"multimodal", "radar", "wifi", "wifi-bedroom"}
    for mode in reg.values():
        assert mode["status"] in SM.STATUSES
        assert mode["display_name"] and mode["sensors"] and mode["notes"]
        assert mode["evidence"], mode["id"]
        for ev in mode["evidence"]:
            assert ev["source_path"] and ev["metric"] and ev["path"]
            assert "missing" in ev and "value" in ev


def test_evidence_values_come_from_real_files():
    reg = SM.load_registry(HERE)
    run03 = json.loads((HERE / SM.RUN03).read_text())
    cross = json.loads((HERE / SM.CROSSROOM).read_text())
    radar_f1 = next(e for e in reg["radar"]["evidence"] if e["metric"] == "deployed_rf_macro_f1_P7")
    assert radar_f1["missing"] is False
    assert radar_f1["value"] == run03["cv"]["rf_deployed"]["macro_f1"]
    verdict = next(e for e in reg["wifi"]["evidence"] if e["metric"] == "capability_verdict")
    assert verdict["value"] == run03["promotion"]["verdict"] == "KEEP_DEPLOYED_RF"
    bedroom = next(e for e in reg["wifi-bedroom"]["evidence"] if e["metric"] == "bedroom_labeled_accuracy")
    assert bedroom["value"] == cross["headline"]["labeled_crossroom_accuracy"] == "NOT_MEASURED"


def test_missing_results_file_reported_not_fabricated(tmp_path):
    reg = SM.load_registry(tmp_path)  # empty dir: every evidence source is absent
    for mode in reg.values():
        for ev in mode["evidence"]:
            assert ev["missing"] is True
            assert ev["value"] is None
            assert "not found" in ev["detail"]


def test_missing_field_reported_not_fabricated(tmp_path):
    source = tmp_path / SM.RUN03
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps({"promotion": {"verdict": "X"}}))  # cv tree absent
    reg = SM.load_registry(tmp_path)
    f1 = next(e for e in reg["radar"]["evidence"] if e["metric"] == "deployed_rf_macro_f1_P7")
    assert f1["missing"] is True and f1["value"] is None
    verdict = next(e for e in reg["wifi"]["evidence"] if e["metric"] == "capability_verdict")
    assert verdict["missing"] is False and verdict["value"] == "X"


def test_selection_round_trip(tmp_path):
    assert SM.load_selection(tmp_path) == SM.DEFAULT_MODE
    SM.save_selection(tmp_path, "wifi")
    assert SM.load_selection(tmp_path) == "wifi"
    with pytest.raises(ValueError):
        SM.save_selection(tmp_path, "lidar")
    with pytest.raises(ValueError):
        SM.save_selection(None, "wifi")


@pytest.fixture(scope="module")
def app_instance():
    app = PA.create_app()
    app.decide_once()
    yield app
    app.close()


def test_state_serialization_shape(app_instance):
    block = app_instance.state()["sensing_modes"]
    assert block["active"] in SM.REGISTRY
    assert block["advisory_only"] is True
    assert "does NOT re-route" in block["note"] or "not re-route" in block["note"]
    assert set(block["modes"]) == set(SM.REGISTRY)
    json.dumps(block)  # must stay JSON-serializable


def test_action_switches_mode_without_touching_pipeline(app_instance):
    before = app_instance.inference_mode
    st = app_instance.action("sensing_mode", {"mode": "wifi"})
    assert st["sensing_modes"]["active"] == "wifi"
    # Advisory only: inference pipeline selection must be unchanged.
    assert app_instance.inference_mode == before
    st = app_instance.action("sensing_mode", {"mode": SM.DEFAULT_MODE})
    assert st["sensing_modes"]["active"] == SM.DEFAULT_MODE


def test_action_rejects_unknown_mode(app_instance):
    with pytest.raises(ValueError):
        app_instance.action("sensing_mode", {"mode": "lidar"})


def test_action_persists_when_data_dir(tmp_path):
    app = PA.create_app(data=tmp_path)
    try:
        app.action("sensing_mode", {"mode": "wifi-bedroom"})
        assert SM.load_selection(tmp_path) == "wifi-bedroom"
        persisted = json.loads((tmp_path / SM.SELECTION_FILE).read_text())
        assert persisted["active"] == "wifi-bedroom"
    finally:
        app.close()
