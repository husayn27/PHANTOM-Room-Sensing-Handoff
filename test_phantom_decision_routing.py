"""Tests for inference-mode decision routing (wifi / radar / combined).

The selected mode is the active decision engine: its prediction is routed to the
tracker, automation, supervisor and history, while the combined engine's own
decision is preserved untouched for comparison. Missing evidence must route as
UNKNOWN, never as an empty room.
"""
import json

import pytest

import phantom_app as PA
import phantom_wifi as W


def _out():
    """Minimal combined-engine decision dict in the shape downstream consumes."""
    return dict(occupancy="OCCUPIED", label="WALKING",
                probabilities={"EMPTY": 0.05, "STATIONARY": 0.15, "WALKING": 0.80},
                p_occupied=0.95, reliability="HIGH", mode="adaptive",
                context={"flags": ["LIGHTS_OFF"]}, disagreement={"radars": False})


def _pred(occupancy="VACANT", label="EMPTY", p_empty=0.9):
    """Builds a prediction dict; p_empty is P(EMPTY) so 0.9 -> VACANT, 0.1 -> OCCUPIED."""
    return W.prediction([p_empty, 0.5 * (1 - p_empty), 0.5 * (1 - p_empty)], "test basis", 1.0)


def test_route_prediction_combined_passthrough():
    out = _out()
    assert W.route_prediction(_pred(), out, "combined") is out
    assert W.route_prediction(_pred(), out, "lidar") is out  # unknown modes never route


def test_route_prediction_wifi_fields():
    routed = W.route_prediction(_pred("VACANT", "EMPTY", 0.9), _out(), "wifi")
    assert routed["occupancy"] == "VACANT" and routed["label"] == "EMPTY"
    assert routed["routed_from"] == "wifi"
    assert routed["reliability"] == "LOW"  # experimental path stays conservative
    assert routed["context"]["flags"] == []  # no borrowed light/accel context
    assert routed["combined_occupancy"] == "OCCUPIED"
    assert routed["combined_label"] == "WALKING"


def test_route_prediction_radar_keeps_reliability_assessment():
    routed = W.route_prediction(_pred("OCCUPIED", "STATIONARY", 0.1), _out(), "radar")
    assert routed["occupancy"] == "OCCUPIED" and routed["label"] == "STATIONARY"
    assert routed["reliability"] == "HIGH"
    assert routed["context"]["flags"] == []


def test_route_prediction_missing_evidence_is_unknown_not_empty():
    unknown = W.prediction(None, "test basis", 0.0, reason="Insufficient fresh CSI packets")
    assert unknown["occupancy"] == "UNKNOWN"
    routed = W.route_prediction(unknown, _out(), "wifi")
    assert routed["occupancy"] == "UNKNOWN"
    assert routed["label"] == "UNKNOWN"


@pytest.fixture(scope="module")
def app_instance():
    app = PA.create_app()
    app.decide_once()
    yield app
    app.close()


def _force_tick(app):
    """decide_once skips ticks closer than interval_ns; tests need an immediate tick."""
    with app.lock:
        app.last_end = None
    app.decide_once()


def test_combined_mode_leaves_decision_untouched(app_instance):
    app = app_instance
    assert app.inference_mode == "combined"
    out = app.result["adaptive"]
    assert "routed_from" not in out
    # The combined engine's own decision is stashed and the modality cache is warm.
    assert app.combined_decision is not None
    assert app._modality_cache is not None
    assert set(app.comparison["predictions"]) == {"wifi", "radar", "combined"}


def test_wifi_mode_genuinely_reroutes(app_instance):
    app = app_instance
    app.action("inference_mode", {"mode": "wifi"})
    try:
        _force_tick(app)
        out = app.result["adaptive"]
        assert out["routed_from"] == "wifi"
        wifi = app.comparison["predictions"]["wifi"]
        assert out["occupancy"] == wifi["occupancy"]
        assert out["label"] == wifi["label"]
        assert out["context"]["flags"] == []
        # The combined engine's decision is preserved, not overwritten.
        assert "combined_occupancy" in out
        assert app.combined_decision["occupancy"] == out["combined_occupancy"]
        # Combined comparison card still reports the combined engine itself.
        combined = app.comparison["predictions"]["combined"]
        assert combined["occupancy"] == app.combined_decision["occupancy"]
    finally:
        app.action("inference_mode", {"mode": "combined"})
        app.decide_once()


def test_radar_mode_genuinely_reroutes(app_instance):
    app = app_instance
    app.action("inference_mode", {"mode": "radar"})
    try:
        _force_tick(app)
        out = app.result["adaptive"]
        assert out["routed_from"] == "radar"
        radar = app.comparison["predictions"]["radar"]
        assert out["occupancy"] == radar["occupancy"]
        assert out["label"] == radar["label"]
    finally:
        app.action("inference_mode", {"mode": "combined"})
        app.decide_once()


def test_history_and_disagreement_structures(app_instance):
    app = app_instance
    app.decide_once()
    assert len(app.decision_history) >= 1
    row = app.decision_history[-1]
    assert set(row) >= {"t", "active", "disagreement", "wifi", "radar", "combined"}
    for mode in ("wifi", "radar", "combined"):
        assert set(row[mode]) >= {"occupancy", "label", "p_occupied", "confidence",
                                  "uncertain", "compute_ms"}
    comp = app.comparison
    assert "disagreement_kind" in comp and "disagreement_detail" in comp
    assert comp["active_mode"] == app.inference_mode
    for ev in app.disagreement_events:
        assert ev["kind"] in ("OCCUPANCY", "ACTIVITY") and ev["detail"]


def test_state_routing_block_and_spatial_provenance(app_instance):
    app = app_instance
    st = app.state()
    routing = st["decision_routing"]
    assert routing["active"] == "combined"
    assert routing["spatial_provenance"] is None
    assert "decision_history" in st and "disagreement_events" in st
    json.dumps(st["decision_history"]) and json.dumps(st["disagreement_events"])
    app.action("inference_mode", {"mode": "wifi"})
    try:
        st = app.state()
        assert st["decision_routing"]["active"] == "wifi"
        assert "NOT Wi-Fi localization" in st["decision_routing"]["spatial_provenance"]
        assert st["selected_decision"] is not None
    finally:
        app.action("inference_mode", {"mode": "combined"})


def test_selected_decision_follows_mode(app_instance):
    app = app_instance
    for mode in ("wifi", "radar", "combined"):
        st = app.action("inference_mode", {"mode": mode})
        selected = st["selected_decision"]
        if st["comparison"] is not None:
            assert selected == st["comparison"]["predictions"][mode]
    app.action("inference_mode", {"mode": "combined"})
