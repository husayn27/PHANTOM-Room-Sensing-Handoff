"""Integration and regression tests for Phase 10 Unified Application Server and UI."""
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time

import pytest

import phantom_app as PA
import phantom_benchmarks as B

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def app_instance():
    app = PA.create_app()
    app.decide_once()
    yield app
    app.close()


def test_app_initialization_and_mode(app_instance):
    st = app_instance.state()
    assert st["mode"] == "REPLAY"
    assert st["is_simulated"] is False
    assert st["offline_studio_status"] == PA.STATUS
    assert "trials_by_category" in st
    # Verify all 5 categories are present
    cats = st["trials_by_category"]
    for c in ["EMPTY", "STATIONARY", "WALKING", "ENTRY_EXIT", "ENVIRONMENT"]:
        assert c in cats
        assert len(cats[c]) > 0


def test_replay_transport_actions(app_instance):
    # Test pause
    st = app_instance.action("pause", {"paused": True})
    assert app_instance.replay["paused"] is True

    # Test play
    st = app_instance.action("play", {})
    assert app_instance.replay["paused"] is False

    # Test speed adjustment across valid speeds
    for sp in [0.5, 1.0, 2.0, 4.0, 8.0]:
        st = app_instance.action("speed", {"speed": sp})
        assert app_instance.replay["speed"] == sp

    # Test seek. Return to 1x speed first: at 8x the position advances 8x wall
    # clock, so the per-tick decision cost alone can exceed the 1 s tolerance
    # without the seek being inaccurate.
    st = app_instance.action("speed", {"speed": 1.0})
    st = app_instance.action("seek", {"position_s": 12.0})
    app_instance.decide_once()
    assert abs(app_instance.state()["replay"]["position_s"] - 12.0) < 1.0

    # Test restart
    st = app_instance.action("restart", {})
    app_instance.decide_once()
    assert app_instance.state()["replay"]["position_s"] < 2.0


def test_sensor_failure_simulation(app_instance):
    # Apply simulated missing sensor
    st = app_instance.action("simulation", {
        "missing": ["radar1"],
        "csi_drop_prob": 0.3,
        "blind": "radar2"
    })
    app_instance.decide_once()
    assert app_instance.simulated() is True
    assert app_instance.state()["is_simulated"] is True

    # Clear simulation
    st = app_instance.action("simulation_clear", {})
    app_instance.decide_once()
    assert app_instance.simulated() is False
    assert app_instance.state()["is_simulated"] is False


def test_explainability_backend(app_instance):
    # Seek to 10s to ensure full 20-sample window
    app_instance.action("seek", {"position_s": 10.0})
    app_instance.decide_once()

    exp = app_instance.explain()
    assert "timestamp_ns" in exp
    assert "fusion_trace" in exp
    assert len(exp["fusion_trace"]) >= 5
    assert "rf_experts" in exp
    assert "radar1" in exp["rf_experts"]
    assert "radar2" in exp["rf_experts"]
    assert "csi1" in exp["rf_experts"]

    # Verify CNN explainability
    assert "cnn_model" in exp
    cnn = exp["cnn_model"]
    if cnn["available"]:
        assert "probabilities" in cnn
        assert "predicted_label" in cnn
        assert len(cnn["conv1_feature_maps"]) == 16
        assert len(cnn["conv2_feature_maps"]) == 16
        assert len(cnn["conv1_feature_maps"][0]) == 20
        assert len(cnn["pooled_vector"]) == 16

    # Verify enriched fusion trace structure
    trace = {t["step"]: t for t in exp["fusion_trace"]}
    assert 3 in trace and "experts" in trace[3]
    assert "radar1" in trace[3]["experts"]
    assert 4 in trace and "disagreement" in trace[4]
    assert 5 in trace and "probabilities" in trace[5]
    assert "final_label" in trace[5] and "reliability" in trace[5]


def test_baseline_computed_once_per_decision(app_instance):
    from unittest.mock import patch
    if not app_instance.baseline:
        pytest.skip("Optional CNN baseline unavailable")
    app_instance.action("pause", {"paused": True})
    app_instance.action("seek", {"position_s": 10.0})
    with patch.object(app_instance.baseline, "predict", wraps=app_instance.baseline.predict) as predict:
        app_instance.decide_once()
        app_instance.decide_once()
        assert predict.call_count == 1


def test_failure_experiment_framework(app_instance):
    # All eight failure types must be registered
    assert len(B.FAILURE_TYPES) == 8
    for ft in B.FAILURE_TYPES:
        cfg = B.failure_config(ft, 0.5)
        assert set(cfg) == {"missing", "csi_drop", "blind"}

    # Invalid failure type is rejected
    with pytest.raises(ValueError):
        B.failure_config("nonexistent_fault")

    # Run one experiment end to end and validate the output structure
    res = B.run_failure_experiment(app_instance, "radars_missing", 0.5)
    assert res["failure_type"] == "radars_missing"
    assert res["simulated"] is True
    assert res["windows_evaluated"] > 100
    for section in ("baseline", "failure"):
        for metric in ("macro_f1", "occupancy_accuracy", "false_vacant_rate", "unknown_rate"):
            assert 0.0 <= res[section][metric] <= 1.0
    d = res["degradation"]
    assert d["delta_macro_f1"] < 0  # losing both radars must degrade 3-class F1
    assert d["failure_induced_errors"] > 0
    assert len(res["per_trial"]) > 0

    # Determinism: re-running produces identical aggregate metrics
    res2 = B.run_failure_experiment(app_instance, "csi_drop", 0.5)
    res3 = B.run_failure_experiment(app_instance, "csi_drop", 0.5)
    assert res2["degradation"] == res3["degradation"]
    assert res2["failure"]["macro_f1"] == res3["failure"]["macro_f1"]


def test_failure_experiment_action_and_cache(app_instance):
    res = app_instance.action("failure_experiment", {"failure_type": "radar1_missing", "severity": 0.5})
    assert res["failure_type"] == "radar1_missing"
    assert "radar1_missing@0.5" in app_instance.failure_experiments

    # Second call returns the cached result (same object), not a recompute
    res2 = app_instance.action("failure_experiment", {"failure_type": "radar1_missing", "severity": 0.5})
    assert res2 is res

    # State exposes types and cached results for the Research page
    st = app_instance.state()
    assert "failure_experiment_types" in st
    assert len(st["failure_experiment_types"]) == 8
    assert "radar1_missing@0.5" in st["failure_experiments"]

    # Missing failure_type is a client error
    with pytest.raises(ValueError):
        app_instance.action("failure_experiment", {})


def test_benchmarks_backend(app_instance):
    b = app_instance.benchmarks
    assert "phase7" in b
    assert "phase8" in b
    assert "phase9" in b
    assert "phase10" in b
    assert len(b["phase7"]["reports"]) >= 4
    assert len(b["phase8"]["static_scenarios"]) >= 3
    assert "pooled" in b["phase10"]


def test_http_server_endpoints():
    app = PA.create_app()
    token = "testtoken123"
    html_file = HERE / "phantom_app.html"
    server = PA.ThreadingHTTPServer(("127.0.0.1", 8788), PA.app_handler(app, token, html_file))
    server.daemon_threads = True

    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.1)

    try:
        conn = HTTPConnection("127.0.0.1", 8788)

        # 1. Main index
        conn.request("GET", "/")
        resp = conn.getresponse()
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "PHANTOM" in html
        assert "Command Center" in html
        assert "Spatial Intelligence" in html
        assert "AI & Model Explainability" in html
        assert "Research & Benchmarking" in html

        # 2. Direct page routes (e.g. /spatial, /explainability)
        for route in ["/index.html", "/spatial", "/sensors", "/explainability", "/history", "/automation", "/research"]:
            conn.request("GET", route)
            resp = conn.getresponse()
            assert resp.status == 200
            resp.read()

        # 3. Favicon (returns 204 No Content, not 404!)
        conn.request("GET", "/favicon.ico")
        resp = conn.getresponse()
        assert resp.status == 204
        resp.read()

        # 4. API state
        conn.request("GET", "/api/state")
        resp = conn.getresponse()
        assert resp.status == 200
        st = json.loads(resp.read().decode("utf-8"))
        assert st["mode"] == "REPLAY"

        # 5. API explain
        conn.request("GET", "/api/explain")
        resp = conn.getresponse()
        assert resp.status == 200
        exp = json.loads(resp.read().decode("utf-8"))
        assert "fusion_trace" in exp

        # 6. API benchmarks
        conn.request("GET", "/api/benchmarks")
        resp = conn.getresponse()
        assert resp.status == 200
        bm = json.loads(resp.read().decode("utf-8"))
        assert "phase10" in bm

        # 7. API adapters
        conn.request("GET", "/api/adapters")
        resp = conn.getresponse()
        assert resp.status == 200
        ad = json.loads(resp.read().decode("utf-8"))
        assert ad["simulated"] is True

        # 8. Failure experiment POST (token-protected)
        body = json.dumps({"failure_type": "csi_missing", "severity": 0.5})
        conn.request("POST", "/api/failure_experiment", body=body,
                     headers={"Content-Type": "application/json", "X-Studio-Token": token})
        resp = conn.getresponse()
        assert resp.status == 200
        fe = json.loads(resp.read().decode("utf-8"))
        assert fe["failure_type"] == "csi_missing"
        assert fe["windows_evaluated"] > 0
        assert "degradation" in fe

        # 9. Failure experiment POST without token is rejected
        conn.request("POST", "/api/failure_experiment", body=body,
                     headers={"Content-Type": "application/json", "X-Studio-Token": "wrong"})
        resp = conn.getresponse()
        assert resp.status == 403
        resp.read()

        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        app.close()


def test_simulated_live_lifecycle(app_instance):
    """Verifies simulated-live acquisition feeds packets through the LIVE intake pipeline."""
    # Start simulated live on an empty trial at 4x speed for quick test
    st = app_instance.action("sim_live_start", {"speed": 4.0})
    assert st["input_source"] == "SIMULATED_LIVE"
    assert st["is_simulated"] is True
    assert st["sim_live"] is not None
    assert st["mode"] == "LIVE"

    # Let the feeder thread push packets into the live ring buffers
    time.sleep(0.4)
    st = app_instance.state()
    assert st["sim_live"]["stats"]["packets"] > 0

    # Live decide should process buffered packets without error
    app_instance.decide_once()
    assert app_instance.error is None

    # Stop simulated live and verify clean return to replay mode
    st = app_instance.action("sim_live_stop", {})
    assert st["input_source"] == "REPLAY"
    assert st["sim_live"] is None
    assert st["mode"] == "REPLAY"


def test_sim_live_stop_clears_injection(app_instance):
    """Regression: stopping sim-live must clear injection flags, otherwise the
    SIMULATION ACTIVE banner goes stale over the follow-on replay (cosmetic bug)."""
    st = app_instance.action("sim_live_start", {"speed": 4.0})
    assert st["input_source"] == "SIMULATED_LIVE"
    app_instance.action("simulate", {"missing": ["radar1"], "csi_drop": 0.5})
    st = app_instance.state()
    assert st["is_simulated"] is True

    st = app_instance.action("sim_live_stop", {})
    assert st["input_source"] == "REPLAY"
    assert st["is_simulated"] is False, "stale SIMULATION banner after sim-live stop"
    assert st["sim_detail"]["missing"] == []
    assert st["sim_detail"]["csi_drop"] == 0.0
    assert st["sim_detail"]["blind"] is None


def test_live_hardware_mode():
    """Verifies that UnifiedApp can tail a real/active hardware acquisition in LIVE mode."""
    source_dir = PA.HERE / "experiments" / "phase7-recovery-20261128" / "acquisition-03"
    if not (source_dir / "session.json").is_file():
        pytest.skip("Physical acquisition directory not found")

    app = PA.create_app(source=source_dir, mode="LIVE")
    try:
        app.launch()
        time.sleep(1.0)
        st = app.state()
        assert st["mode"] == "LIVE"
        assert st["input_source"] == "LIVE_HARDWARE"
        assert st["is_simulated"] is False
        assert st["live_available"] is True
        assert st["source"]["path"] == str(source_dir)

        # Baseline CNN and adaptive decision are computed
        assert st["baseline_loaded"] is True
        app.decide_once()
        assert app.error is None
        st = app.state()
        assert st.get("decision") is not None

        # Explainability runs on the live window
        exp = app.explain()
        assert exp["decision"]["mode"] in ("FULL", "DEGRADED", "CSI_ONLY", "UNAVAILABLE")
        if exp["decision"]["mode"] == "UNAVAILABLE":
            assert exp["decision"]["occupancy"] == "UNKNOWN"
        assert len(exp["fusion_trace"]) == 5

        # Switch to REPLAY and switch back to LIVE
        st_rep = app.action("mode", {"mode": "REPLAY", "trial": "B02-05-ENTRY_EXIT-A01", "speed": 1.0})
        assert st_rep["mode"] == "REPLAY"
        assert st_rep["input_source"] == "REPLAY"

        st_live = app.action("mode", {"mode": "LIVE"})
        assert st_live["mode"] == "LIVE"
        assert st_live["input_source"] == "LIVE_HARDWARE"
    finally:
        app.close()




def test_live_session_recording_and_truth_marks(tmp_path):
    source_dir = PA.HERE / "experiments" / "phase7-recovery-20261128" / "acquisition-03"
    if not (source_dir / "session.json").is_file():
        pytest.skip("Physical acquisition directory not found")
    app = PA.create_app(source=source_dir, mode="LIVE", session_dir=tmp_path)
    try:
        app.launch()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and app.session.records < 3:
            time.sleep(0.2)
        st = app.action("truth", {"occupancy": "OCCUPIED"})
        assert st["live_session"]["truth"]["occupancy"] == "OCCUPIED"
        with pytest.raises(ValueError):
            app.action("truth", {"occupancy": "MAYBE"})
        st = app.action("truth", {"occupancy": None})
        assert st["live_session"]["truth"] is None
        assert st["live_session"]["error"] is None
    finally:
        app.close()
    lines = [json.loads(x) for x in next(tmp_path.glob("session-*.jsonl")).read_text().splitlines()]
    kinds = [x["kind"] for x in lines]
    assert kinds[0] == "header" and kinds.count("truth") == 2 and kinds.count("decision") >= 3
    d = next(x for x in lines if x["kind"] == "decision")
    assert {"phase8", "experts", "tracker", "spatial", "health", "links"} <= set(d)
    assert set(d["health"]) == {"radar1", "radar2", "csi1", "accelerometer1", "light1"}
