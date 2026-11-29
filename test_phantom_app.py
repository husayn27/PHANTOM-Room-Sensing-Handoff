"""Integration and regression tests for Phase 10 Unified Application Server and UI."""
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time

import pytest

import phantom_app as PA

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

    # Test seek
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
        assert len(cnn["pooled_vector"]) == 16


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

        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        app.close()
