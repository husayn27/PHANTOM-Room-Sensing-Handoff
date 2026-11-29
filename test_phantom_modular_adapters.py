"""Unit tests for modular sensor interfaces and cross-environment adaptation framework."""
import pytest
from phantom_modular_adapters import (
    BaseSensorAdapter,
    CrossEnvironmentManager,
    DepthSensorAdapter,
    MultiTargetRadarAdapter,
    SimulatedDepthSensorAdapter,
    SimulatedMultiTargetRadarAdapter,
    SimulatedThermalAdapter,
    ThermalSensorAdapter,
)


def test_base_sensor_adapter_contract():
    class DummyAdapter(BaseSensorAdapter):
        def process_frame(self, raw_payload, timestamp_ns):
            return {"processed": True, "raw": raw_payload}

    adapter = DummyAdapter("dummy1", "test_kind", rate_hz=5.0, capabilities=["dummy_cap"])
    assert adapter.sensor_id == "dummy1"
    assert adapter.kind == "test_kind"
    assert adapter.rate_hz == 5.0
    assert "dummy_cap" in adapter.capabilities
    st = adapter.status()
    assert st["sensor_id"] == "dummy1"
    assert st["adapted"] is False

    res = adapter.adapt_environment({"width_m": 4.0, "depth_m": 3.0})
    assert res["status"] == "adapted"
    assert adapter.status()["adapted"] is True


def test_simulated_thermal_adapter():
    thermal = SimulatedThermalAdapter("thermal1", rows=8, cols=8, rate_hz=10.0)
    assert thermal.sensor_id == "thermal1"
    assert thermal.kind == "thermal_array"

    # Adapt environment
    adapt_res = thermal.adapt_environment({"width_m": 4.0, "depth_m": 3.2}, baseline={"ambient_temperature_c": 22.5})
    assert adapt_res["status"] == "adapted"
    assert thermal.ambient_c == 22.5

    # Generate frame with occupant target
    targets = [{"norm_x": 0.5, "norm_y": 0.5, "temp_c": 35.0}]
    frame = thermal.generate_frame(timestamp_ns=1_000_000_000, targets=targets)
    assert frame["sensor"] == "thermal1"
    assert frame["simulated"] is True
    assert frame["rows"] == 8
    assert frame["cols"] == 8
    assert frame["max_temperature_c"] > 25.0
    assert frame["hot_pixels"] >= 1
    assert frame["presence_detected"] is True
    assert len(frame["centroids"]) == 1


def test_simulated_multi_target_radar_adapter():
    radar = SimulatedMultiTargetRadarAdapter("radar_mt1", rate_hz=10.0)
    assert radar.kind == "multi_target_radar"

    # Environment adaptation with sensor pose
    res = radar.adapt_environment({
        "width_m": 5.0,
        "depth_m": 4.0,
        "sensors": {
            "radar_mt1": {"x_m": 2.5, "y_m": 0.0, "heading_deg": 90.0}
        }
    })
    assert res["status"] == "adapted"

    # Multi-target frame
    targets = [
        {"x_mm": 500, "y_mm": 2000, "speed_cm_s": 80},
        {"x_mm": -400, "y_mm": 1500, "speed_cm_s": -30},
    ]
    frame = radar.generate_frame(timestamp_ns=1_000_000_000, targets=targets)
    assert frame["sensor"] == "radar_mt1"
    assert frame["simulated"] is True
    assert frame["target_count"] == 2
    assert frame["presence"] is True
    assert len(frame["targets"]) == 2
    t1 = frame["targets"][0]
    assert "room_x_m" in t1
    assert "room_y_m" in t1
    assert abs(t1["speed_m_s"] - 0.8) < 0.15


def test_simulated_depth_sensor_adapter():
    depth = SimulatedDepthSensorAdapter("depth1", zones_x=8, zones_y=8, rate_hz=15.0)
    assert depth.kind == "depth_tof_array"

    # Adapt environment
    adapt_res = depth.adapt_environment({"height_m": 3.0})
    assert adapt_res["status"] == "adapted"
    assert depth.ceiling_height_m == 3.0

    # Generate frame with occupant
    occupants = [{"norm_x": 0.5, "norm_y": 0.5, "height_mm": 1800.0}]
    frame = depth.generate_frame(timestamp_ns=1_000_000_000, occupants=occupants)
    assert frame["sensor"] == "depth1"
    assert frame["simulated"] is True
    assert frame["occupied_zones"] >= 1
    assert frame["presence_detected"] is True
    assert frame["max_height_m"] > 1.0


def test_cross_environment_manager():
    mgr = CrossEnvironmentManager(room_config={"width_m": 4.5, "depth_m": 3.5, "height_m": 2.8})
    assert len(mgr.adapters) == 3

    # Generate synchronized multi-modal frame
    occupants = [{"x_m": 2.0, "y_m": 2.5, "speed_m_s": 0.5}]
    frame = mgr.generate_simulated_frame(occupants=occupants)
    assert frame["simulated"] is True
    assert frame["occupant_count"] == 1
    assert "thermal1" in frame["sensors"]
    assert "radar_mt1" in frame["sensors"]
    assert "depth1" in frame["sensors"]
    assert frame["sensors"]["thermal1"]["simulated"] is True
    assert frame["sensors"]["radar_mt1"]["simulated"] is True
    assert frame["sensors"]["depth1"]["simulated"] is True

    # Re-adaptation to new room geometry
    update_res = mgr.update_room({"width_m": 6.0, "depth_m": 5.0})
    assert update_res["room_width_m"] == 6.0
    assert update_res["status"] == "CALIBRATED"
