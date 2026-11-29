"""Modular telemetry adapters and cross-environment adaptation framework.

Provides extensible interfaces and SIMULATED adapters for future sensor modalities:
1. Low-resolution thermal array (e.g. 8x8 / 32x24 thermopile)
2. Multi-target radar (HLK-LD2450 3-target tracking)
3. Time-of-flight depth array (e.g. 8x8 zone ToF)

Includes cross-environment adaptation: coordinate transformations, ambient drift
compensation, and coverage geometry calculations across arbitrary room layouts.
All simulated telemetry is explicitly tagged with simulated=True.
"""
import copy
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class BaseSensorAdapter:
    """Abstract interface for environmental sensor telemetry adapters."""

    def __init__(self, sensor_id: str, kind: str, rate_hz: float, capabilities: List[str]):
        self.sensor_id = sensor_id
        self.kind = kind
        self.rate_hz = rate_hz
        self.capabilities = list(capabilities)
        self.environment: Dict[str, Any] = {}
        self.calibrated_baseline: Optional[Dict[str, Any]] = None
        self.frames_processed = 0
        self.last_timestamp_ns: Optional[int] = None

    def adapt_environment(self, room_config: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Updates sensor spatial pose and environmental calibration baselines."""
        self.environment = dict(room_config)
        if baseline is not None:
            self.calibrated_baseline = dict(baseline)
        return {
            "status": "adapted",
            "sensor_id": self.sensor_id,
            "room_width_m": self.environment.get("width_m", 4.0),
            "room_depth_m": self.environment.get("depth_m", 4.0),
            "has_baseline": self.calibrated_baseline is not None,
        }

    def process_frame(self, raw_payload: Any, timestamp_ns: int) -> Dict[str, Any]:
        """Normalizes raw hardware or simulated frames into canonical telemetry."""
        raise NotImplementedError

    def status(self) -> Dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "kind": self.kind,
            "rate_hz": self.rate_hz,
            "capabilities": self.capabilities,
            "frames_processed": self.frames_processed,
            "last_timestamp_ns": self.last_timestamp_ns,
            "adapted": bool(self.environment),
        }


# ==============================================================================
# Thermal Sensor Adapter (Thermopile Array)
# ==============================================================================

class ThermalSensorAdapter(BaseSensorAdapter):
    """Adapter for low-resolution thermal array sensors (e.g. 8x8 AMG8833 or 32x24 MLX90640)."""

    def __init__(self, sensor_id: str = "thermal1", rows: int = 8, cols: int = 8, rate_hz: float = 10.0):
        super().__init__(
            sensor_id=sensor_id,
            kind="thermal_array",
            rate_hz=rate_hz,
            capabilities=["heat_flux", "occupant_blob_tracking", "ambient_drift_compensation"],
        )
        self.rows = rows
        self.cols = cols
        self.human_min_c = 28.0
        self.human_max_c = 38.0
        self.ambient_c = 21.0
        self.fov_deg = 55.0

    def adapt_environment(self, room_config: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        info = super().adapt_environment(room_config, baseline)
        if baseline and "ambient_temperature_c" in baseline:
            self.ambient_c = float(baseline["ambient_temperature_c"])
        return info

    def process_frame(self, raw_payload: Any, timestamp_ns: int) -> Dict[str, Any]:
        self.frames_processed += 1
        self.last_timestamp_ns = timestamp_ns
        grid = np.asarray(raw_payload.get("temperatures_c", np.full((self.rows, self.cols), self.ambient_c)), dtype=float)
        if grid.shape != (self.rows, self.cols):
            grid = grid.reshape((self.rows, self.cols))

        diff = grid - self.ambient_c
        heat_mask = (grid >= self.human_min_c) & (diff >= 2.0)
        num_hot_pixels = int(np.sum(heat_mask))
        max_temp = float(np.max(grid))
        mean_temp = float(np.mean(grid))

        centroids = []
        if num_hot_pixels > 0:
            y_indices, x_indices = np.where(heat_mask)
            weights = diff[heat_mask]
            w_sum = np.sum(weights)
            if w_sum > 1e-6:
                cx = float(np.sum(x_indices * weights) / w_sum)
                cy = float(np.sum(y_indices * weights) / w_sum)
                centroids.append({"grid_x": round(cx, 2), "grid_y": round(cy, 2), "weight": round(float(w_sum), 2)})

        presence = num_hot_pixels >= 2
        return {
            "sensor": self.sensor_id,
            "kind": self.kind,
            "host_ns": timestamp_ns,
            "rows": self.rows,
            "cols": self.cols,
            "mean_temperature_c": round(mean_temp, 2),
            "max_temperature_c": round(max_temp, 2),
            "ambient_reference_c": round(self.ambient_c, 2),
            "hot_pixels": num_hot_pixels,
            "presence_detected": presence,
            "centroids": centroids,
            "simulated": raw_payload.get("simulated", False),
        }


class SimulatedThermalAdapter(ThermalSensorAdapter):
    """SIMULATED thermal sensor generating realistic heat blobs for room occupants."""

    def __init__(self, sensor_id: str = "thermal1", rows: int = 8, cols: int = 8, rate_hz: float = 10.0):
        super().__init__(sensor_id=sensor_id, rows=rows, cols=cols, rate_hz=rate_hz)
        self.rng = np.random.default_rng(42)

    def generate_frame(self, timestamp_ns: int, targets: Optional[List[Dict[str, float]]] = None) -> Dict[str, Any]:
        """Generates synthetic temperature matrix with ambient gradient and occupant blobs."""
        # Baseline room ambient with small thermal noise
        grid = np.full((self.rows, self.cols), self.ambient_c, dtype=float)
        grid += self.rng.normal(0.0, 0.25, (self.rows, self.cols))

        if targets:
            for t in targets:
                # Target given in normalized [0, 1] coordinates
                tx = t.get("norm_x", 0.5) * (self.cols - 1)
                ty = t.get("norm_y", 0.5) * (self.rows - 1)
                body_temp = t.get("temp_c", 33.5)
                # 2D Gaussian heat spot
                for r in range(self.rows):
                    for c in range(self.cols):
                        dist_sq = (r - ty) ** 2 + (c - tx) ** 2
                        heat_contrib = (body_temp - self.ambient_c) * math.exp(-dist_sq / 2.2)
                        grid[r, c] += heat_contrib

        payload = {
            "temperatures_c": grid.round(2).tolist(),
            "simulated": True,
        }
        return self.process_frame(payload, timestamp_ns)


# ==============================================================================
# Multi-Target Radar Adapter (HLK-LD2450 format)
# ==============================================================================

class MultiTargetRadarAdapter(BaseSensorAdapter):
    """Adapter for multi-target tracking radars (up to 3 simultaneous targets)."""

    def __init__(self, sensor_id: str = "radar_mt1", rate_hz: float = 10.0):
        super().__init__(
            sensor_id=sensor_id,
            kind="multi_target_radar",
            rate_hz=rate_hz,
            capabilities=["multi_target_tracking", "speed_measurement", "coordinate_mapping"],
        )
        self.max_targets = 3
        self.sensor_pose = {"x_m": 0.0, "y_m": 0.0, "heading_deg": 0.0}

    def adapt_environment(self, room_config: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        info = super().adapt_environment(room_config, baseline)
        sensors = room_config.get("sensors", {})
        if self.sensor_id in sensors:
            self.sensor_pose = dict(sensors[self.sensor_id])
        return info

    def to_room_coordinates(self, x_mm: float, y_mm: float) -> Tuple[float, float]:
        """Transforms radar-centric (x_mm right, y_mm forward) to room coordinates (x_m, y_m)."""
        rad = math.radians(self.sensor_pose.get("heading_deg", 0.0))
        rx_m = x_mm / 1000.0
        ry_m = y_mm / 1000.0
        # Rotate and translate
        world_x = self.sensor_pose.get("x_m", 0.0) + (rx_m * math.cos(rad) - ry_m * math.sin(rad))
        world_y = self.sensor_pose.get("y_m", 0.0) + (rx_m * math.sin(rad) + ry_m * math.cos(rad))
        return round(world_x, 3), round(world_y, 3)

    def process_frame(self, raw_payload: Any, timestamp_ns: int) -> Dict[str, Any]:
        self.frames_processed += 1
        self.last_timestamp_ns = timestamp_ns
        raw_targets = raw_payload.get("targets", [])
        mapped_targets = []

        for t in raw_targets[:self.max_targets]:
            x_mm = float(t.get("x_mm", 0))
            y_mm = float(t.get("y_mm", 0))
            speed = float(t.get("speed_cm_s", 0))
            dist_m = float(t.get("distance_m", math.hypot(x_mm, y_mm) / 1000.0))
            room_x, room_y = self.to_room_coordinates(x_mm, y_mm)

            mapped_targets.append({
                "slot": t.get("slot", len(mapped_targets) + 1),
                "sensor_x_m": round(x_mm / 1000.0, 3),
                "sensor_y_m": round(y_mm / 1000.0, 3),
                "room_x_m": room_x,
                "room_y_m": room_y,
                "distance_m": round(dist_m, 3),
                "speed_m_s": round(speed / 100.0, 2),
                "resolution_mm": t.get("resolution_mm", 750),
            })

        return {
            "sensor": self.sensor_id,
            "kind": self.kind,
            "host_ns": timestamp_ns,
            "presence": len(mapped_targets) > 0,
            "target_count": len(mapped_targets),
            "targets": mapped_targets,
            "max_speed_m_s": max((abs(t["speed_m_s"]) for t in mapped_targets), default=0.0),
            "closest_distance_m": min((t["distance_m"] for t in mapped_targets), default=0.0),
            "simulated": raw_payload.get("simulated", False),
        }


class SimulatedMultiTargetRadarAdapter(MultiTargetRadarAdapter):
    """SIMULATED multi-target radar producing trajectory updates for up to 3 occupants."""

    def __init__(self, sensor_id: str = "radar_mt1", rate_hz: float = 10.0):
        super().__init__(sensor_id=sensor_id, rate_hz=rate_hz)
        self.rng = np.random.default_rng(101)

    def generate_frame(self, timestamp_ns: int, targets: Optional[List[Dict[str, float]]] = None) -> Dict[str, Any]:
        raw_targets = []
        if targets:
            for i, t in enumerate(targets[:self.max_targets]):
                x_mm = t.get("x_mm", (i - 1) * 800) + float(self.rng.normal(0, 15))
                y_mm = t.get("y_mm", 2200) + float(self.rng.normal(0, 20))
                speed = t.get("speed_cm_s", 0.0) + float(self.rng.normal(0, 3))
                raw_targets.append({
                    "slot": i + 1,
                    "x_mm": round(x_mm),
                    "y_mm": round(y_mm),
                    "speed_cm_s": round(speed),
                    "resolution_mm": 750,
                    "distance_m": math.hypot(x_mm, y_mm) / 1000.0,
                })
        payload = {"targets": raw_targets, "simulated": True}
        return self.process_frame(payload, timestamp_ns)


# ==============================================================================
# Depth Sensor Adapter (Time-of-Flight Array)
# ==============================================================================

class DepthSensorAdapter(BaseSensorAdapter):
    """Adapter for multi-zone Time-of-Flight depth sensors (e.g. 8x8 VL53L5CX)."""

    def __init__(self, sensor_id: str = "depth1", zones_x: int = 8, zones_y: int = 8, rate_hz: float = 15.0):
        super().__init__(
            sensor_id=sensor_id,
            kind="depth_tof_array",
            rate_hz=rate_hz,
            capabilities=["silhouette_segmentation", "height_profiling", "background_subtraction"],
        )
        self.zones_x = zones_x
        self.zones_y = zones_y
        self.ceiling_height_m = 2.8
        self.background_depth_mm: Optional[np.ndarray] = None

    def adapt_environment(self, room_config: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        info = super().adapt_environment(room_config, baseline)
        if "height_m" in room_config:
            self.ceiling_height_m = float(room_config["height_m"])
        if baseline and "background_depth_mm" in baseline:
            self.background_depth_mm = np.asarray(baseline["background_depth_mm"], dtype=float).reshape(
                (self.zones_y, self.zones_x)
            )
        else:
            self.background_depth_mm = np.full((self.zones_y, self.zones_x), self.ceiling_height_m * 1000.0)
        return info

    def process_frame(self, raw_payload: Any, timestamp_ns: int) -> Dict[str, Any]:
        self.frames_processed += 1
        self.last_timestamp_ns = timestamp_ns
        dist = np.asarray(
            raw_payload.get("distance_mm", np.full((self.zones_y, self.zones_x), self.ceiling_height_m * 1000.0)),
            dtype=float,
        )
        if dist.shape != (self.zones_y, self.zones_x):
            dist = dist.reshape((self.zones_y, self.zones_x))

        if self.background_depth_mm is None:
            self.background_depth_mm = np.full((self.zones_y, self.zones_x), self.ceiling_height_m * 1000.0)

        # Depth step: foreground objects appear closer (smaller distance) than background floor/desk
        depth_diff = self.background_depth_mm - dist
        occupant_mask = depth_diff >= 400.0  # At least 40 cm above floor
        num_occupied_zones = int(np.sum(occupant_mask))
        min_depth_mm = float(np.min(dist))
        max_height_above_floor_m = float(np.max(depth_diff) / 1000.0) if num_occupied_zones > 0 else 0.0

        return {
            "sensor": self.sensor_id,
            "kind": self.kind,
            "host_ns": timestamp_ns,
            "zones_x": self.zones_x,
            "zones_y": self.zones_y,
            "min_distance_mm": round(min_depth_mm, 1),
            "max_height_m": round(max_height_above_floor_m, 2),
            "occupied_zones": num_occupied_zones,
            "presence_detected": num_occupied_zones >= 3,
            "simulated": raw_payload.get("simulated", False),
        }


class SimulatedDepthSensorAdapter(DepthSensorAdapter):
    """SIMULATED Time-of-Flight depth sensor generating distance profiles for standing/walking occupants."""

    def __init__(self, sensor_id: str = "depth1", zones_x: int = 8, zones_y: int = 8, rate_hz: float = 15.0):
        super().__init__(sensor_id=sensor_id, zones_x=zones_x, zones_y=zones_y, rate_hz=rate_hz)
        self.rng = np.random.default_rng(202)

    def generate_frame(self, timestamp_ns: int, occupants: Optional[List[Dict[str, float]]] = None) -> Dict[str, Any]:
        floor_dist = self.ceiling_height_m * 1000.0
        grid = np.full((self.zones_y, self.zones_x), floor_dist, dtype=float)
        grid += self.rng.normal(0, 15.0, (self.zones_y, self.zones_x))

        if occupants:
            for occ in occupants:
                ox = occ.get("norm_x", 0.5) * (self.zones_x - 1)
                oy = occ.get("norm_y", 0.5) * (self.zones_y - 1)
                height_mm = occ.get("height_mm", 1750.0)  # Human height
                for r in range(self.zones_y):
                    for c in range(self.zones_x):
                        dist_sq = (r - oy) ** 2 + (c - ox) ** 2
                        if dist_sq < 2.0:
                            grid[r, c] = min(grid[r, c], floor_dist - height_mm * math.exp(-dist_sq / 1.5))

        payload = {"distance_mm": grid.round(1).tolist(), "simulated": True}
        return self.process_frame(payload, timestamp_ns)


# ==============================================================================
# Cross-Environment Adaptation Framework
# ==============================================================================

class CrossEnvironmentManager:
    """Manages multi-modal sensor adaptation across varying room dimensions and sensor placements."""

    def __init__(self, room_config: Optional[Dict[str, Any]] = None):
        self.room = room_config or {
            "width_m": 4.5,
            "depth_m": 4.0,
            "height_m": 2.8,
            "status": "DEFAULT",
            "sensors": {
                "radar1": {"x_m": 0.5, "y_m": 0.5, "heading_deg": 45.0, "type": "LD2410C"},
                "radar2": {"x_m": 4.0, "y_m": 3.5, "heading_deg": 225.0, "type": "LD2410C"},
                "thermal1": {"x_m": 2.25, "y_m": 2.0, "heading_deg": 0.0, "type": "AMG8833"},
                "radar_mt1": {"x_m": 2.25, "y_m": 0.2, "heading_deg": 90.0, "type": "LD2450"},
                "depth1": {"x_m": 2.25, "y_m": 2.0, "heading_deg": 0.0, "type": "VL53L5CX"},
            },
        }
        self.adapters: Dict[str, BaseSensorAdapter] = {
            "thermal1": SimulatedThermalAdapter("thermal1"),
            "radar_mt1": SimulatedMultiTargetRadarAdapter("radar_mt1"),
            "depth1": SimulatedDepthSensorAdapter("depth1"),
        }
        self.recalibrate_all()

    def update_room(self, new_room: Dict[str, Any]) -> Dict[str, Any]:
        """Updates room parameters and propagates adaptation to all registered sensor adapters."""
        self.room.update(new_room)
        return self.recalibrate_all()

    def recalibrate_all(self) -> Dict[str, Any]:
        results = {}
        for sid, adapter in self.adapters.items():
            results[sid] = adapter.adapt_environment(self.room)
        return {
            "room_width_m": self.room["width_m"],
            "room_depth_m": self.room["depth_m"],
            "adapted_sensors": results,
            "status": "CALIBRATED",
        }

    def generate_simulated_frame(self, timestamp_ns: Optional[int] = None,
                                 occupants: Optional[List[Dict[str, float]]] = None) -> Dict[str, Any]:
        """Generates synchronized multi-modal simulated telemetry for thermal, multi-target radar, and depth."""
        t_ns = timestamp_ns if timestamp_ns is not None else time.monotonic_ns()
        frames = {}
        for sid, adapter in self.adapters.items():
            if isinstance(adapter, SimulatedThermalAdapter):
                thermal_targets = [{"norm_x": o.get("x_m", 2.0) / self.room["width_m"],
                                    "norm_y": o.get("y_m", 2.0) / self.room["depth_m"],
                                    "temp_c": 34.0} for o in (occupants or [])]
                frames[sid] = adapter.generate_frame(t_ns, thermal_targets)
            elif isinstance(adapter, SimulatedMultiTargetRadarAdapter):
                mt_targets = [{"x_mm": (o.get("x_m", 2.0) - self.room["width_m"] / 2.0) * 1000.0,
                               "y_mm": o.get("y_m", 2.0) * 1000.0,
                               "speed_cm_s": o.get("speed_m_s", 0.0) * 100.0} for o in (occupants or [])]
                frames[sid] = adapter.generate_frame(t_ns, mt_targets)
            elif isinstance(adapter, SimulatedDepthSensorAdapter):
                depth_targets = [{"norm_x": o.get("x_m", 2.0) / self.room["width_m"],
                                  "norm_y": o.get("y_m", 2.0) / self.room["depth_m"],
                                  "height_mm": 1750.0} for o in (occupants or [])]
                frames[sid] = adapter.generate_frame(t_ns, depth_targets)
        return {
            "host_ns": t_ns,
            "room_dimensions": [
                self.room.get("width_m", 4.0),
                self.room.get("depth_m", 3.2),
                self.room.get("height_m", 2.8),
            ],
            "occupant_count": len(occupants or []),
            "sensors": frames,
            "simulated": True,
        }
