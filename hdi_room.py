#!/usr/bin/env python3
"""phantom-hardware HDI Phase 4: room configuration for the classroom.

Superset of room_geometry for the four-ESP32 + two-radar classroom: named
sensors with kind/role/position/orientation, the five mission zones
(Desk 1/2/3, Walking aisle, Entrance/exit), extendable zone definitions, and
a converter into RoomGeometry so the existing zone-incidence math (NEW-E)
applies unchanged. Localization stays ZONE-LEVEL: no coordinate trajectories
are produced or claimed anywhere in the HDI stack.
"""
import json

from hdi_plan import ZONES, ZONE_LABELS
from room_geometry import RoomGeometry, Zone

SCHEMA = "phantom-hdi-room-v1"

SENSOR_KINDS = ("esp32", "radar")
ESP32_ROLES = ("tx", "rx")


def rect(x0, y0, w, l):
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + l), (x0, y0 + l)]


class HDIRoom:
    def __init__(self, width_m, length_m, sensors=None, zones=None):
        self.width_m = float(width_m)
        self.length_m = float(length_m)
        self.sensors = list(sensors or [])     # dicts, see add_sensor
        self.zones = list(zones or [])         # Zone

    # ------------------------------------------------------------ sensors
    def add_sensor(self, sensor_id, kind, x, y, z=1.0, facing_deg=0.0,
                   role=None):
        if kind not in SENSOR_KINDS:
            raise ValueError(f"kind must be one of {SENSOR_KINDS}")
        if kind == "esp32":
            if role not in ESP32_ROLES:
                raise ValueError(f"esp32 role must be one of {ESP32_ROLES}")
        elif role is None:
            role = "presence"
        if any(s["sensor_id"] == sensor_id for s in self.sensors):
            raise ValueError(f"duplicate sensor {sensor_id}")
        if not (0 <= x <= self.width_m and 0 <= y <= self.length_m):
            raise ValueError(f"{sensor_id} outside room bounds")
        self.sensors.append({"sensor_id": sensor_id, "kind": kind,
                             "role": role, "x": float(x), "y": float(y),
                             "z": float(z), "facing_deg": float(facing_deg)})
        return self

    # ------------------------------------------------------------ zones
    def add_zone(self, name, polygon, label=None):
        if any(z.name == name for z in self.zones):
            raise ValueError(f"duplicate zone {name}")
        if len(polygon) < 3:
            raise ValueError("zone polygon needs >=3 points")
        self.zones.append(Zone(name, [tuple(map(float, p)) for p in polygon]))
        if label:
            ZONE_LABELS.setdefault(name, label)
        return self

    def zone_names(self):
        return [z.name for z in self.zones]

    # ------------------------------------------------------------ conversion
    def to_room_geometry(self):
        """RoomGeometry for the CSI zone prior: ESP32 nodes only (radars do
        not form CSI links). Returns (geometry, id_map) with deterministic
        int ids in sorted sensor order."""
        esp = sorted((s for s in self.sensors if s["kind"] == "esp32"),
                     key=lambda s: s["sensor_id"])
        id_map = {s["sensor_id"]: i + 1 for i, s in enumerate(esp)}
        geom = RoomGeometry(width_m=self.width_m, length_m=self.length_m,
                            node_xy={id_map[s["sensor_id"]]: (s["x"], s["y"])
                                     for s in esp},
                            zones=list(self.zones))
        geom.validate()
        return geom, id_map

    def zone_coverage(self, links_by_name):
        """Which zones are observable: links as named (tx_id, rx_id) pairs.
        Returns {zone: n_incident_links}; zero means no ESP32 link crosses
        the zone and zone-level sensing there is geometry-blind (honest
        placement feedback for the setup wizard)."""
        geom, id_map = self.to_room_geometry()
        links = [(id_map[tx], id_map[rx]) for tx, rx in links_by_name]
        M = geom.link_incidence(links)
        return {z.name: int(M[i].sum()) for i, z in enumerate(self.zones)}

    def validate(self):
        if not (1 <= self.width_m <= 60 and 1 <= self.length_m <= 60):
            raise ValueError("room dimensions out of plausible range")
        ids = [s["sensor_id"] for s in self.sensors]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate sensor id")
        for z in self.zones:
            for x, y in z.polygon:
                if not (0 <= x <= self.width_m and 0 <= y <= self.length_m):
                    raise ValueError(f"zone {z.name} point outside room")
        return True

    # ------------------------------------------------------------ io
    def save(self, path):
        self.validate()
        json.dump({"schema": SCHEMA, "width_m": self.width_m,
                   "length_m": self.length_m, "sensors": self.sensors,
                   "zones": [{"name": z.name,
                              "label": ZONE_LABELS.get(z.name, z.name),
                              "polygon": [list(p) for p in z.polygon]}
                             for z in self.zones]},
                  open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        if d.get("schema") != SCHEMA:
            raise ValueError(f"unsupported room schema {d.get('schema')}")
        room = cls(d["width_m"], d["length_m"], sensors=d.get("sensors", []),
                   zones=[Zone(z["name"], [tuple(p) for p in z["polygon"]])
                          for z in d.get("zones", [])])
        room.validate()
        return room


def classroom_default(width_m=8.0, length_m=10.0):
    """The mission classroom: 4 ESP32 (1 TX + 3 RX, topology T1) at the room
    corners, 2 radars mid-wall, five zones. Coordinates are sensible defaults
    the setup wizard edits to the measured room; nothing here is a survey."""
    room = HDIRoom(width_m, length_m)
    w, l = room.width_m, room.length_m
    room.add_sensor("N1", "esp32", 0.3, 0.3, z=1.2, facing_deg=45, role="tx")
    room.add_sensor("N2", "esp32", w - 0.3, 0.3, z=1.2, facing_deg=135, role="rx")
    room.add_sensor("N3", "esp32", w - 0.3, l - 0.3, z=1.2, facing_deg=225, role="rx")
    room.add_sensor("N4", "esp32", 0.3, l - 0.3, z=1.2, facing_deg=315, role="rx")
    room.add_sensor("RADAR-1", "radar", w / 2, 0.2, z=1.5, facing_deg=90)
    room.add_sensor("RADAR-2", "radar", w / 2, l - 0.2, z=1.5, facing_deg=270)
    room.add_zone("desk_1", rect(0.8 * w / 3, 0.15 * l, 0.6 * w / 3, 0.25 * l),
                  label="Desk 1")
    room.add_zone("desk_2", rect(0.8 * w / 3, 0.45 * l, 0.6 * w / 3, 0.25 * l),
                  label="Desk 2")
    room.add_zone("desk_3", rect(0.8 * w / 3, 0.75 * l, 0.6 * w / 3, 0.2 * l),
                  label="Desk 3")
    room.add_zone("walking_aisle", rect(1.7 * w / 3, 0.05 * l, 0.9 * w / 3, 0.9 * l),
                  label="Walking aisle")
    room.add_zone("entrance_exit", rect(0, 0, 0.5 * w / 3, 0.2 * l),
                  label="Entrance / exit")
    return room
