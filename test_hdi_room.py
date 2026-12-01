#!/usr/bin/env python3
"""HDI room config tests."""
import pytest

from hdi_plan import ZONES
from hdi_room import HDIRoom, classroom_default


def test_default_classroom_shape():
    room = classroom_default()
    assert room.zone_names() == list(ZONES)
    kinds = [s["kind"] for s in room.sensors]
    assert kinds.count("esp32") == 4 and kinds.count("radar") == 2
    roles = {s["sensor_id"]: s["role"] for s in room.sensors}
    assert roles["N1"] == "tx" and roles["N4"] == "rx"
    room.validate()


def test_sensor_and_zone_validation():
    room = HDIRoom(6, 8)
    room.add_sensor("N1", "esp32", 1, 1, role="tx")
    with pytest.raises(ValueError):
        room.add_sensor("N1", "esp32", 2, 2, role="rx")       # duplicate
    with pytest.raises(ValueError):
        room.add_sensor("N5", "esp32", 99, 1, role="rx")      # out of bounds
    with pytest.raises(ValueError):
        room.add_sensor("N6", "esp32", 1, 2, role="bogus")    # bad role
    with pytest.raises(ValueError):
        room.add_zone("z", [(0, 0), (1, 1)])                  # <3 points


def test_save_load_roundtrip_and_geometry_conversion(tmp_path):
    room = classroom_default()
    path = str(tmp_path / "room.json")
    room.save(path)
    loaded = HDIRoom.load(path)
    assert loaded.zone_names() == room.zone_names()
    geom, id_map = loaded.to_room_geometry()
    assert len(geom.node_xy) == 4            # ESP32 only, radars excluded
    assert set(id_map) == {"N1", "N2", "N3", "N4"}
    assert sorted(id_map.values()) == [1, 2, 3, 4]


def test_zone_coverage_reports_blind_spots():
    room = classroom_default()
    # all RX links from the single TX (topology T1)
    cov = room.zone_coverage([("N1", "N2"), ("N1", "N3"), ("N1", "N4")])
    assert set(cov) == set(ZONES)
    assert all(isinstance(v, int) for v in cov.values())
    # a link that never crosses a zone leaves it blind (honest feedback)
    tiny = HDIRoom(4, 4)
    tiny.add_sensor("N1", "esp32", 0, 0, role="tx")
    tiny.add_sensor("N2", "esp32", 4, 0, role="rx")
    tiny.add_zone("far_corner", [(3, 3), (4, 3), (4, 4), (3, 4)])
    assert tiny.zone_coverage([("N1", "N2")])["far_corner"] == 0
