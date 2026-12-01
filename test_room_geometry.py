#!/usr/bin/env python3
"""NEW-E tests. SIMULATED geometry only."""
import numpy as np

from room_geometry import RoomGeometry, Zone


def _room(tmp_path):
    g = RoomGeometry(width_m=6.0, length_m=8.0,
                     node_xy={1: (0.0, 0.5), 2: (6.0, 0.5),
                              3: (0.0, 7.5), 4: (6.0, 7.5)},
                     zones=[Zone("desk", [(0, 0), (3, 0), (3, 4), (0, 4)]),
                            Zone("bed", [(3, 4), (6, 4), (6, 8), (3, 8)])])
    p = tmp_path / "room.json"
    g.save(p)
    return RoomGeometry.load(p)


def test_roundtrip_and_validation(tmp_path):
    g = _room(tmp_path)
    assert g.width_m == 6.0 and len(g.zones) == 2
    assert g.node_xy[4] == (6.0, 7.5)


def test_node_outside_room_rejected(tmp_path):
    g = RoomGeometry(width_m=6.0, length_m=8.0, node_xy={1: (7.0, 0.0)})
    p = tmp_path / "bad.json"
    g.save(p)
    try:
        RoomGeometry.load(p)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_zone_of():
    g = RoomGeometry(width_m=6.0, length_m=8.0, node_xy={},
                     zones=[Zone("desk", [(0, 0), (3, 0), (3, 4), (0, 4)]),
                            Zone("bed", [(3, 4), (6, 4), (6, 8), (3, 8)])])
    assert g.zone_of(1.0, 2.0) == "desk"
    assert g.zone_of(5.0, 6.0) == "bed"
    assert g.zone_of(5.0, 2.0) is None


def test_link_incidence_and_zone_response(tmp_path):
    g = _room(tmp_path)
    links = [(1, 2), (3, 4), (1, 4)]  # N1->N2 along desk edge, N3->N4 along
    # bed edge, N1->N4 diagonal crossing both
    M = g.link_incidence(links)
    assert M.shape == (2, 3)
    assert M[0, 0] == 1 and M[1, 0] == 0     # (1,2) in desk only
    assert M[0, 1] == 0 and M[1, 1] == 1     # (3,4) in bed only
    assert M[0, 2] == 1 and M[1, 2] == 1     # diagonal crosses both
    resp, counts = g.zone_response(links, np.array([1.0, 0.0, 1.0]))
    assert resp[0] == 1.0 and resp[1] == 0.5  # desk: (1+1)/2, bed: (0+1)/2
    assert list(counts) == [2, 2]
