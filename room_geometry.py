#!/usr/bin/env python3
"""phantom-hardware NEW-E: room geometry + zone intelligence.

Physical prior: a person perturbs the links whose Fresnel paths pass through
the body. With node coordinates and declared zones, each link's TX-RX segment
can be intersected with zones, giving a zone x link incidence matrix. Zone
intelligence then aggregates per-link response through that matrix instead of
learning geometry from scratch (2-5 trials/class will not teach geometry).

Scope: geometry config, validation, zone membership, incidence, zone-response
aggregation. Zone CLASSIFICATION training/eval is bound to the Phase-10
protocol (docs/MULTILINK_MODELS.md); nothing here claims accuracy.
"""
import json
from dataclasses import dataclass, field

import numpy as np

SCHEMA = "phantom-room-geometry-v1"


@dataclass
class Zone:
    name: str
    polygon: list  # [(x, y), ...] closed implicitly, meters, room frame


@dataclass
class RoomGeometry:
    width_m: float
    length_m: float
    node_xy: dict = field(default_factory=dict)   # node_id -> (x, y)
    zones: list = field(default_factory=list)      # [Zone]

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        assert d.get("schema") == SCHEMA, d.get("schema")
        room = cls(width_m=float(d["width_m"]), length_m=float(d["length_m"]),
                   node_xy={int(k): tuple(map(float, v))
                            for k, v in d["node_xy"].items()},
                   zones=[Zone(z["name"], [tuple(map(float, p))
                                           for p in z["polygon"]])
                          for z in d.get("zones", [])])
        room.validate()
        return room

    def save(self, path):
        json.dump({"schema": SCHEMA, "width_m": self.width_m,
                   "length_m": self.length_m,
                   "node_xy": {str(k): list(v) for k, v in self.node_xy.items()},
                   "zones": [{"name": z.name, "polygon": [list(p)
                                                          for p in z.polygon]}
                             for z in self.zones]},
                  open(path, "w"), indent=1)

    def validate(self):
        for nid, (x, y) in self.node_xy.items():
            if not (0 <= x <= self.width_m and 0 <= y <= self.length_m):
                raise ValueError(f"node {nid} at {(x, y)} outside room "
                                 f"{self.width_m}x{self.length_m}")
        for z in self.zones:
            if len(z.polygon) < 3:
                raise ValueError(f"zone {z.name}: need >=3 polygon points")

    # ---- geometry primitives
    @staticmethod
    def point_in_polygon(x, y, polygon):
        """Ray casting; boundary counts as inside."""
        inside = False
        n = len(polygon)
        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]
            if (y1 > y) != (y2 > y):
                xin = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x <= xin:
                    inside = not inside
        return inside

    def zone_of(self, x, y):
        """First zone containing the point, else None."""
        for z in self.zones:
            if self.point_in_polygon(x, y, z.polygon):
                return z.name
        return None

    def link_incidence(self, links):
        """links: [(tx_id, rx_id)] -> (n_zones, n_links) 0/1 matrix.
        A link is incident to a zone if its TX-RX segment enters the zone
        polygon (sampled at 16 points - straight segments, convex-ish zones;
        sufficient for the zone prior, not a survey tool)."""
        M = np.zeros((len(self.zones), len(links)))
        for j, (tx, rx) in enumerate(links):
            p0 = np.asarray(self.node_xy[tx], dtype=float)
            p1 = np.asarray(self.node_xy[rx], dtype=float)
            for t in np.linspace(0, 1, 16):
                x, y = p0 + t * (p1 - p0)
                for i, z in enumerate(self.zones):
                    if self.point_in_polygon(x, y, z.polygon):
                        M[i, j] = 1.0
                        break
        return M

    def zone_response(self, links, link_activity):
        """Aggregate per-link response (len L, e.g. energy of the link's
        feature vector on the current window) into per-zone response:
        mean response of links incident to the zone (0 if no incident link).
        -> (n_zones,) plus counts of incident links per zone."""
        M = self.link_incidence(links)
        a = np.asarray(link_activity, dtype=float).ravel()
        assert a.shape[0] == len(links)
        denom = M.sum(axis=1)
        resp = (M * a[None, :]).sum(axis=1)
        resp = np.where(denom > 0, resp / np.maximum(denom, 1), 0.0)
        return resp, denom.astype(int)
