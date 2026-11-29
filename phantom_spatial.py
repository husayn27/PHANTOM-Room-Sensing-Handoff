"""Phase 9 spatial room model: estimated radar coverage, blind spots and coarse zones. ILLUSTRATIVE.

Geometry is configurable. The default follows the guided placement instructions (boards about 2-3 m apart,
radars on different sides of the occupied area, not facing each other); the true room was never measured.
Coverage uses the LD2410C datasheet envelope (0.75-6 m, +/-60 degrees) and ignores walls, furniture and
mounting height, so it is an estimate. The person estimate uses radar range only (no angle, 0.75 m gates):
it is a coarse zone, never a precise location, and never a person count.
"""
import copy
import math

import numpy as np

RANGE_M, FOV_DEG, GATE_M = (.75, 6.), 60., .75
CELL_M, MARGIN_M = .2, 1.
DEFAULT_ROOM = dict(
    status="ILLUSTRATIVE", basis="Guided placement instructions; dimensions and positions were not measured",
    width_m=4., depth_m=3.2, door=dict(wall="north", center_m=2.6, width_m=.9),
    sensors=dict(radar1=dict(x_m=.1, y_m=1.6, heading_deg=0., label="Radar 1 (TX board)"),
                 radar2=dict(x_m=2.4, y_m=.1, heading_deg=90., label="Radar 2 (RX board)")),
    zones=dict(columns=3, rows=2))
COLUMNS, ROWS = ("west", "centre", "east"), ("South", "North")


def validate(room):
    r = copy.deepcopy(room)
    w, d = float(r["width_m"]), float(r["depth_m"])
    if not (1 <= w <= 20 and 1 <= d <= 20):
        raise ValueError("Room width and depth must be 1-20 m")
    for sid in ("radar1", "radar2"):
        s = r["sensors"][sid]
        x, y, h = float(s["x_m"]), float(s["y_m"]), float(s["heading_deg"])
        if not (0 <= x <= w and 0 <= y <= d and -360 <= h <= 360):
            raise ValueError(f"{sid} must be inside the room with a heading in degrees")
        s.update(x_m=x, y_m=y, heading_deg=h % 360, label=str(s.get("label") or DEFAULT_ROOM["sensors"][sid]["label"])[:60])
    z = r.get("zones") or DEFAULT_ROOM["zones"]
    r["zones"] = dict(columns=int(z["columns"]), rows=int(z["rows"]))
    if not (1 <= r["zones"]["columns"] <= 6 and 1 <= r["zones"]["rows"] <= 6):
        raise ValueError("Zones must be 1-6 columns and 1-6 rows")
    door = r.get("door") or {}
    if door:
        if door.get("wall") not in ("north", "south", "east", "west"):
            raise ValueError("Door wall must be north, south, east or west")
        door["center_m"], door["width_m"] = float(door["center_m"]), float(door["width_m"])
        wall = w if door["wall"] in ("north", "south") else d
        if not (0 <= door["center_m"] <= wall and 0 < door["width_m"] <= wall):
            raise ValueError("Door must fit on its wall")
    r.update(width_m=w, depth_m=d, status="ILLUSTRATIVE" if room.get("status") == "ILLUSTRATIVE" else "CONFIGURED")
    return r


def in_view(px, py, s):
    dx, dy = px-s["x_m"], py-s["y_m"]
    r = np.hypot(dx, dy)
    bearing = (np.degrees(np.arctan2(dy, dx))-s["heading_deg"]+180) % 360-180
    return (r >= RANGE_M[0]) & (r <= RANGE_M[1]) & (np.abs(bearing) <= FOV_DEG), r


def zone_of(x, y, room):
    c, rws = room["zones"]["columns"], room["zones"]["rows"]
    i = np.clip((x/room["width_m"]*c).astype(int), 0, c-1)
    j = np.clip((y/room["depth_m"]*rws).astype(int), 0, rws-1)
    return j*c+i


def zone_names(room):
    c, rws = room["zones"]["columns"], room["zones"]["rows"]
    if c == 3 and rws == 2:
        return [f"{ROWS[j]}-{COLUMNS[i]}" for j in range(rws) for i in range(c)]
    return [f"Row {j+1}, column {i+1}" for j in range(rws) for i in range(c)]


class Room:
    def __init__(self, room=None):
        self.set(room or DEFAULT_ROOM)

    def set(self, room):
        self.room = validate(room)
        r = self.room
        xs = np.arange(-MARGIN_M+CELL_M/2, r["width_m"]+MARGIN_M, CELL_M)
        ys = np.arange(-MARGIN_M+CELL_M/2, r["depth_m"]+MARGIN_M, CELL_M)
        self.x, self.y = np.meshgrid(xs, ys)
        self.inside = (self.x >= 0) & (self.x <= r["width_m"]) & (self.y >= 0) & (self.y <= r["depth_m"])
        self.view, self.range = {}, {}
        for sid, s in r["sensors"].items():
            self.view[sid], self.range[sid] = in_view(self.x, self.y, s)
        self.count = sum(v.astype(int) for v in self.view.values())
        self.zone = zone_of(self.x, self.y, r)
        self.names = zone_names(r)
        self.revision = getattr(self, "revision", 0)+1
        self.cached = None

    def coverage(self):
        """Geometry and area statistics for drawing; cells are CELL_M squares. Cached until the layout changes."""
        if self.cached is None:
            self.cached = dict(self.compute(), revision=self.revision)
        return self.cached

    def compute(self):
        r, inside = self.room, self.inside
        area = inside.sum()
        both = (self.count == 2) & inside
        one = (self.count == 1) & inside
        blind = (self.count == 0) & inside
        outside = (self.count > 0) & ~inside
        per_zone = []
        for k, name in enumerate(self.names):
            z = inside & (self.zone == k)
            per_zone.append(dict(name=name, blind_fraction=round(float((blind & z).sum()/max(z.sum(), 1)), 2),
                                 both_fraction=round(float((both & z).sum()/max(z.sum(), 1)), 2)))
        cells = []
        for j in range(self.x.shape[0]):
            for i in range(self.x.shape[1]):
                if inside[j, i] or self.count[j, i]:
                    cells.append([round(float(self.x[j, i]-CELL_M/2), 2), round(float(self.y[j, i]-CELL_M/2), 2),
                                  int(self.count[j, i]), bool(inside[j, i])])
        return dict(room=r, cell_m=CELL_M, cells=cells, zones=self.names, per_zone=per_zone,
                    fractions=dict(both=round(float(both.sum()/area), 3), one=round(float(one.sum()/area), 3),
                                   blind=round(float(blind.sum()/area), 3)),
                    outside_covered_m2=round(float(outside.sum()*CELL_M**2), 1),
                    envelope=dict(range_m=list(RANGE_M), fov_deg=FOV_DEG, gate_m=GATE_M, source="LD2410C datasheet"),
                    status="ESTIMATED",
                    caveat="Estimated from the datasheet envelope and an illustrative layout; walls, furniture and "
                           "height are ignored, so real coverage differs")

    def arc(self, sid, distance):
        return self.view[sid] & (np.abs(self.range[sid]-distance) <= GATE_M/2)

    def estimate(self, radars):
        """Coarse zone from the radars currently holding a person. radars: sid -> dict(distance_m, engaged)."""
        used = {sid: d for sid, d in (radars or {}).items() if d and d.get("engaged") and sid in self.view}
        if not used:
            return None
        arcs = {sid: self.arc(sid, d["distance_m"]) for sid, d in used.items()}
        cand = np.logical_and.reduce(list(arcs.values()))
        basis = " and ".join(f"{'radar 1' if s == 'radar1' else 'radar 2'} range {d['distance_m']:.1f} m"
                             for s, d in sorted(used.items()))
        consistent = True
        if len(arcs) > 1 and not cand.any():
            cand, consistent = np.logical_or.reduce(list(arcs.values())), False
        inroom = cand & self.inside
        total = cand.sum()
        if not total:
            return dict(zone=None, probabilities={}, outside_fraction=None, basis=basis, consistent=consistent,
                        summary="Range readings fall outside the modelled coverage", status="ESTIMATED")
        outside = float((cand & ~self.inside).sum()/total)
        probs = {}
        if inroom.any():
            ks, n = np.unique(self.zone[inroom], return_counts=True)
            probs = {self.names[k]: round(float(c/inroom.sum()), 2) for k, c in zip(ks, n)}
        top = max(probs, key=probs.get) if probs else None
        if top is None:
            summary = "Return lies outside the modelled room (for example beyond the doorway)"
        elif probs[top] >= .6:
            summary = f"Most likely {top}"
        else:
            two = sorted(probs, key=probs.get, reverse=True)[:2]
            summary = "Between " + " and ".join(two)
        if not consistent:
            summary += "; the two radar ranges do not intersect, so they may see different things"
        cells = [[round(float(self.x[j, i]-CELL_M/2), 2), round(float(self.y[j, i]-CELL_M/2), 2)]
                 for j, i in zip(*np.nonzero(cand))]
        return dict(zone=top if top and probs[top] >= .6 else None, probabilities=probs, outside_fraction=round(outside, 2),
                    basis=basis, consistent=consistent, summary=summary, cells=cells, status="ESTIMATED",
                    caveat="Range-only coarse zone with 0.75 m gates on an illustrative layout; not a precise location "
                           "and not a person count")


def bearing_text(heading):
    names = ("east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east")
    return names[int(((heading % 360)+22.5)//45) % 8]


def describe(room):
    out = []
    for sid, s in room["sensors"].items():
        out.append(f"{s['label']} at ({s['x_m']:.1f}, {s['y_m']:.1f}) m facing {bearing_text(s['heading_deg'])}")
    d = room.get("door")
    if d:
        out.append(f"Door on the {d['wall']} wall, centred {d['center_m']:.1f} m along it")
    return out


def distance_between(room):
    a, b = room["sensors"]["radar1"], room["sensors"]["radar2"]
    return math.hypot(a["x_m"]-b["x_m"], a["y_m"]-b["y_m"])
