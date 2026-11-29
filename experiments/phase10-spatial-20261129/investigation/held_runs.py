"""Longest time a still person's radar range stayed a gate (>= 75 cm) or more from its median (run from the repo root)."""
import numpy as np
import phantom_five_prelim as P7

trials, _ = P7.catalog("recordings/phase7/P7-S01")
T = {t["recording_id"]: t for t in trials}
for rid in ("B01-02-STATIONARY-A01", "B02-02-STATIONARY-A01", "B03-02-STATIONARY-A02"):
    t = T[rid]
    for r in ("radar1", "radar2"):
        v = [(p["host_ns"], p["values"]) for p in t["points"][r]
             if p.get("values") and t["start_ns"]+2e9 <= p["host_ns"] <= t["end_ns"]-2e9]
        ts = np.array([a for a, _ in v])/1e9
        for name, key in (("stationary", "stationary_distance_cm"), ("detection", "detection_distance_cm")):
            a = np.array([x[key] for _, x in v], float)
            med = np.median(a)
            out = np.abs(a-med) >= 75
            best, start = 0., None
            for i, o in enumerate(out):
                if o and start is None:
                    start = i
                if (not o or i == len(out)-1) and start is not None:
                    end = i if o else i-1
                    best = max(best, ts[end]-ts[start]+.1)
                    start = None
            print(f"{rid} {r} {name}: median {med:.0f} cm, {out.mean():.3f} of frames a gate or more away, "
                  f"longest such run {best:.1f} s")
