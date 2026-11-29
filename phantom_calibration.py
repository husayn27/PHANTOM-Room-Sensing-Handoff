"""Phase 9 guided self-calibration: versioned empty-room baselines captured only under confirmed conditions.

A baseline records the reference orientation (gravity), light level, Wi-Fi CSI profile and each radar's
motionless empty-room returns (boundary bands). Version 0 comes from the phase 8 training data. A new version
is accepted only when the operator confirms the room is empty and the sensors are in their final positions,
and the automatic checks pass (no radar motion, all streams present, board steady). Calibration never
retrains the occupancy models; it updates the references used for anomaly checks, the optional boundary rule
and the supervisor's reliability assessment.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from phantom_anomaly import angle, csi_profile
from phantom_five import RATES
from phantom_recording import encode, write_new
from phantom_temporal import NS, TRACKER, EventLog

SCHEMA = "phantom-calibration-v1"
CALIBRATION = dict(capture_s=30., min_capture_s=20., countdown_s=15., coverage=.8, csi_coverage=.5,
                   motion_on=TRACKER["motion_on"], hold_energy=TRACKER["hold_energy"], band_fraction=.03,
                   band_margin_m=.1, vibration_std=.08, steady_deg=1., vacant_fraction=.9, held_fraction=.5)


def boundary_bands(points, cfg=CALIBRATION):
    """Distance bands where a radar holds a motionless return in an empty room (at least 3% of frames)."""
    v = [p["values"] for p in points if p.get("values")]
    if not v:
        return [], 0.
    still = [x["detection_distance_cm"]/100 for x in v
             if x["moving_energy"] == 0 and x["stationary_energy"] >= cfg["hold_energy"]]
    fraction = len(still)/len(v)
    if fraction < cfg["band_fraction"]:
        return [], fraction
    d = np.sort(np.array(still))
    bands, lo, prev = [], d[0], d[0]
    for x in d[1:]:
        if x-prev > .3:
            bands.append([lo, prev])
            lo = x
        prev = x
    bands.append([lo, prev])
    m = cfg["band_margin_m"]
    return [[round(float(a-m), 2), round(float(b+m), 2)] for a, b in bands], fraction


def profile(points, start, end):
    """Reference values from receipt buffers inside [start, end]."""
    w = {s: [p for p in points.get(s, []) if start <= p["host_ns"] <= end and p.get("values") is not None] for s in RATES}
    accel = np.array([p["values"]["xyz_m_s2"] for p in w["accelerometer1"]], float).reshape(-1, 3)
    light = [p["values"]["adc_raw"] for p in w["light1"]]
    radar = {}
    for r in ("radar1", "radar2"):
        bands, fraction = boundary_bands(w[r])
        se = [p["values"]["stationary_energy"] for p in w[r]]
        radar[r] = dict(boundary_bands=bands, still_return_fraction=round(fraction, 3),
                        stationary_energy_median=float(np.median(se)) if se else None, frames=len(se))
    return dict(gravity_m_s2=accel.mean(0).tolist() if len(accel) else None,
                light_adc=float(np.median(light)) if light else None,
                csi=csi_profile(w["csi1"]), radar=radar)


def training_baseline(deployment, static_trials):
    """Version 0 from the phase 8 deployment reference and the static training trials (all labels for CSI,
    empty-room trials for the radar boundary bands)."""
    empties = [t for t in static_trials if t["label"] == "EMPTY"]
    csi = csi_profile([p for t in static_trials for p in t["points"]["csi1"]])
    radar = {}
    for r in ("radar1", "radar2"):
        bands, fraction = boundary_bands([p for t in empties for p in t["points"][r]])
        radar[r] = dict(boundary_bands=bands, still_return_fraction=round(fraction, 3), frames=None,
                        stationary_energy_median=None)
    ref = deployment["reference"]
    out = dict(schema=SCHEMA, id="cal-0000", version=0, source=dict(kind="training",
               detail="Phase 8 deployment reference and the static phase 7 training trials"),
               created=None, conditions=dict(room_empty_confirmed=True, placement_final_confirmed=True,
                                             basis="Guided recording protocol"),
               gravity_m_s2=ref["gravity_m_s2"], light_adc=ref["light_adc"], csi=csi, radar=radar, checks=[],
               training_tilt_deg=0., phase8_vacant_fraction=None, accepted=True,
               trials=[t["recording_id"] for t in static_trials])
    return dict(out, sha256=digest(out))


def digest(baseline):
    return hashlib.sha256(encode({k: v for k, v in baseline.items() if k != "sha256"}).encode()).hexdigest()


def checks(points, start, end, decisions=(), cfg=CALIBRATION):
    """Automatic checks on a capture. Returns (passed, [check]) where every check explains itself."""
    out = []

    def check(name, passed, detail, blocking=True):
        out.append(dict(name=name, passed=bool(passed), detail=detail, blocking=blocking))
    span = (end-start)/NS
    check("Duration", span >= cfg["min_capture_s"], f"{span:.0f} s captured (at least {cfg['min_capture_s']:.0f} s)")
    for sid, rate in RATES.items():
        n = sum(1 for p in points.get(sid, []) if start <= p["host_ns"] <= end and p.get("values") is not None)
        need = cfg["csi_coverage"] if sid == "csi1" else cfg["coverage"]
        cov = n/max(span*rate, 1e-9)
        check(f"{sid} present", cov >= need, f"{n} samples, {min(cov, 1):.0%} of expected (need {need:.0%})")
    moving = 0
    for r in ("radar1", "radar2"):
        pts = [p for p in points.get(r, []) if start <= p["host_ns"] <= end and p.get("values")]
        t = np.array([p["host_ns"] for p in pts])
        me = np.array([p["values"]["moving_energy"] for p in pts], float)
        for k in range(len(pts)):
            sel = (t > t[k]-NS) & (t <= t[k])
            moving = max(moving, float(me[sel].mean()))
    check("No radar motion", moving < cfg["motion_on"],
          f"peak 1 s moving energy {moving:.0f} (must stay below {cfg['motion_on']:.0f}); motion means the room "
          "may not be empty")
    for r in ("radar1", "radar2"):
        se = [p["values"]["stationary_energy"] for p in points.get(r, []) if start <= p["host_ns"] <= end and p.get("values")]
        held = sum(v >= cfg["hold_energy"] for v in se)/max(len(se), 1)
        check(f"No sustained {r} target", held < cfg["held_fraction"],
              f"strong stationary return in {held:.0%} of frames (must stay below {cfg['held_fraction']:.0%}); a "
              "person sitting still holds it nearly all the time")
    accel = np.array([p["values"]["xyz_m_s2"] for p in points.get("accelerometer1", [])
                      if start <= p["host_ns"] <= end and p.get("values")], float).reshape(-1, 3)
    if len(accel) >= 20:
        mag = np.linalg.norm(accel, axis=1)
        k = len(accel)//4
        drift = angle(accel[:k].mean(0), accel[-k:].mean(0))
        check("Board steady", mag.std() < cfg["vibration_std"] and drift < cfg["steady_deg"],
              f"vibration std {mag.std():.3f} m/s2, orientation drift {drift:.2f} degrees during capture")
    else:
        check("Board steady", False, "Not enough accelerometer samples")
    if decisions:
        vac = sum(d == "VACANT" for d in decisions)/len(decisions)
        check("Phase 8 sees an empty room", vac >= cfg["vacant_fraction"],
              f"Phase 8 decision VACANT for {vac:.0%} of the capture. If low, the models do not recognise an "
              "empty room at this placement: they need retraining here", blocking=False)
    return all(c["passed"] for c in out if c["blocking"]), out


class Store:
    """Versioned baselines. With a folder, accepted baselines are written as new files and every action is
    recorded in a hash-chained log; nothing is overwritten."""

    def __init__(self, training, folder=None):
        self.training, self.folder = training, Path(folder) if folder else None
        self.baselines = [training]
        self.log = EventLog(self.folder/"calibration-log.jsonl" if self.folder else None, keep=100)
        if self.folder and self.folder.exists():
            for f in sorted(self.folder.glob("baseline-*.json")):
                b = json.loads(f.read_text())
                if b.get("schema") != SCHEMA or digest(b) != b["sha256"]:
                    raise ValueError(f"Calibration file {f.name} failed its integrity check")
                self.baselines.append(b)
        self.active_id = self.baselines[-1]["id"]
        for e in self.log.recent:
            if e.get("action") == "activated" and any(b["id"] == e["id"] for b in self.baselines):
                self.active_id = e["id"]

    @property
    def active(self):
        return next(b for b in self.baselines if b["id"] == self.active_id)

    def add(self, candidate, persist):
        version = max(b["version"] for b in self.baselines)+1
        b = dict(candidate, id=f"cal-{version:04}", version=version, accepted=True)
        b["sha256"] = digest(b)
        if self.folder and persist:
            self.folder.mkdir(parents=True, exist_ok=True)
            write_new(self.folder/f"baseline-{version:04}.json", b)
        self.baselines.append(b)
        self.activate(b["id"], persist)
        return b

    def activate(self, baseline_id, persist=True):
        if not any(b["id"] == baseline_id for b in self.baselines):
            raise ValueError("Unknown calibration baseline")
        self.active_id = baseline_id
        self.log.append(dict(action="activated", id=baseline_id, sha256_baseline=self.active["sha256"]), persist)

    def summary(self):
        return [dict(id=b["id"], version=b["version"], source=b["source"], created=b["created"],
                     active=b["id"] == self.active_id, training_tilt_deg=b.get("training_tilt_deg"),
                     phase8_vacant_fraction=b.get("phase8_vacant_fraction"),
                     bands={r: v["boundary_bands"] for r, v in b["radar"].items()},
                     rssi=b["csi"]["rssi_mean"] if b.get("csi") else None) for b in self.baselines]


class Guide:
    """Guided capture: WAITING (operator leaves) -> CAPTURING -> REVIEW -> accept or discard."""

    def __init__(self, store, cfg=None):
        self.store, self.cfg = store, dict(CALIBRATION, **(cfg or {}))
        self.cancel("idle")

    def cancel(self, reason="Cancelled"):
        self.state, self.reason = "IDLE", None if reason == "idle" else reason
        self.start_ns = self.capture_ns = self.end_ns = None
        self.candidate, self.results, self.decisions = None, [], []
        self.persist = False
        self.source = None

    def begin(self, t, body, mode, persist, source_detail):
        if self.state not in ("IDLE",):
            raise ValueError("A calibration is already in progress")
        if body.get("room_empty") is not True or body.get("placement_final") is not True:
            raise ValueError("Confirm that the room is empty and the sensors are in their final positions")
        countdown = float(body.get("countdown_s", self.cfg["countdown_s"] if mode == "LIVE" else 0))
        capture = float(body.get("capture_s", self.cfg["capture_s"] if mode == "LIVE" else self.cfg["min_capture_s"]))
        if not 0 <= countdown <= 120 or not self.cfg["min_capture_s"] <= capture <= 120:
            raise ValueError("Countdown must be 0-120 s and capture 20-120 s")
        self.state, self.reason, self.mode, self.persist = "WAITING", None, mode, persist
        self.start_ns, self.capture_ns = t, t+int(countdown*NS)
        self.end_ns = self.capture_ns+int(capture*NS)
        self.source = dict(kind="live" if mode == "LIVE" else "replay", detail=source_detail)
        self.note = str(body.get("note", ""))[:200]

    def tick(self, t, decision, fetch, training_reference):
        """fetch(start, end) returns receipt buffers covering the capture."""
        if self.state == "WAITING" and t >= self.capture_ns:
            self.state = "CAPTURING"
        if self.state == "CAPTURING":
            if decision:
                self.decisions.append(decision["occupancy"])
            if t >= self.end_ns:
                points = fetch(self.capture_ns, self.end_ns)
                passed, self.results = checks(points, self.capture_ns, self.end_ns, self.decisions, self.cfg)
                prof = profile(points, self.capture_ns, self.end_ns)
                tilt = angle(prof["gravity_m_s2"], training_reference["gravity_m_s2"]) if prof["gravity_m_s2"] else None
                vac = (sum(d == "VACANT" for d in self.decisions)/len(self.decisions)) if self.decisions else None
                self.candidate = dict(schema=SCHEMA, source=self.source, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                      conditions=dict(room_empty_confirmed=True, placement_final_confirmed=True,
                                                      note=self.note, basis="Operator confirmation in the dashboard"),
                                      capture_s=(self.end_ns-self.capture_ns)/NS, checks=self.results,
                                      training_tilt_deg=tilt, phase8_vacant_fraction=vac, **prof)
                self.state = "REVIEW" if passed else "FAILED"

    def accept(self):
        if self.state != "REVIEW":
            raise ValueError("Only a capture that passed its checks can be accepted")
        b = self.store.add(self.candidate, self.persist)
        self.cancel("idle")
        return b

    def status(self, t):
        remaining = None
        if self.state == "WAITING":
            remaining = (self.capture_ns-t)/NS
        elif self.state == "CAPTURING":
            remaining = (self.end_ns-t)/NS
        c = self.candidate
        return dict(state=self.state, reason=self.reason, remaining_s=None if remaining is None else max(0., remaining),
                    checks=self.results, persist=self.persist,
                    candidate=None if not c else dict(training_tilt_deg=c["training_tilt_deg"],
                                                      phase8_vacant_fraction=c["phase8_vacant_fraction"],
                                                      bands={r: v["boundary_bands"] for r, v in c["radar"].items()},
                                                      rssi=c["csi"]["rssi_mean"] if c.get("csi") else None,
                                                      source=c["source"]),
                    rule="New baselines only after operator confirmation and passing checks; models are not retrained")
