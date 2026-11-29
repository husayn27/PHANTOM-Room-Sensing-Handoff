"""Phase 9 temporal occupancy tracking, entry/exit events and utilization analytics. Exploratory, within-session.

The tracker sits on top of the Phase 8 adaptive decision. It adds sample-level (5 Hz) radar dynamics so it can see a
radar hold or release a person before a 4 s window does, and it reports VACANT, ENTERING, OCCUPIED, EXITING or
UNKNOWN. Entry and exit events mark changes between an empty and an occupied room. They are not person counts.

Why vacancy was late in Phase 8 (B02-05 and B03-05): the person walked out about 31-33 s into both trials. Radar 1
held its stationary return until about 36 s and then released. Radar 2 followed the person outward (1.5 m to 3.6 m)
and then kept a motionless return with stationary energy 100 at about 3.0 m until about 42.6 s. Radar 2 shows the
same narrow band (2.94-3.02 m, zero moving energy) in two of three empty-room trials, so the likeliest explanation is
radar 2 coverage extending past the room boundary (for example the person waiting outside the doorway). Range gating
is not safe because in-room walking reached 4.3 m from radar 2 and the B02-06 occupant stood 2.3-3.6 m from it.

The optional boundary rule discounts a motionless radar return only when it falls inside a band measured during a
confirmed empty-room calibration and another radar that held the person has already released. It is off by default
because a person who walks out of one radar's coverage and stands still inside such a band would be missed.
"""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from phantom_recording import ZERO, encode

STATES = ("VACANT", "ENTERING", "OCCUPIED", "EXITING", "UNKNOWN")
ACTIVE = ("ENTERING", "OCCUPIED", "EXITING")
RADARS = ("radar1", "radar2")
EVENTS = ("TRACKING_STARTED", "ENTRY", "ENTRY_ABORTED", "EXIT", "EXIT_CANCELLED", "DATA_GAP", "RESUMED")
# Thresholds come from static trials only: moving energy was nonzero in 1 of about 1800 empty-room radar frames,
# and stationary energy stayed at 100 on both radars while one person stood or sat still. Event trials were examined
# to design the state machine and its timeouts, so event-trial timing results are not an independent test.
TRACKER = dict(motion_on=15., hold_energy=90., clear_energy=30., window_s=1., span_s=2., fresh_s=.6, min_samples=4,
               confirm_entry_s=2., abort_entry_s=4., recover_s=4., release_s=1., vacate_s=1., exit_lookback_s=8.,
               partial_exit_max_s=8., exit_max_s=15., csi_confirm=4, csi_vacate=6, boundary_rule=False,
               boundary_still_s=1., settle_s=2., settle_max_s=10.)
NS = 1_000_000_000


def radar_dynamics(points, end_ns, cfg=TRACKER):
    """State of one radar from its frames in the last 2 s; None when the stream is stale or too sparse."""
    lo = end_ns-int(cfg["span_s"]*NS)
    w = [p for p in points if lo < p["host_ns"] <= end_ns and p.get("values")]
    if len(w) < cfg["min_samples"] or end_ns-w[-1]["host_ns"] > cfg["fresh_s"]*NS:
        return None
    t = np.array([(p["host_ns"]-end_ns)/NS for p in w])
    v = [p["values"] for p in w]
    me = np.array([x["moving_energy"] for x in v], float)
    se = np.array([x["stationary_energy"] for x in v], float)
    dd = np.array([x["detection_distance_cm"]/100 for x in v], float)
    recent, latest = t > -cfg["window_s"], t > -cfg["fresh_s"]
    if not recent.any():
        return None
    moving, walked = np.nonzero(me > 0)[0], np.nonzero(me >= cfg["motion_on"])[0]
    motion = float(me[recent].mean())
    energy = float(se[latest].mean() if latest.any() else se[-1])
    slope = float(np.polyfit(t, se, 1)[0]) if len(t) >= 3 and np.ptp(t) > 0 else 0.
    return dict(motion=motion, energy=energy, slope=slope, distance=float(dd[recent].mean()),
                still_s=float(-t[moving[-1]] if len(moving) else -t[0]),
                last_motion_ns=int(w[walked[-1]]["host_ns"]) if len(walked) else None,
                presence=float(np.mean([float(x["reported_presence"]) for x, r in zip(v, recent) if r])),
                engaged=motion >= cfg["motion_on"] or energy >= cfg["hold_energy"],
                clear=motion < cfg["motion_on"] and energy < cfg["clear_energy"], samples=len(w))


def dynamics(points, end_ns, cfg=TRACKER, mask=()):
    return {r: None if r in mask else radar_dynamics(points.get(r, []), end_ns, cfg) for r in RADARS}


def names(radars):
    return ", ".join("radar 1" if r == "radar1" else "radar 2" for r in sorted(radars))


class Tracker:
    """Five-state occupancy tracker on top of the Phase 8 decision.

    A motionless return alone never starts an entry (it could be a return from outside the room), unless the Phase 8
    decision is OCCUPIED while a radar has held the return for at least recover_s, which recovers from a missed
    occupant. VACANT is declared
    only when the Phase 8 decision says VACANT with no radar holding a person, or when every radar that held the
    person released and all fresh radars have been clear for vacate_s.
    """

    def __init__(self, cfg=None, bands=None):
        self.cfg = dict(TRACKER, **(cfg or {}))
        self.bands = {r: [tuple(b) for b in v] for r, v in (bands or {}).items()}
        self.reset()

    def reset(self):
        self.state, self.since, self.started = "UNKNOWN", None, False
        self.basis = "Waiting for data"
        self.onset = self.exit_onset = None
        self.partial = False
        self.episode, self.released = set(), {}
        self.run_start, self.last_engaged, self.last_motion = {}, {}, {}
        self.clear_since = self.settle_since = self.settle_first = self.settle_occ = None
        self.votes = deque(maxlen=max(self.cfg["csi_confirm"], self.cfg["csi_vacate"]))
        self.last = None

    def boundary(self, r, d, fresh):
        c = self.cfg
        if not c["boundary_rule"] or d["still_s"] < c["boundary_still_s"]:
            return False
        if not any(lo <= d["distance"] <= hi for lo, hi in self.bands.get(r, ())):
            return False
        return self.state == "VACANT" or any(o in self.departed() for o in fresh if o != r)

    def go(self, state, t, basis):
        self.state, self.since, self.basis = state, t, basis
        if state in ("VACANT", "UNKNOWN"):
            self.episode, self.released, self.partial = set(), {}, False
            self.onset = self.exit_onset = None

    def resume_occupied(self, t, basis, engaged):
        self.go("OCCUPIED", t, basis)
        self.episode, self.released, self.partial, self.exit_onset = set(engaged), {}, False, None

    def update(self, t, decision, dyn, mask=()):
        """t: data time in ns. decision: Phase 8 adaptive output or None. dyn: radar -> radar_dynamics or None."""
        c, events = self.cfg, []
        occ = decision["occupancy"] if decision else "UNKNOWN"
        fresh = {r: d for r, d in dyn.items() if d is not None and r not in mask}
        explained = {r for r, d in fresh.items() if d["engaged"] and self.boundary(r, d, fresh)}
        engaged = {r for r, d in fresh.items() if d["engaged"]}-explained
        moving = {r for r, d in fresh.items() if d["motion"] >= c["motion_on"]}
        clear = bool(fresh) and all(d["clear"] or r in explained for r, d in fresh.items())
        for r in moving:
            self.last_motion[r] = t
        for r in RADARS:
            if r in engaged:
                self.run_start.setdefault(r, t)
                self.last_engaged[r] = t
            else:
                self.run_start.pop(r, None)
        if self.state in ACTIVE:
            self.episode |= engaged
        reengaged = engaged & set(self.released)
        for r in reengaged:
            del self.released[r]
        for r in self.episode-engaged:
            if r in fresh and r not in self.released and t-self.last_engaged.get(r, t) >= c["release_s"]*NS:
                self.released[r] = self.last_engaged.get(r, t)
        self.clear_since = (t if self.clear_since is None else self.clear_since) if clear else None
        csi_only = not fresh and occ != "UNKNOWN"
        self.votes.append(occ if csi_only else None)
        votes = list(self.votes)
        held = lambda since, s: since is not None and t-since >= s*NS
        sustained = {r for r in engaged if held(self.run_start.get(r), c["confirm_entry_s"])}
        reliability = decision["reliability"] if decision else "NONE"
        if csi_only and reliability in ("HIGH", "MEDIUM"):
            reliability = "LOW"

        def event(kind, at, basis):
            events.append(dict(kind=kind, t_ns=int(at), confirmed_ns=int(t), latency_s=round((t-at)/NS, 2),
                               basis=basis, reliability=reliability,
                               decision_mode=decision["mode"] if decision else "UNAVAILABLE", csi_only=csi_only))

        state = self.state
        if occ == "UNKNOWN":
            self.settle_since = self.settle_first = self.settle_occ = None
            if state != "UNKNOWN":
                if state in ACTIVE:
                    event("DATA_GAP", t, f"No usable occupancy sensor while {state}; the room during the gap is unknown")
                self.go("UNKNOWN", t, "No radar or CSI data is fresh enough to decide")
        elif state == "UNKNOWN" and not self.settled(t, occ, held):
            self.basis = (f"Settling: waiting for the Phase 8 decision to hold steady for {c['settle_s']:.0f} s after "
                          + ("a data gap" if self.started else "the start"))
        elif state == "UNKNOWN":
            kind = "RESUMED" if self.started else "TRACKING_STARTED"
            self.started = True
            self.settle_since = self.settle_first = self.settle_occ = None
            self.go(occ, t, ("Tracking started" if kind == "TRACKING_STARTED" else
                             "Data resumed; any change during the gap was not observed")+f" (Phase 8 decision {occ})")
            event(kind, t, f"Phase 8 decision {occ}")
            if occ == "OCCUPIED":
                self.episode = set(engaged)
        elif state == "VACANT":
            stirring = {r for r, d in fresh.items() if d["last_motion_ns"] is not None and
                        t-d["last_motion_ns"] < c["window_s"]*NS} if occ == "OCCUPIED" else set()
            recovered = occ == "OCCUPIED" and {r for r in engaged if held(self.run_start.get(r), c["recover_s"])}
            if moving or stirring or recovered or (csi_only and occ == "OCCUPIED"):
                why = (f"{names(moving)} motion onset" if moving else
                       f"Phase 8 decision OCCUPIED with {names(stirring)} motion" if stirring else
                       f"Phase 8 decision OCCUPIED and {names(recovered)} held a return for {c['recover_s']:.0f} s"
                       if recovered else "CSI only: Phase 8 decision OCCUPIED")
                self.go("ENTERING", t, why)
                self.onset, self.episode = t, set(engaged)
        elif state == "ENTERING":
            if (occ == "OCCUPIED" and engaged) or sustained or \
                    (csi_only and votes[-c["csi_confirm"]:] == ["OCCUPIED"]*c["csi_confirm"]):
                basis = ("Phase 8 decision OCCUPIED with a radar holding a person" if occ == "OCCUPIED" and engaged
                         else f"{names(sustained)} held a person for {c['confirm_entry_s']:.0f} s" if sustained
                         else f"CSI only: Phase 8 decision OCCUPIED {c['csi_confirm']} times; low trust")
                event("ENTRY", self.onset, basis)
                self.go("OCCUPIED", t, basis)
            elif not engaged and not moving and occ != "OCCUPIED" and held(self.onset, c["abort_entry_s"]):
                event("ENTRY_ABORTED", self.onset, "Brief radar motion was not confirmed as occupancy")
                self.go("VACANT", t, "Entry not confirmed")
        elif state == "OCCUPIED":
            if csi_only:
                if votes[-1:] == ["VACANT"]:
                    self.go("EXITING", t, "CSI only: Phase 8 decision VACANT")
                    self.exit_onset, self.partial = t, False
            elif not engaged and (occ == "VACANT" or self.episode):
                self.go("EXITING", t, "No radar holds a person")
                self.exit_onset, self.partial = self.exit_time(t, engaged), False
            elif engaged and self.departed():
                self.go("EXITING", t, f"{names(self.departed())} released after a person moved away; "
                                      f"{names(engaged)} still detects a target")
                self.exit_onset, self.partial = self.exit_time(t, engaged), True
        elif state == "EXITING":
            self.exiting(t, occ, engaged, reengaged, csi_only, votes, held, event)
        out = dict(state=self.state, since_ns=self.since, basis=self.basis, partial_exit=self.partial,
                   reliability=reliability, events=events, csi_only=csi_only, phase8_occupancy=occ, t_ns=int(t),
                   activity=decision["label"] if decision and self.state in ("ENTERING", "OCCUPIED")
                   and decision["label"] not in ("EMPTY", "UNKNOWN") else None,
                   radars={r: None if d is None else dict(
                       engaged=r in engaged, released=r in self.released, boundary=r in explained,
                       motion=round(d["motion"], 1), energy=round(d["energy"], 1), distance_m=round(d["distance"], 2),
                       still_s=round(d["still_s"], 2), slope=round(d["slope"], 1)) for r, d in dyn.items()},
                   boundary_rule=c["boundary_rule"])
        self.last = out
        return out

    def settled(self, t, occ, held):
        """After a start or a gap, wait until the Phase 8 decision has held one value for settle_s (at most
        settle_max_s). Its first decisions come from a partly filled 4 s window, and on B01-01 (empty room) it
        flipped to OCCUPIED for 1.2 s on radar 2's motionless return; starting from such a flip produced a spurious
        exit."""
        if occ != self.settle_occ:
            self.settle_occ, self.settle_since = occ, t
        self.settle_first = self.settle_first or t
        return held(self.settle_since, self.cfg["settle_s"]) or held(self.settle_first, self.cfg["settle_max_s"])

    def departed(self):
        """Released radars that saw motion shortly before releasing; a still return that fades is not a departure."""
        lookback = self.cfg["exit_lookback_s"]*NS
        return {r for r, at in self.released.items()
                if self.last_motion.get(r) is not None and at-self.last_motion[r] <= lookback}

    def exit_time(self, t, engaged=()):
        """Estimated departure: the earliest last motion among radars that lost the person soon after moving,
        otherwise the latest time any of them still held the person. An estimate, not a measured crossing."""
        lookback = self.cfg["exit_lookback_s"]*NS
        lost = [r for r in self.episode if r not in engaged and r in self.last_engaged]
        moved = [self.last_motion[r] for r in lost if self.last_motion.get(r) is not None
                 and self.last_engaged[r]-self.last_motion[r] <= lookback]
        return min(moved) if moved else max((self.last_engaged[r] for r in lost), default=t)

    def exiting(self, t, occ, engaged, reengaged, csi_only, votes, held, event):
        c = self.cfg
        if csi_only:
            if votes[-c["csi_vacate"]:] == ["VACANT"]*c["csi_vacate"]:
                event("EXIT", self.exit_onset, f"CSI only: Phase 8 decision VACANT {c['csi_vacate']} times; low trust")
                self.go("VACANT", t, "CSI only: Phase 8 decision VACANT")
            elif votes[-1:] == ["OCCUPIED"]:
                event("EXIT_CANCELLED", self.since, "CSI only: Phase 8 decision OCCUPIED again")
                self.resume_occupied(t, "CSI only: Phase 8 decision OCCUPIED again", engaged)
            return
        if self.partial:
            if reengaged or (engaged and held(self.since, c["partial_exit_max_s"])):
                why = (f"{names(reengaged)} detects a person again" if reengaged else
                       f"{names(engaged)} kept detecting a person for {c['partial_exit_max_s']:.0f} s")
                event("EXIT_CANCELLED", self.since, why)
                self.resume_occupied(t, why, engaged)
                return
            if engaged:
                return
            self.partial, self.basis = False, "No radar holds a person"
        if engaged:
            why = f"{names(engaged)} detects a person again"
            event("EXIT_CANCELLED", self.since, why)
            self.resume_occupied(t, why, engaged)
        elif occ == "VACANT" or (self.released and held(self.clear_since, c["vacate_s"])):
            basis = ("Phase 8 decision VACANT and no radar holds a person" if occ == "VACANT" else
                     f"{names(self.released)} released and all radars clear for {c['vacate_s']:.0f} s")
            event("EXIT", self.exit_time(t, engaged), basis)
            self.go("VACANT", t, basis)
        elif held(self.since, c["exit_max_s"]):
            why = f"Phase 8 decision still OCCUPIED after {c['exit_max_s']:.0f} s"
            event("EXIT_CANCELLED", self.since, why)
            self.resume_occupied(t, why, engaged)


class EventLog:
    """Append-only, hash-chained JSONL. Only real LIVE events are persisted; replay and simulation stay in memory."""

    def __init__(self, path=None, keep=500):
        self.path = Path(path) if path else None
        self.recent = deque(maxlen=keep)
        self.index, self.previous = 0, ZERO
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                e = json.loads(line)
                digest = e.pop("sha256")
                if hashlib.sha256(encode(e).encode()).hexdigest() != digest or e["index"] != self.index or \
                        e["previous"] != self.previous:
                    raise ValueError(f"Event log chain broken at entry {self.index}; preserve it and start a new file")
                self.index, self.previous = e["index"]+1, digest
                self.recent.append(dict(e, sha256=digest))

    def append(self, record, persist=True):
        e = dict(record, index=self.index, previous=self.previous, wall=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        digest = hashlib.sha256(encode(e).encode()).hexdigest()
        if self.path and persist:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(encode(dict(e, sha256=digest))+"\n")
                f.flush()
                os.fsync(f.fileno())
            self.index, self.previous = self.index+1, digest
        self.recent.append(dict(e, sha256=digest, persisted=bool(self.path and persist)))
        return e


class Analytics:
    """Occupancy sessions and utilization from tracker outputs. Durations are system estimates, not ground truth."""

    def __init__(self, wall_offset_ns=None):
        self.wall_offset_ns = wall_offset_ns
        self.reset()

    def reset(self):
        self.totals = {s: 0. for s in STATES}
        self.activity = {"STATIONARY": 0., "WALKING": 0.}
        self.sessions, self.open = [], None
        self.hours = {}
        self.last = None
        self.first_ns = None

    def hour(self, t):
        if self.wall_offset_ns is None:
            return int((t-self.first_ns)//(3600*NS))
        return time.strftime("%Y-%m-%d %H:00", time.localtime((t+self.wall_offset_ns)/NS))

    def add(self, out):
        t = out["t_ns"]
        self.first_ns = self.first_ns or t
        if self.last:
            dt = min((t-self.last["t_ns"])/NS, 5.)
            s = self.last["state"]
            self.totals[s] += dt
            h = self.hours.setdefault(self.hour(self.last["t_ns"]), {k: 0. for k in STATES})
            h[s] += dt
            if self.last["activity"] in self.activity:
                self.activity[self.last["activity"]] += dt
            if self.open:
                self.open["seconds"][s] = self.open["seconds"].get(s, 0.)+dt
        for e in out["events"]:
            if e["kind"] in ("ENTRY", "RESUMED", "TRACKING_STARTED") and out["state"] == "OCCUPIED" and not self.open:
                self.open = dict(start_ns=e["t_ns"], start=e["kind"], seconds={})
            elif e["kind"] in ("EXIT", "DATA_GAP") and self.open:
                self.close(e["t_ns"], e["kind"])
        self.last = out

    def close(self, end_ns, reason):
        s = dict(self.open, end_ns=end_ns, end=reason, duration_s=round((end_ns-self.open["start_ns"])/NS, 1))
        self.sessions.append(s)
        self.open = None

    def summary(self, now_ns=None):
        known = sum(v for k, v in self.totals.items() if k != "UNKNOWN")
        busy = self.totals["OCCUPIED"]+self.totals["ENTERING"]+self.totals["EXITING"]
        durations = [s["duration_s"] for s in self.sessions if s["start"] == "ENTRY" and s["end"] == "EXIT"]
        current = None
        if self.open and now_ns:
            current = dict(self.open, duration_s=round((now_ns-self.open["start_ns"])/NS, 1))
        wall = (lambda ns: None if self.wall_offset_ns is None else
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((ns+self.wall_offset_ns)/NS)))
        return dict(observed_s=round(sum(self.totals.values()), 1), known_s=round(known, 1),
                    seconds={k: round(v, 1) for k, v in self.totals.items()},
                    utilization=round(busy/known, 3) if known else None,
                    unknown_fraction=round(self.totals["UNKNOWN"]/sum(self.totals.values()), 3) if sum(self.totals.values()) else None,
                    activity_seconds={k: round(v, 1) for k, v in self.activity.items()},
                    sessions=len(self.sessions)+(1 if self.open else 0), complete_sessions=len(durations),
                    median_session_s=float(np.median(durations)) if durations else None,
                    longest_session_s=max(durations) if durations else None,
                    entries=sum(1 for s in self.sessions if s["start"] == "ENTRY")+(1 if self.open and self.open["start"] == "ENTRY" else 0),
                    exits=sum(1 for s in self.sessions if s["end"] == "EXIT"),
                    current_session=current,
                    recent_sessions=[dict(s, start_wall=wall(s["start_ns"]), end_wall=wall(s["end_ns"])) for s in self.sessions[-20:]],
                    hours=[dict(hour=k, **{s: round(v, 1) for s, v in h.items()},
                                utilization=round((h["OCCUPIED"]+h["ENTERING"]+h["EXITING"])/max(1e-9, sum(v for s, v in h.items() if s != "UNKNOWN")), 3)
                                if sum(v for s, v in h.items() if s != "UNKNOWN") else None)
                           for k, h in sorted(self.hours.items(), key=lambda x: str(x[0]))],
                    wall_clock=("approximate: monotonic host clock mapped with one offset" if self.wall_offset_ns is not None
                                else "relative hours since the first decision"),
                    basis="Tracker estimates from sensor data; not ground truth and not person counts")
