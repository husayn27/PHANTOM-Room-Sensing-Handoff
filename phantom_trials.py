"""Guided trial conductor for labeled classroom data collection (trials-v1).

Additive to the Studio app: a label schema covering occupant count,
individual activities, two-person activities and spatial conditions; a
start/stop/repeat/skip state machine with countdown and audible cues; a
pre-trial sensor-health gate; and an auto-maintained dataset manifest.

The conductor never touches raw streams: the collector's acquisition
journals are the raw record. Trials join to journals by host timestamps
(start_ns/end_ns recorded against the same host clock).

Split hygiene (no overlapping train/test evidence): each (label, spatial)
group's repetitions follow train,train,test,train,train,test..., and a
REPEAT of any trial inherits the original trial's split, so near-duplicate
recordings never leak across the split.
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request

SCHEMA = "phantom-trials-v1"

OCCUPANT_COUNTS = (0, 1, 2)
ACTIVITIES_INDIVIDUAL = (
    "sitting", "standing", "walking", "fast_walking", "typing", "hand_waving",
    "raising_hand", "bending", "squatting", "entering", "exiting",
    "sit_to_stand", "stand_to_sit",
)
ACTIVITIES_TWO_PERSON = (
    "both_sitting", "both_standing", "both_walking", "one_sitting_one_walking",
    "one_standing_one_walking", "crossing_paths", "opposite_directions",
    "same_direction", "both_entering", "both_exiting",
    "one_enters_one_stationary", "one_exits_one_stationary",
)
SPATIAL_TAGS = (
    "between_nodes", "off_path", "outside_mmwave", "distance_variant",
    "through_wall",
)
SPLITS = ("train", "test")

_CUES = {
    "countdown": "/System/Library/Sounds/Tink.aiff",
    "start": "/System/Library/Sounds/Glass.aiff",
    "stop": "/System/Library/Sounds/Hero.aiff",
    "skip": "/System/Library/Sounds/Basso.aiff",
    "error": "/System/Library/Sounds/Sosumi.aiff",
}


def default_cue(name):
    """Audible cue from the laptop speakers (macOS afplay, fire-and-forget)."""
    path = _CUES.get(name)
    if path:
        subprocess.Popen(["afplay", path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def default_health(url="http://localhost:8772/api/state", timeout=4):
    """Pre-trial sensor gate: all streams AVAILABLE and CSI near 20 Hz."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            d = json.load(r)
    except Exception as exc:
        return False, {"error": f"collector unreachable: {exc}"}
    csi = d.get("csi") or {}
    radars = d.get("radars") or {}
    hz = csi.get("report_hz") or 0.0
    detail = {
        "csi_status": csi.get("status"), "csi_hz": round(hz, 2),
        "csi_age_s": csi.get("age_s"),
        "radar1": (radars.get("radar1") or {}).get("status"),
        "radar2": (radars.get("radar2") or {}).get("status"),
    }
    ok = (csi.get("status") == "AVAILABLE" and (csi.get("age_s") or 99) < 2.0
          and 18.0 <= hz <= 22.0
          and detail["radar1"] == "AVAILABLE" and detail["radar2"] == "AVAILABLE")
    return ok, detail


def _group_key(trial):
    if trial["occupant_count"] == 2:
        return ("2p", trial["two_person_activity"], trial["spatial_tag"],
                trial.get("distance_m"))
    acts = tuple(sorted(a for a in trial["participants"].values() if a))
    return ("1p", acts, trial["spatial_tag"], trial.get("distance_m"))


def assign_splits(seq):
    """Repetition counters + split per (label, spatial, distance) group:
    train,train,test,train,train,test... Mutates and returns seq."""
    counters = {}
    for t in seq:
        key = _group_key(t)
        counters[key] = counters.get(key, 0) + 1
        t["repetition"] = counters[key]
        if "split" not in t:
            t["split"] = "test" if counters[key] % 3 == 0 else "train"
    return seq


def validate_trial(trial):
    """Raises ValueError on any schema violation."""
    if trial.get("occupant_count") not in OCCUPANT_COUNTS:
        raise ValueError("occupant_count must be 0, 1 or 2")
    parts = trial.get("participants") or {}
    if trial["occupant_count"] == 0:
        if trial.get("activity") != "empty_room":
            raise ValueError("empty trials must use activity 'empty_room'")
        return trial
    if trial["occupant_count"] == 1:
        acts = [a for a in parts.values() if a]
        if len(acts) != 1 or acts[0] not in ACTIVITIES_INDIVIDUAL:
            raise ValueError(f"one-person trials need exactly one individual activity from {ACTIVITIES_INDIVIDUAL}")
    if trial["occupant_count"] == 2:
        tp = trial.get("two_person_activity")
        acts = [a for a in parts.values() if a]
        if tp:
            if tp not in ACTIVITIES_TWO_PERSON:
                raise ValueError(f"two_person_activity must be one of {ACTIVITIES_TWO_PERSON}")
        elif not (len(acts) == 2 and all(a in ACTIVITIES_INDIVIDUAL for a in acts)):
            raise ValueError("two-person trials need a two_person_activity or one individual activity per participant")
    if trial.get("spatial_tag") not in SPATIAL_TAGS:
        raise ValueError(f"spatial_tag must be one of {SPATIAL_TAGS}")
    return trial


def make_trial(trial_id, occupant_count, participants, spatial_tag,
               two_person_activity=None, activity=None, distance_m=None,
               notes=""):
    t = dict(trial_id=trial_id, occupant_count=occupant_count,
             participants=dict(participants),
             two_person_activity=two_person_activity,
             activity=activity or ("empty_room" if occupant_count == 0 else None),
             spatial_tag=spatial_tag, distance_m=distance_m, notes=notes)
    return validate_trial(t)


def default_sequence():
    """Prioritized ~1-hour collection plan: empty reference, core individual
    set, secondary individual, two-person set, then spatial variants of
    walking (the most label-rich condition). ~55 trials at ~50 s each."""
    seq = []

    def add(n, **kw):
        for _ in range(n):
            seq.append(kw)

    add(2, occupant_count=0, participants={}, spatial_tag="between_nodes",
        notes="empty-classroom reference, 45 s hold")
    core = ["sitting", "standing", "walking", "fast_walking", "typing",
            "hand_waving"]
    for who in ("P1", "P2"):
        for act in core:
            add(3, occupant_count=1, participants={who: act},
                spatial_tag="between_nodes")
    secondary = ["raising_hand", "bending", "squatting", "entering",
                 "exiting", "sit_to_stand", "stand_to_sit"]
    for act in secondary:
        add(2, occupant_count=1, participants={"P1": act},
            spatial_tag="between_nodes")
    for tp in ACTIVITIES_TWO_PERSON:
        add(2, occupant_count=2, participants={},
            two_person_activity=tp, spatial_tag="between_nodes")
    add(2, occupant_count=1, participants={"P1": "walking"},
        spatial_tag="off_path", notes="outside the direct TX-RX path")
    add(2, occupant_count=1, participants={"P1": "walking"},
        spatial_tag="outside_mmwave", notes="beyond radar coverage")
    add(1, occupant_count=1, participants={"P1": "walking"},
        spatial_tag="distance_variant", distance_m=1.5, notes="near link")
    add(1, occupant_count=1, participants={"P1": "walking"},
        spatial_tag="distance_variant", distance_m=6.0, notes="far link")
    add(2, occupant_count=1, participants={"P1": "walking"},
        spatial_tag="through_wall", notes="behind interior wall if practical")
    out = []
    for i, kw in enumerate(seq):
        out.append(make_trial(trial_id=f"T{i+1:03d}", **kw))
    return assign_splits(out)


class TrialConductor:
    """start/stop/repeat/skip with countdown, cues, health gate, manifest."""

    def __init__(self, folder, sequence=None, health_fn=None, cue_fn=None,
                 clock=time.time_ns, countdown_s=5):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.trials_path = os.path.join(folder, "trials.jsonl")
        self.manifest_path = os.path.join(folder, "manifest.json")
        self.health_fn = health_fn or default_health
        self.cue_fn = cue_fn or default_cue
        self.clock = clock
        self.countdown_s = countdown_s
        self.lock = threading.RLock()
        self.queue = list(sequence if sequence is not None else default_sequence())
        self.done = []
        self.current = None        # trial dict being armed/recorded
        self.status = "idle"       # idle|countdown|recording
        self.countdown_end_ns = None
        self.health_report = None
        self.meta = dict(room=None, participants={}, sensor_positions="",
                         environment_notes="", acquisition_dir=None)
        self._timer = None
        self._cue_timers = []
        assign_splits(self.queue)  # injected sequences get the same hygiene
        self._resume()

    def _resume(self):
        """Restore done/queue from an existing journal (studio restart, transport).
        Journal is append-only and the manifest is rebuilt from the file, so both
        already survive; this also drops finished trials from the fresh queue and
        re-enables repeat(). Skipped trials count as finished; repeat() can
        resurrect one if it should be re-attempted."""
        if not os.path.exists(self.trials_path):
            return
        with open(self.trials_path) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "trial_id" in rec:
                    self.done.append(rec)
        finished = {r["trial_id"] for r in self.done}
        self.queue = [t for t in self.queue if t["trial_id"] not in finished]

    def _cancel_timers(self):
        if self._timer:
            self._timer.cancel()
        for t in self._cue_timers:
            t.cancel()
        self._cue_timers = []

    # ------------------------------------------------------------- helpers
    def _write_trial(self, rec):
        with open(self.trials_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _manifest(self):
        trials = []
        if os.path.exists(self.trials_path):
            with open(self.trials_path) as fh:
                for line in fh:
                    try:
                        trials.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        counts = {}
        for t in trials:
            key = _group_key(t)
            counts[str(key)] = counts.get(str(key), 0) + 1
        return dict(
            schema=SCHEMA,
            dataset=os.path.basename(self.folder.rstrip("/")),
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            room=self.meta.get("room"),
            participants=self.meta.get("participants"),
            sensor_positions=self.meta.get("sensor_positions"),
            environment_notes=self.meta.get("environment_notes"),
            acquisition_dir=self.meta.get("acquisition_dir"),
            streams=["radar1", "radar2", "csi_b64_20hz", "adxl345", "temt6000"],
            label_schema=dict(occupant_counts=list(OCCUPANT_COUNTS),
                              activities_individual=list(ACTIVITIES_INDIVIDUAL),
                              activities_two_person=list(ACTIVITIES_TWO_PERSON),
                              spatial_tags=list(SPATIAL_TAGS)),
            trials=trials,
            trial_count=len(trials),
            splits={s: sum(1 for t in trials if t.get("split") == s) for s in SPLITS},
            counts_by_group=counts,
        )

    def _save_manifest(self):
        tmp = self.manifest_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self._manifest(), fh, indent=2)
        os.replace(tmp, self.manifest_path)

    # --------------------------------------------------------------- ops
    def setup(self, room=None, participants=None, sensor_positions=None,
              environment_notes=None, acquisition_dir=None):
        with self.lock:
            if room is not None:
                self.meta["room"] = room
            if participants is not None:
                if not isinstance(participants, dict):
                    raise ValueError("participants must be {label: name}")
                self.meta["participants"] = dict(participants)
            if sensor_positions is not None:
                self.meta["sensor_positions"] = sensor_positions
            if environment_notes is not None:
                self.meta["environment_notes"] = environment_notes
            if acquisition_dir is not None:
                self.meta["acquisition_dir"] = acquisition_dir
            self._save_manifest()
            return self.state()

    def select(self, trial_id):
        with self.lock:
            if self.status != "idle":
                raise ValueError("finish or skip the current trial first")
            for i, t in enumerate(self.queue):
                if t["trial_id"] == trial_id:
                    chosen = self.queue.pop(i)
                    if self.current is not None:
                        self.queue.insert(0, self.current)  # requeue the displaced pick
                    self.current = chosen
                    return self.state()
            raise ValueError(f"unknown pending trial {trial_id}")

    def start(self):
        """Health gate, then countdown, then recording. Returns state."""
        with self.lock:
            if self.status != "idle":
                raise ValueError("a trial is already in progress")
            if self.current is None:
                if not self.queue:
                    raise ValueError("sequence finished")
                self.current = self.queue.pop(0)
            ok, report = self.health_fn()
            self.health_report = dict(ok=ok, **report,
                                      ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            if not ok:
                self.cue_fn("error")
                raise ValueError(f"sensor health gate failed: {report}")
            self.status = "countdown"
            self.countdown_end_ns = self.clock() + int(self.countdown_s * 1e9)
            for i in range(3, 0, -1):
                if i < self.countdown_s:
                    delay = self.countdown_s - i
                    timer = threading.Timer(delay, self.cue_fn, args=("countdown",))
                    timer.daemon = True
                    timer.start()
                    self._cue_timers.append(timer)
            self._timer = threading.Timer(self.countdown_s, self._begin_recording)
            self._timer.daemon = True
            self._timer.start()
            return self.state()

    def _begin_recording(self):
        with self.lock:
            if self.status != "countdown":
                return
            self.status = "recording"
            self.current["start_ns"] = self.clock()
            self.current["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.current["health"] = self.health_report
            self.current["acquisition_dir"] = self.meta.get("acquisition_dir")
            self.current["room"] = self.meta.get("room")
            self.current["sensor_positions"] = self.meta.get("sensor_positions")
            self.cue_fn("start")

    def stop(self, notes=""):
        with self.lock:
            if self.status == "countdown":
                self._cancel_timers()
                self.status = "idle"
                self.cue_fn("skip")
                return self.state()
            if self.status != "recording":
                raise ValueError("no recording in progress")
            self.status = "idle"
            rec = dict(self.current)
            rec["end_ns"] = self.clock()
            rec["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            rec["duration_s"] = round((rec["end_ns"] - rec["start_ns"]) / 1e9, 2)
            rec["status"] = "done"
            if notes:
                rec["notes"] = (rec.get("notes") or "") + ("; " if rec.get("notes") else "") + notes
            self._write_trial(rec)
            self.done.append(rec)
            self.current = None
            self.cue_fn("stop")
            self._save_manifest()
            return self.state()

    def skip(self, reason=""):
        with self.lock:
            self._cancel_timers()
            skipped = self.current
            self.current = None
            self.status = "idle"
            if skipped is not None:
                rec = dict(skipped, status="skipped",
                           skip_reason=reason,
                           end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                self._write_trial(rec)
                self.done.append(rec)
                self._save_manifest()
            self.cue_fn("skip")
            return self.state()

    def repeat(self):
        """Clone the last finished/skipped trial; inherits its split (req: no
        near-duplicate leakage across train/test)."""
        with self.lock:
            if self.status != "idle":
                raise ValueError("finish or skip the current trial first")
            if not self.done:
                raise ValueError("nothing to repeat yet")
            src = self.done[-1]
            clone = {k: v for k, v in src.items()
                     if k in ("occupant_count", "participants", "two_person_activity",
                              "activity", "spatial_tag", "distance_m", "split")}
            # Chain to the ROOT trial (T001 -> T001r1 -> T001r2), never r1r1.
            base = src.get("repeat_of") or src["trial_id"]
            n = 1
            existing = {t["trial_id"] for t in self.queue} | {t["trial_id"] for t in self.done}
            while f"{base}r{n}" in existing:
                n += 1
            clone["trial_id"] = f"{base}r{n}"
            clone["repeat_of"] = base
            self.queue.insert(0, clone)
            self.current = self.queue.pop(0)
            return self.state()

    # -------------------------------------------------------------- state
    def state(self):
        with self.lock:
            countdown = None
            if self.status == "countdown" and self.countdown_end_ns:
                countdown = max(0.0, (self.countdown_end_ns - self.clock()) / 1e9)
            return dict(schema=SCHEMA, status=self.status,
                        countdown_s=None if countdown is None else round(countdown, 1),
                        current=self.current, health=self.health_report,
                        meta=dict(self.meta),
                        remaining=len(self.queue), completed=len(self.done),
                        next_up=[dict(trial_id=t["trial_id"],
                                      occupant_count=t["occupant_count"],
                                      participants=t["participants"],
                                      two_person_activity=t.get("two_person_activity"),
                                      spatial_tag=t["spatial_tag"], split=t["split"])
                                 for t in self.queue[:6]])
