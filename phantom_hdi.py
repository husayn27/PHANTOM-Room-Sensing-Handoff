#!/usr/bin/env python3
"""phantom-hardware HDI: guided acquisition conductor (Blocks A-G).

Extends the phantom_trials conductor pattern for the Human & Device
Intelligence studio. Differences that justified a new class rather than
subclassing: auto-stop at planned duration, pause/resume, Block E continuous
lifecycle recording with phase marks, in-trial annotation capture (doorway,
device placement, failure onset/detection/recovery, operator corrections),
per-trial health-gate waiver (Block F failure experiments), blind-trial
sealing (Block G), 3-way train/dev/test partitions predeclared at
acquisition, readiness checklist, disk monitoring.

Data-architecture binding (Phase 13): each journaled trial keeps three
separate fields - `planned` (immutable instruction snapshot from
hdi_plan), `truth` (operator-confirmed labels, entered during/after the
trial), and `annotations` (timed event marks). Predictions are NEVER
written here. The conductor never touches raw streams; trials join to
collector journals by host timestamps.

Journal: hdi-trials.jsonl (append-only) + hdi-manifest.json (rebuilt) +
hdi-session.json (room/participant/sensor/topology config snapshot).
"""
import json
import os
import shutil
import threading
import time

import hdi_plan
from phantom_trials import default_cue, default_health

SCHEMA = "phantom-hdi-trials-v1"
SESSION_SCHEMA = "phantom-hdi-session-v1"

ANNOTATION_KINDS = (
    "doorway_enter", "doorway_exit", "count_mark",
    "device_placed", "device_picked_up", "device_stopped_tx",
    "failure_onset", "failure_detected", "failure_recovered",
    "unexpected_action", "phase_mark",
)

STATUS_FLOW = ("idle", "countdown", "recording", "paused")


class HDIConductor:
    def __init__(self, folder, plan_doc=None, health_fn=None, cue_fn=None,
                 clock=time.time_ns, countdown_s=5, auto_stop=True):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.trials_path = os.path.join(folder, "hdi-trials.jsonl")
        self.manifest_path = os.path.join(folder, "hdi-manifest.json")
        self.session_path = os.path.join(folder, "hdi-session.json")
        self.health_fn = health_fn or default_health
        self.cue_fn = cue_fn or default_cue
        self.clock = clock
        self.countdown_s = countdown_s
        self.auto_stop = auto_stop
        self.lock = threading.RLock()
        self.plan_doc = plan_doc or hdi_plan.plan()
        self.queue = hdi_plan.assign_partitions(
            hdi_plan.flat_trials(self.plan_doc))
        # Block E runs as ONE continuous record; its per-phase plan lives in
        # the session record, not the queue.
        self.e_phases = [t for t in self.queue if t["trial_id"].startswith("E")]
        self.queue = [t for t in self.queue if not t["trial_id"].startswith("E")]
        self.done = []
        self.current = None
        self.status = "idle"          # idle|countdown|recording|paused
        self.countdown_end_ns = None
        self.health_report = None
        self.elapsed_before_pause_ns = 0
        self.paused_intervals = []
        self._timer = None
        self._cue_timers = []
        self.meta = self._load_session()
        self._resume()

    # ---------------------------------------------------------- persistence
    def _load_session(self):
        meta = dict(room=None, participants={}, sensors=[], topology="T1",
                    environment_notes="", acquisition_dir=None,
                    registry_summary=None)
        if os.path.exists(self.session_path):
            try:
                with open(self.session_path) as fh:
                    d = json.load(fh)
                if d.get("schema") == SESSION_SCHEMA:
                    meta.update(d.get("meta", {}))
            except (json.JSONDecodeError, OSError):
                pass
        return meta

    def _save_session(self):
        tmp = self.session_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"schema": SESSION_SCHEMA, "meta": self.meta}, fh, indent=1)
        os.replace(tmp, self.session_path)

    def _write_trial(self, rec):
        with open(self.trials_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _resume(self):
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
        if "E-SESSION" in finished:
            self.e_phases = []

    # ------------------------------------------------------------- config
    def setup(self, **kw):
        with self.lock:
            for k in ("room", "participants", "sensors", "topology",
                      "environment_notes", "acquisition_dir", "registry_summary"):
                if k in kw and kw[k] is not None:
                    self.meta[k] = kw[k]
            self._save_session()
            self._save_manifest()
            return self.state()

    # ------------------------------------------------------------- queue ops
    def select(self, trial_id):
        with self.lock:
            if self.status != "idle":
                raise ValueError("finish or abort the current trial first")
            if trial_id == "E-SESSION":
                if not self.e_phases:
                    raise ValueError("Block E already recorded")
                self.current = self._e_session_record()
                return self.state()
            for i, t in enumerate(self.queue):
                if t["trial_id"] == trial_id:
                    chosen = self.queue.pop(i)
                    if self.current is not None:
                        self.queue.insert(0, self.current)
                    self.current = chosen
                    return self.state()
            raise ValueError(f"unknown pending trial {trial_id}")

    def _e_session_record(self):
        return {"trial_id": "E-SESSION", "block": "E", "continuous": True,
                "duration_s": sum(p["duration_s"] for p in self.e_phases),
                "instruction": "Continuous classroom lifecycle. Press NEXT "
                               "PHASE at each boundary; follow each phase "
                               "instruction as it appears.",
                "planned": {"phases": [{"phase": p["trial_id"],
                                        "duration_s": p["duration_s"],
                                        "instruction": p["instruction"]}
                                       for p in self.e_phases]},
                "labels": {"continuous_recording": True},
                "annotations_expected": ["phase_mark", "doorway_enter",
                                         "doorway_exit", "device_placed",
                                         "unexpected_action"],
                "health_required": True, "blind": False,
                "split": self.e_phases[0].get("split", "train")
                if self.e_phases else "train"}

    # ------------------------------------------------------------- start/stop
    def start(self, override_health=False):
        """Health gate (waived per plan for failure/blind trials), countdown,
        then recording with auto-stop at the planned duration."""
        with self.lock:
            if self.status != "idle":
                raise ValueError("a trial is already in progress")
            if self.current is None:
                if not self.queue:
                    raise ValueError("sequence finished")
                self.current = self.queue.pop(0)
            ok, report = self.health_fn()
            self.health_report = dict(
                ok=ok, **report,
                ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            required = self.current.get("health_required", True)
            if required and not ok and not override_health:
                self.cue_fn("error")
                raise ValueError(f"sensor health gate failed: {report}")
            self.health_report["gate_waived"] = bool(
                (not required) or override_health)
            self.status = "countdown"
            self.countdown_end_ns = self.clock() + int(self.countdown_s * 1e9)
            for i in range(3, 0, -1):
                if i < self.countdown_s:
                    timer = threading.Timer(self.countdown_s - i, self.cue_fn,
                                            args=("countdown",))
                    timer.daemon = True
                    timer.start()
                    self._cue_timers.append(timer)
            self._timer = threading.Timer(self.countdown_s,
                                          self._begin_recording)
            self._timer.daemon = True
            self._timer.start()
            return self.state()

    def _begin_recording(self):
        with self.lock:
            if self.status != "countdown":
                return
            self.status = "recording"
            cur = self.current
            cur["start_ns"] = self.clock()
            cur["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            cur["planned"] = cur.get("planned") or {
                "instruction": cur.get("instruction"),
                "duration_s": cur.get("duration_s"),
                "labels": cur.get("labels")}
            cur["truth"] = {}
            cur["annotations"] = []
            cur["health"] = self.health_report
            cur["acquisition_dir"] = self.meta.get("acquisition_dir")
            cur["room"] = self.meta.get("room")
            self.elapsed_before_pause_ns = 0
            self.paused_intervals = []
            self.cue_fn("start")
            self._arm_auto_stop(cur.get("duration_s"))

    def _arm_auto_stop(self, remaining_s):
        self._cancel_timers(keep_cues=True)
        if not self.auto_stop or not remaining_s:
            return
        self._timer = threading.Timer(remaining_s, self._auto_stop)
        self._timer.daemon = True
        self._timer.start()

    def _auto_stop(self):
        with self.lock:
            if self.status == "recording":
                self.stop(notes="auto-stop at planned duration")

    def _elapsed_ns(self):
        if self.status == "paused":
            return self.elapsed_before_pause_ns
        return (self.clock() - self.current["start_ns"]
                + self.elapsed_before_pause_ns)

    # ------------------------------------------------------------- pause/resume
    def pause(self):
        with self.lock:
            if self.status != "recording":
                raise ValueError("no recording in progress")
            self.elapsed_before_pause_ns = self._elapsed_ns()
            self._pause_start_ns = self.clock()
            self.status = "paused"
            self._cancel_timers(keep_cues=True)
            return self.state()

    def resume(self):
        with self.lock:
            if self.status != "paused":
                raise ValueError("not paused")
            pause_ns = self.clock() - self._pause_start_ns
            self.paused_intervals.append(
                {"start_ns": int(self._pause_start_ns), "duration_ns": int(pause_ns)})
            self.current["start_ns"] = self.clock()
            self.status = "recording"
            remaining = (self.current.get("duration_s") or 0) - \
                self.elapsed_before_pause_ns / 1e9
            self._arm_auto_stop(max(0.1, remaining))
            self.cue_fn("start")
            return self.state()

    # ------------------------------------------------------------- annotations
    def annotate(self, kind, detail=""):
        """Timed in-trial event mark (doorway crossing, device placed, failure
        onset/detection/recovery, phase boundary, operator correction)."""
        with self.lock:
            if self.status not in ("recording", "paused"):
                raise ValueError("annotations only during recording")
            if kind not in ANNOTATION_KINDS:
                raise ValueError(f"kind must be one of {ANNOTATION_KINDS}")
            ann = {"t_offset_s": round(self._elapsed_ns() / 1e9, 2),
                   "kind": kind, "detail": detail,
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            self.current["annotations"].append(ann)
            if kind == "phase_mark":
                self.cue_fn("countdown")
            return dict(self.state(), annotation=ann)

    def confirm_truth(self, **fields):
        """Operator-confirmed labels (counts, device zones, unexpected
        actions). Stored separately from planned instructions (Phase 13)."""
        with self.lock:
            if self.current is None or "truth" not in self.current:
                raise ValueError("no active or finished trial to label")
            self.current["truth"].update(fields)
            self.current["truth"]["confirmed_utc"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            return self.state()

    # ------------------------------------------------------------- finish
    def stop(self, notes=""):
        with self.lock:
            if self.status == "countdown":
                self._cancel_timers()
                self.status = "idle"
                self.cue_fn("skip")
                return self.state()
            if self.status not in ("recording", "paused"):
                raise ValueError("no recording in progress")
            self.status = "idle"
            rec = dict(self.current)
            rec["end_ns"] = self.clock()
            rec["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            rec["duration_actual_s"] = round(self._elapsed_ns() / 1e9, 2)
            rec["paused_intervals"] = list(self.paused_intervals)
            rec["status"] = "done"
            if notes:
                rec["notes"] = notes
            self._write_trial(rec)
            self.done.append(rec)
            if rec["trial_id"] == "E-SESSION":
                self.e_phases = []
            self.current = None
            self.cue_fn("stop")
            self._save_manifest()
            return self.state()

    def skip(self, reason=""):
        """Skip the armed or in-progress trial without data: journaled as
        skipped so it counts as finished (repeat() can resurrect it)."""
        with self.lock:
            self._cancel_timers()
            skipped = self.current
            self.current = None
            self.status = "idle"
            if skipped is not None:
                rec = dict(skipped, status="skipped", skip_reason=reason,
                           end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()))
                rec.pop("start_ns", None)
                self._write_trial(rec)
                self.done.append(rec)
                if rec["trial_id"] == "E-SESSION":
                    self.e_phases = []
                self._save_manifest()
            self.cue_fn("skip")
            return self.state()

    def abort(self, reason=""):
        """Abort: stop the trial, mark aborted with reason. Raw data recorded
        so far is preserved (the record carries start/end timestamps for the
        collector journal join); the trial can be repeated later."""
        with self.lock:
            self._cancel_timers()
            aborted = self.current
            if aborted is None:
                self.status = "idle"
                return self.state()
            self.status = "idle"
            rec = dict(aborted)
            if "start_ns" in rec:
                rec["end_ns"] = self.clock()
                rec["duration_actual_s"] = round(self._elapsed_ns() / 1e9, 2)
            rec["status"] = "aborted"
            rec["abort_reason"] = reason
            rec["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._write_trial(rec)
            self.done.append(rec)
            self.current = None
            self.cue_fn("skip")
            self._save_manifest()
            return self.state()

    def repeat(self):
        """Clone the last finished/aborted trial; inherits its split (no
        near-duplicate leakage across partitions)."""
        with self.lock:
            if self.status != "idle":
                raise ValueError("finish or abort the current trial first")
            if not self.done:
                raise ValueError("nothing to repeat yet")
            src = self.done[-1]
            if src["trial_id"] == "E-SESSION":
                raise ValueError("Block E is a single continuous session")
            keep = ("instruction", "setup", "labels", "planned",
                    "annotations_expected", "health_required", "blind",
                    "split", "duration_s")
            clone = {k: v for k, v in src.items() if k in keep}
            base = src.get("repeat_of") or src["trial_id"]
            n = 1
            existing = ({t["trial_id"] for t in self.queue}
                        | {t["trial_id"] for t in self.done})
            while f"{base}r{n}" in existing:
                n += 1
            clone["trial_id"] = f"{base}r{n}"
            clone["repeat_of"] = base
            self.queue.insert(0, clone)
            self.current = self.queue.pop(0)
            return self.state()

    # ------------------------------------------------------------- blind (G)
    def reveal(self, trial_id):
        """Delayed reveal for a blind trial: flips sealed->revealed. The
        app layer logs the reveal event; predictions stay out of the journal
        either way."""
        with self.lock:
            for rec in self.done:
                if rec["trial_id"] == trial_id and rec.get("blind"):
                    rec["sealed"] = False
                    rec["revealed_utc"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    self._save_manifest()
                    return dict(rec)
            raise ValueError(f"no sealed blind trial {trial_id}")

    # ------------------------------------------------------------- readiness
    def readiness(self, registry=None, room_ok=None, disk_min_gb=2.0):
        """Aggregated pre-flight checklist. Each check: id, ok, required,
        detail. Failure-experiment blocks must be runnable with sensor
        failures, so health is advisory here (the per-trial gate enforces it
        where the plan requires)."""
        checks = []
        ok_health, report = self.health_fn()
        checks.append({"id": "sensors", "ok": ok_health, "required": False,
                       "detail": report,
                       "hint": "required per trial unless the block waives it"})
        n_supported = None
        if registry is not None:
            st = registry.state()
            n_supported = st["n_supported"]
            checks.append({"id": "devices_enrolled",
                           "ok": st["n_enrolled"] >= 1, "required": True,
                           "detail": st["n_enrolled"],
                           "hint": "enroll at least one device (Block B/C/D)"})
            checks.append({"id": "devices_compatible",
                           "ok": n_supported >= 1, "required": False,
                           "detail": n_supported,
                           "hint": "unsupported devices are recorded, not hidden"})
        checks.append({"id": "room_config",
                       "ok": bool(room_ok if room_ok is not None
                                  else self.meta.get("room")),
                       "required": True,
                       "detail": self.meta.get("room"),
                       "hint": "enter room dimensions + sensor positions"})
        checks.append({"id": "participants",
                       "ok": bool(self.meta.get("participants")),
                       "required": True,
                       "detail": list(self.meta.get("participants") or {}),
                       "hint": "assign P1..P3 (pseudonymous only)"})
        usage = shutil.disk_usage(self.folder)
        free_gb = usage.free / 1e9
        checks.append({"id": "disk", "ok": free_gb >= disk_min_gb,
                       "required": True, "detail": round(free_gb, 1),
                       "hint": f"need >= {disk_min_gb} GB free"})
        checks.append({"id": "acquisition_dir",
                       "ok": bool(self.meta.get("acquisition_dir")),
                       "required": False, "detail": self.meta.get("acquisition_dir"),
                       "hint": "set to join trials to raw streams"})
        return {"schema": "phantom-hdi-readiness-v1", "checks": checks,
                "ready": all(c["ok"] for c in checks if c["required"]),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def disk(self):
        usage = shutil.disk_usage(self.folder)
        return {"free_gb": round(usage.free / 1e9, 2),
                "used_gb": round(usage.used / 1e9, 2),
                "total_gb": round(usage.total / 1e9, 2)}

    # ------------------------------------------------------------- manifest
    def _manifest(self):
        trials = []
        if os.path.exists(self.trials_path):
            with open(self.trials_path) as fh:
                for line in fh:
                    try:
                        trials.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        by_block = {}
        for t in trials:
            blk = t["trial_id"][0] if t["trial_id"] != "E-SESSION" else "E"
            by_block.setdefault(blk, {"done": 0, "aborted": 0, "skipped": 0})
            by_block[blk][t.get("status", "done")] = \
                by_block[blk].get(t.get("status", "done"), 0) + 1
        return {"schema": SCHEMA,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "plan_schema": self.plan_doc["schema"],
                "room": self.meta.get("room"),
                "participants": self.meta.get("participants"),
                "sensors": self.meta.get("sensors"),
                "topology": self.meta.get("topology"),
                "acquisition_dir": self.meta.get("acquisition_dir"),
                "trials": trials, "trial_count": len(trials),
                "by_block": by_block,
                "splits": {s: sum(1 for t in trials if t.get("split") == s)
                           for s in hdi_plan.SPLITS},
                "sealed": sum(1 for t in trials
                              if t.get("blind") and t.get("sealed", True))}

    def _save_manifest(self):
        tmp = self.manifest_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self._manifest(), fh, indent=1)
        os.replace(tmp, self.manifest_path)

    def _cancel_timers(self, keep_cues=False):
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if not keep_cues:
            for t in self._cue_timers:
                t.cancel()
            self._cue_timers = []

    # ------------------------------------------------------------- state
    def state(self):
        with self.lock:
            countdown = None
            if self.status == "countdown" and self.countdown_end_ns:
                countdown = max(0.0, (self.countdown_end_ns - self.clock()) / 1e9)
            cur = None
            remaining_s = None
            if self.current is not None:
                cur = {k: v for k, v in self.current.items()
                       if k not in ("start_ns", "end_ns")}
                if cur.get("blind") and cur.get("sealed", True):
                    cur["truth"] = "<sealed>"
                if self.status in ("recording", "paused") and \
                        self.current.get("duration_s"):
                    remaining_s = max(
                        0.0, self.current["duration_s"] - self._elapsed_ns() / 1e9)
            return {"schema": SCHEMA, "status": self.status,
                    "countdown_s": None if countdown is None else round(countdown, 1),
                    "current": cur, "remaining_s":
                        None if remaining_s is None else round(remaining_s, 1),
                    "health": self.health_report, "meta": dict(self.meta),
                    "remaining": len(self.queue)
                        + (1 if self.e_phases else 0),
                    "completed": len(self.done),
                    "e_phases_pending": len(self.e_phases),
                    "disk": self.disk(),
                    "next_up": [{"trial_id": t["trial_id"],
                                 "duration_s": t.get("duration_s"),
                                 "instruction": t.get("instruction"),
                                 "blind": t.get("blind", False),
                                 "split": t.get("split")}
                                for t in self.queue[:6]]}
