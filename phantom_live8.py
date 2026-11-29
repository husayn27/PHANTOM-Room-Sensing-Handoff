"""Phase 8 adaptive fusion dashboard: live sensors or recorded-trial replay. Exploratory, within-session.

LIVE mode tails the existing collector's hash-chained journals read-only. It never opens a serial port and
never writes into the source or the recordings. REPLAY mode plays accepted phase 7 trials through the same
engine using experts that never saw the replayed trial: the held-out-block experts for static trials and the
final experts for event trials (no model was trained on events). Simulated failures modify in-memory copies
only and are labeled SIMULATED in every output.
"""
import argparse
import bisect
from collections import deque
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import resource
import secrets
import signal
import sys
import threading
import time
import zlib

import numpy as np

import phantom_adaptive as A
from phantom_five import RATES, packets
from phantom_recording import ZERO, encode, write_new

STEP_NS = A.STEP_NS
GRAPH_S = 30
HISTORY = 150
BUFFER_S = 60
LOOKBACK_NS = A.SPAN_NS+500_000_000
BACKFILL_BYTES = 6_000_000
SIM_SENSORS = A.EXPERTS+A.CONTEXT
CSI_DROPS = (0., .3, .5)
SPEEDS = (1., 2., 4.)
HERE = Path(__file__).resolve().parent
PHASE7_RUN = HERE/"experiments"/"phase7-prelim-20261128"/"run-02"
EVAL_SCENARIOS = ("recorded", "sim_radar1_blind", "sim_radar2_blind", "sim_radar1_missing", "sim_radar2_missing",
                  "sim_radars_missing", "sim_csi_missing", "sim_csi_drop_50", "sim_context_missing")
EVAL_METHODS = ("p7_dual_cnn", "p7_full_rf", "adaptive")


def dropped(point, fraction):
    """Deterministic per-packet drop so the same packet stays dropped across overlapping windows."""
    key = point.get("source_sha256") or f"{point['host_ns']}:{point.get('sequence')}"
    return zlib.crc32(key.encode())/2**32 < fraction


def simulate(points, sim):
    out = {s: list(points.get(s, [])) for s in RATES}
    for s in sim["missing"]:
        out[s] = []
    if sim["csi_drop"]:
        out["csi1"] = [p for p in out["csi1"] if not dropped(p, sim["csi_drop"])]
    return out


def blind(trial, sensor, empty):
    """SIMULATED: one radar stream replaced by its same-block empty-room recording, looped and time-shifted."""
    span = empty["end_ns"]-empty["start_ns"]
    out, k = [], 0
    while trial["start_ns"]+k*span < trial["end_ns"]:
        shift = trial["start_ns"]-empty["start_ns"]+k*span
        out += [dict(p, host_ns=p["host_ns"]+shift) for p in empty["points"][sensor]
                if trial["start_ns"] <= p["host_ns"]+shift < trial["end_ns"]]
        k += 1
    return out


def sim_descriptions(sim):
    out = [f"SIMULATED: {A.LABELS[s]} stream removed" for s in sim["missing"]]
    if sim["csi_drop"]:
        out.append(f"SIMULATED: {sim['csi_drop']:.0%} of CSI packets dropped")
    if sim["blind"]:
        out.append(f"SIMULATED: {A.LABELS[sim['blind']]} replaced by its same-block empty-room recording "
                   "(person outside that radar's coverage)")
    return out


def reference(trial, end_ns):
    """Replay reference for the 4 s window ending at end_ns, or None where no reference applies."""
    import phantom_five_prelim as P7
    hi = (end_ns-trial["start_ns"])/1e9
    lo, guard = hi-A.WINDOW_NS/1e9, P7.GUARD_NS/1e9
    if trial["activity"] == "ENTRY_EXIT":
        for truth, a, b in P7.ENTRY_EXIT_REFERENCE:
            if a <= lo and hi <= b:
                return dict(label=None, occupancy=truth, basis="Planned cue times, not measured crossings")
        return None
    if lo < guard or hi > trial["duration_s"]-guard:
        return None
    if trial["kind"] == "static":
        return dict(label=trial["label"], occupancy=A.occupancy(trial["label"]), basis="Static trial label")
    return dict(label=None, occupancy="OCCUPIED" if trial["count"] else "VACANT",
                basis="Declared people count during the disturbance trial")


def model_set_for(trial):
    return f"holdout-B{trial['block']:02}" if trial["kind"] == "static" else "final"


def memory():
    try:
        with open("/proc/self/statm") as f:
            return dict(mb=int(f.read().split()[1])*os.sysconf("SC_PAGE_SIZE")/1e6, kind="current RSS")
    except OSError:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(mb=peak/(1e6 if sys.platform == "darwin" else 1e3), kind="peak RSS")


def stats(values):
    v = list(values)
    return dict(last=v[-1], median=float(np.median(v)), p95=float(np.percentile(v, 95)), n=len(v)) if v else None


def rounded(values, digits=3):
    return [None if v is None else round(float(v), digits) for v in values]


def series(points, now_ns, ref, span_s=GRAPH_S):
    """Display series for the last span_s seconds; times are seconds relative to now."""
    lo = now_ns-int(span_s*1e9)
    w = {s: [p for p in points.get(s, []) if lo < p["host_ns"] <= now_ns and p["values"] is not None] for s in RATES}
    t = {s: rounded([(p["host_ns"]-now_ns)/1e9 for p in w[s]], 2) for s in RATES}
    out = {}
    for r in A.RADARS:
        v = [p["values"] for p in w[r]]
        out[r] = dict(t=t[r], moving=[x["moving_energy"] for x in v], stationary=[x["stationary_energy"] for x in v],
                      presence=[int(bool(x["reported_presence"])) for x in v])
    motion = []
    if w["csi1"]:
        a = np.array([p["values"]["spectrum"] for p in w["csi1"]], dtype=float)
        n = a/np.maximum(a.mean(1, keepdims=True), 1e-6)
        c = n-n.mean(1, keepdims=True)
        norms = np.linalg.norm(c, axis=1)
        corr = (c[1:]*c[:-1]).sum(1)/np.maximum(norms[1:]*norms[:-1], 1e-12)
        motion = [None]+(1-corr).tolist()
    out["csi1"] = dict(t=t["csi1"], motion=rounded(motion, 4), rssi=[p["values"]["rssi"] for p in w["csi1"]])
    acc = np.array([p["values"]["xyz_m_s2"] for p in w["accelerometer1"]], dtype=float).reshape(-1, 3)
    g = np.asarray(ref["gravity_m_s2"], dtype=float)
    cos = acc@g/np.maximum(np.linalg.norm(acc, axis=1)*np.linalg.norm(g), 1e-9)
    out["accelerometer1"] = dict(t=t["accelerometer1"], magnitude=rounded(np.linalg.norm(acc, axis=1), 4),
                                 tilt_deg=rounded(np.degrees(np.arccos(np.clip(cos, -1, 1))), 2))
    out["light1"] = dict(t=t["light1"], adc=[p["values"]["adc_raw"] for p in w["light1"]],
                         dark_threshold=A.FUSION["light_dark"]*ref["light_adc"])
    return out


def evaluation_summary(path):
    """Compact offline numbers from the phase 8 run for display; nothing is recomputed here."""
    if not Path(path).is_file():
        return None
    r = json.loads(Path(path).read_text())
    rows = []
    for name in EVAL_SCENARIOS:
        if name not in r["static"]:
            continue
        rows.append(dict(scenario=name, simulated=r["scenarios"][name]["simulated"],
                         description=r["scenarios"][name]["description"],
                         methods={m: {k: r["static"][name][m][k] for k in
                                      ("macro_f1", "occupancy_accuracy", "false_empty_rate", "unknown_rate")}
                                  for m in EVAL_METHODS}))
    events = []
    for e in r["events"]:
        if e["scenario"] != "recorded":
            continue
        if "occupancy_agreement" in e:
            events.append(dict(recording_id=e["recording_id"], reference=e["reference"], windows=e["windows"],
                               agreement={m: e["occupancy_agreement"][m] for m in ("p7_dual_cnn", "adaptive")}))
        else:
            for ph in e["phases"]:
                events.append(dict(recording_id=e["recording_id"], reference=ph["reference"],
                                   interval_s=ph["interval_s"], windows=ph["windows"],
                                   agreement={m: ph["agreement"][m] for m in ("p7_dual_cnn", "adaptive")}))
    return dict(run=str(Path(path).parent), status=r["status"], caveat=r["caveat"], exploratory=r["exploratory"],
                static=rows, events=events, latency_ms=r["latency"]["median_ms"], latency_host=r["latency"]["host"],
                csi_variant=r["csi_variant_selection"]["selected"],
                windows=r["static"]["recorded"]["adaptive"]["n"],
                basis="Leave-one-block-out static windows; sim_* rows are SIMULATED failures applied to recorded data")


class JournalTail:
    """Read-only follower of one collector journal, verifying the hash chain forward from the attach point."""

    def __init__(self, path, board, sink, done, backfill=BACKFILL_BYTES):
        self.path, self.board, self.sink, self.done, self.backfill = Path(path), board, sink, done, backfill
        self.verified_from = None
        self.entries = 0
        self.caught_up = False
        self.error = None

    def run(self):
        try:
            with self.path.open("rb") as f:
                size = f.seek(0, os.SEEK_END)
                start = max(0, size-self.backfill)
                f.seek(start)
                if start:
                    f.readline()
                index, previous = (0, ZERO) if not start else (None, None)
                while not self.done.is_set():
                    position = f.tell()
                    line = f.readline(262145)
                    if len(line) > 262144:
                        raise ValueError("Oversized source journal entry")
                    if not line.endswith(b"\n"):
                        f.seek(position)
                        self.caught_up = True
                        self.done.wait(.025)
                        continue
                    e = json.loads(line)
                    digest = e.pop("sha256")
                    if hashlib.sha256(encode(e).encode()).hexdigest() != digest:
                        raise ValueError("Source journal entry digest mismatch")
                    if index is not None and (e["index"] != index or e["previous"] != previous):
                        raise ValueError("Source journal chain broken")
                    if self.verified_from is None:
                        self.verified_from = e["index"]
                    index, previous = e["index"]+1, digest
                    e["sha256"] = digest
                    self.entries += 1
                    self.sink(self.board, e)
        except Exception as exc:
            self.error = str(exc)

    def status(self):
        return dict(verified_from_index=self.verified_from, entries_verified=self.entries,
                    caught_up=self.caught_up, error=self.error)


class Live8:
    def __init__(self, engines, deployment, trials=(), baseline=None, source=None, evaluation=None,
                 clock=time.monotonic_ns, interval_s=1., backfill=BACKFILL_BYTES, mode=None, trial=None):
        if "final" not in engines:
            raise ValueError("Final experts required")
        self.engines, self.deployment, self.baseline, self.evaluation = engines, deployment, baseline, evaluation
        self.trials = {t["recording_id"]: t for t in trials}
        self.empties = {t["block"]: t for t in trials if t["kind"] == "static" and t["label"] == "EMPTY"}
        self.clock, self.interval_ns = clock, int(interval_s*1e9)
        self.lock = threading.RLock()
        self.done = threading.Event()
        self.threads = []
        self.buffers = {s: deque(maxlen=int(BUFFER_S*r*1.5)) for s, r in RATES.items()}
        self.source = Path(source).resolve() if source else None
        self.tails = {}
        if self.source:
            parent = json.loads((self.source/"session.json").read_text())
            if parent.get("schema") != "phantom-radar-pair-v1" or not parent.get("peripherals_wiring_operator_confirmed"):
                raise ValueError("Verified five-stream paired source required")
            self.tails = {b: JournalTail(self.source/b/"events.jsonl", b, self.accept, self.done, backfill)
                          for b in A.RADARS}
        self.source_errors = {}
        self.links = {b: dict(state=None, state_ns=None, fault=None, fault_ns=None, packet_ns=None) for b in self.tails}
        self.sim = dict(missing=[], csi_drop=0., blind=None)
        self.cpu = deque(maxlen=30)
        self.perf = dict(engine=deque(maxlen=60), baseline=deque(maxlen=60), tick=deque(maxlen=60))
        self.generation = 0
        self.error = None
        if mode is None:
            mode = "LIVE" if self.source else "REPLAY"
        if mode == "LIVE":
            self.set_live()
        else:
            self.set_replay(trial or self.default_trial(), 1.)

    def default_trial(self):
        if not self.trials:
            raise ValueError("No recorded trials available for replay")
        events = [k for k, t in self.trials.items() if t["activity"] == "ENVIRONMENT"]
        return sorted(events)[0] if events else sorted(self.trials)[0]

    def reset(self):
        self.generation += 1
        self.result = None
        self.history = deque(maxlen=HISTORY)
        self.tally = dict(windows=0, adaptive=0, baseline=0, class_windows=0, adaptive_class=0, baseline_class=0,
                          adaptive_unknown=0, baseline_unknown=0)
        self.last_end = None

    def set_live(self):
        if not self.source:
            raise ValueError("No live source configured; start with --source")
        self.mode, self.replay = "LIVE", None
        self.sim["blind"] = None
        self.engine = self.engines["final"]
        self.reset()

    def set_replay(self, recording_id, speed):
        if recording_id not in self.trials:
            raise ValueError("Unknown recorded trial")
        if speed not in SPEEDS:
            raise ValueError("Unsupported replay speed")
        trial = self.trials[recording_id]
        name = model_set_for(trial)
        if name not in self.engines:
            raise ValueError("Replay experts unavailable: "+name)
        self.mode, self.engine = "REPLAY", self.engines[name]
        if self.sim["blind"] and trial["block"] not in self.empties:
            self.sim["blind"] = None
        self.replay = dict(trial=trial, model_set=name, speed=speed, paused=False, anchor=self.clock(), offset=0,
                           cycle=0, previous=None)
        self.prepare_replay()
        self.reset()

    def prepare_replay(self):
        trial = self.replay["trial"]
        pts = dict(trial["points"])
        if self.sim["blind"]:
            pts[self.sim["blind"]] = blind(trial, self.sim["blind"], self.empties[trial["block"]])
        self.replay["points"] = pts
        self.replay["times"] = {s: [p["host_ns"] for p in v] for s, v in pts.items()}

    def accept(self, board, e):
        p = e["payload"]
        with self.lock:
            if p.get("host_ns", 0) > self.clock()+1_000_000_000:
                self.source_errors[board] = "Source monotonic clock is incompatible"
                return
            if e["kind"] == "segment" or (e["kind"] == "connection" and p.get("state") == "connected"):
                for sid, buf in self.buffers.items():
                    if sid == board or (board == "radar2" and sid in ("csi1", "accelerometer1", "light1")):
                        buf.clear()
            if e["kind"] == "stop":
                self.source_errors[board] = "Source collector stopped"
            link = self.links[board]
            if e["kind"] == "connection":
                link.update(state=p.get("state"), state_ns=p.get("host_ns"))
            if e["kind"] in ("fault", "peripheral_fault", "segment") and p.get("reason"):
                link.update(fault=p["reason"], fault_ns=p.get("host_ns"))
            for point in packets(board, e):
                self.buffers[point["sensor"]].append(point)
                link["packet_ns"] = point["host_ns"]

    def launch(self):
        for tail in self.tails.values():
            t = threading.Thread(target=tail.run, daemon=True)
            self.threads.append(t)
            t.start()
        t = threading.Thread(target=self.loop, daemon=True)
        self.threads.append(t)
        t.start()

    def loop(self):
        while not self.done.wait(.1):
            try:
                self.decide_once()
                self.error = None
            except Exception as exc:
                with self.lock:
                    self.error = f"{type(exc).__name__}: {exc}"

    def now(self):
        """Data-time now: host monotonic in LIVE, trial timeline position in REPLAY. Call with the lock held."""
        if self.mode == "LIVE":
            return self.clock()
        r, trial = self.replay, self.replay["trial"]
        elapsed = r["offset"]+(0 if r["paused"] else (self.clock()-r["anchor"])*r["speed"])
        span = trial["end_ns"]-trial["start_ns"]
        cycle = int(elapsed//span)
        if cycle != r["cycle"]:
            r["cycle"], r["previous"] = cycle, dict(self.tally)
            self.reset()
        return trial["start_ns"]+int(elapsed % span)

    def window_points(self, end_ns, span_ns):
        if self.mode == "LIVE":
            return {s: [p for p in buf if end_ns-span_ns <= p["host_ns"] <= end_ns] for s, buf in self.buffers.items()}
        r = self.replay
        return {s: r["points"][s][bisect.bisect_left(r["times"][s], end_ns-span_ns):
                                  bisect.bisect_right(r["times"][s], end_ns)] for s in RATES}

    def decide_once(self):
        with self.lock:
            now = self.now()
            if self.mode == "LIVE":
                end = (now//STEP_NS-1)*STEP_NS
            else:
                start = self.replay["trial"]["start_ns"]
                end = start+(now-start)//STEP_NS*STEP_NS
            if self.last_end is not None and end-self.last_end < self.interval_ns:
                return
            generation, engine, sim, mode = self.generation, self.engine, dict(self.sim), self.mode
            trial = self.replay["trial"] if self.replay else None
            raw = self.window_points(end, LOOKBACK_NS)
            if len(self.cpu) == 0 or time.monotonic()-self.cpu[-1][0] >= 1:
                self.cpu.append((time.monotonic(), time.process_time()))
        tick = time.perf_counter()
        pts = simulate(raw, sim)
        mask = set(sim["missing"])
        t0 = time.perf_counter()
        ev = engine.evidence(pts, end, mask)
        out = engine.decide(ev, "adaptive")
        engine_ms = (time.perf_counter()-t0)*1000
        strategies = {s: engine.decide(ev, s) for s in A.STRATEGIES if s != "adaptive"}
        out.update(compute_ms=engine_ms, window_end_ns=end, status=A.STATUS, caveat=A.CAVEAT,
                   simulated_mask=sorted(mask), **engine.info)
        base, base_ms = None, None
        if self.baseline:
            t0 = time.perf_counter()
            try:
                b = self.baseline.predict(pts, end)
                base = {k: b[k] for k in ("label", "occupancy", "confidence", "probabilities", "low_confidence",
                                          "reason", "radar_agreement", "model", "status")}
            except Exception as exc:
                base = dict(label="UNKNOWN", occupancy="UNKNOWN", confidence=None, reason="Phase 7 model error: "+str(exc))
            base_ms = (time.perf_counter()-t0)*1000
            base["compute_ms"] = base_ms
            base["in_sample"] = bool(trial and trial["recording_id"] in self.baseline.info["training_trials"])
        ref = reference(trial, end) if trial else None
        tick_ms = (time.perf_counter()-tick)*1000
        with self.lock:
            if generation != self.generation or mode != self.mode:
                return
            self.last_end = end
            self.result = dict(adaptive=out, baseline=base, reference=ref,
                               strategies={s: dict(label=d["label"], occupancy=d["occupancy"], basis=d["basis"],
                                                   confidence=d["confidence"]) for s, d in strategies.items()})
            self.history.append(dict(t=end, occupancy=out["occupancy"], label=out["label"],
                                     reliability=out["reliability"], mode=out["mode"],
                                     disagree=out["disagreement"]["radars"],
                                     baseline=base["occupancy"] if base else None,
                                     reference=ref["occupancy"] if ref else None))
            self.perf["engine"].append(engine_ms)
            self.perf["tick"].append(tick_ms)
            if base_ms is not None:
                self.perf["baseline"].append(base_ms)
            if ref:
                t = self.tally
                t["windows"] += 1
                t["adaptive"] += out["occupancy"] == ref["occupancy"]
                t["adaptive_unknown"] += out["occupancy"] == "UNKNOWN"
                if base:
                    t["baseline"] += base["occupancy"] == ref["occupancy"]
                    t["baseline_unknown"] += base["occupancy"] == "UNKNOWN"
                if ref["label"]:
                    t["class_windows"] += 1
                    t["adaptive_class"] += out["label"] == ref["label"]
                    if base:
                        t["baseline_class"] += base["label"] == ref["label"]

    def action(self, name, body):
        with self.lock:
            if name == "mode":
                if body.get("mode") == "LIVE":
                    self.set_live()
                elif body.get("mode") == "REPLAY":
                    self.set_replay(body.get("trial"), float(body.get("speed", 1)))
                else:
                    raise ValueError("Mode must be LIVE or REPLAY")
            elif name == "pause":
                if self.mode != "REPLAY":
                    raise ValueError("Pause applies to replay only")
                r, paused = self.replay, body.get("paused") is True
                if paused and not r["paused"]:
                    r["offset"] += (self.clock()-r["anchor"])*r["speed"]
                elif not paused and r["paused"]:
                    r["anchor"] = self.clock()
                r["paused"] = paused
            elif name == "simulate":
                missing = body.get("missing", [])
                if not isinstance(missing, list) or not set(missing) <= set(SIM_SENSORS) or len(set(missing)) != len(missing):
                    raise ValueError("Simulated missing sensors must be a subset of "+", ".join(SIM_SENSORS))
                drop = body.get("csi_drop", 0)
                if isinstance(drop, bool) or not isinstance(drop, (int, float)) or float(drop) not in CSI_DROPS:
                    raise ValueError("CSI drop must be one of 0, 0.3, 0.5")
                blinded = body.get("blind")
                if blinded not in (None,)+A.RADARS:
                    raise ValueError("Blind radar must be radar1, radar2 or none")
                if blinded and self.mode != "REPLAY":
                    raise ValueError("Blind-radar simulation needs a recorded empty-room stream; use replay mode")
                if blinded and self.replay["trial"]["block"] not in self.empties:
                    raise ValueError("No same-block empty-room recording for this trial")
                self.sim = dict(missing=[s for s in SIM_SENSORS if s in missing], csi_drop=float(drop), blind=blinded)
                if self.mode == "REPLAY":
                    self.prepare_replay()
                self.reset()
            else:
                raise ValueError("Unknown action")
            return self.state()

    def live_health(self, now):
        out = {}
        for s, buf in self.buffers.items():
            recent = sum(1 for p in buf if now-5_000_000_000 < p["host_ns"] <= now and p["values"] is not None)
            out[s] = dict(age_s=(now-buf[-1]["host_ns"])/1e9 if buf else None, rate_hz=recent/5, expected_hz=RATES[s])
        return out

    def state(self):
        with self.lock:
            now = self.now()
            raw = self.window_points(now, int(GRAPH_S*1e9))
            sim = dict(self.sim)
            history = [dict(h, t=round((h["t"]-now)/1e9, 2)) for h in self.history]
            result = self.result
            mode, replay, generation, ref = self.mode, self.replay, self.generation, self.engine.reference
            wall = self.clock()
            health = self.live_health(wall) if self.source else None
            age = lambda ns: None if ns is None else (wall-ns)/1e9
            links = {b: dict(state=v["state"], state_age_s=age(v["state_ns"]), last_fault=v["fault"],
                             fault_age_s=age(v["fault_ns"]), packet_age_s=age(v["packet_ns"]),
                             board="TX board (radar 1)" if b == "radar1" else "RX board (radar 2, CSI, accelerometer, light)")
                     for b, v in self.links.items()}
            perf = {k: stats(v) for k, v in self.perf.items()}
            cpu = ((self.cpu[-1][1]-self.cpu[0][1])/(self.cpu[-1][0]-self.cpu[0][0])
                   if len(self.cpu) > 1 and self.cpu[-1][0] > self.cpu[0][0] else None)
            tally, error = dict(self.tally), self.error
            tails = {b: t.status() for b, t in self.tails.items()}
            source_errors = dict(self.source_errors, **{b: t.error for b, t in self.tails.items() if t.error})
        pts = simulate(raw, sim)
        info = None
        if replay:
            t = replay["trial"]
            info = dict(recording_id=t["recording_id"], activity=t["activity"], block=t["block"], kind=t["kind"],
                        label=t["label"], count=t["count"], notes=t["notes"], duration_s=t["duration_s"],
                        position_s=(now-t["start_ns"])/1e9, speed=replay["speed"], paused=replay["paused"],
                        cycle=replay["cycle"], model_set=replay["model_set"], tally=tally, previous_tally=replay["previous"],
                        in_sample_baseline=bool(self.baseline and t["recording_id"] in self.baseline.info["training_trials"]),
                        experts_basis=("Held-out-block experts: never trained on this block" if t["kind"] == "static"
                                       else "Final experts: trained on static trials only, never on events"))
        decision = result["adaptive"] if result else None
        age = (now-decision["window_end_ns"])/1e9 if decision else None
        if decision and age > 3:
            decision = None
        return dict(
            mode=mode, generation=generation, status=A.STATUS, caveat=A.CAVEAT, error=error,
            decision=decision, decision_age_s=age,
            stale_reason=None if decision else ("Waiting for the first 4 s window" if result is None
                                                 else f"Decision stale ({age:.1f} s old)"),
            baseline=result["baseline"] if result and decision else None,
            reference=result["reference"] if result and decision else None,
            strategies=result["strategies"] if result and decision else None,
            history=history, series=series(pts, now, ref),
            simulation=dict(sim, active=bool(sim["missing"] or sim["csi_drop"] or sim["blind"]),
                            descriptions=sim_descriptions(sim), sensors=list(SIM_SENSORS),
                            csi_drops=list(CSI_DROPS), blind_available=mode == "REPLAY"),
            replay=info, live_available=self.source is not None,
            trials=[dict(recording_id=k, activity=t["activity"], block=t["block"], kind=t["kind"],
                         model_set=model_set_for(t)) for k, t in sorted(self.trials.items())],
            speeds=list(SPEEDS),
            source=dict(path=str(self.source) if self.source else None, tails=tails, errors=source_errors,
                        streams=health, links=links, read_only=True,
                        note="Tails the existing collector journals; no serial port is opened"),
            performance=dict(engine_ms=perf["engine"], baseline_ms=perf["baseline"], tick_ms=perf["tick"],
                             cpu_percent=None if cpu is None else cpu*100, memory=memory(),
                             decision_interval_s=self.interval_ns/1e9, host=A.versions(),
                             threads=threading.active_count()),
            baseline_loaded=self.baseline is not None,
            baseline_info=dict(model=self.baseline.info["model"], status=self.baseline.info["status"],
                               training_trials=len(self.baseline.info["training_trials"])) if self.baseline else None,
            evaluation=self.evaluation,
            deployment=dict(csi_variant=self.deployment["csi_variant"], config=self.deployment["config"],
                            replay_rule=self.deployment["replay_rule"], versions=self.deployment["versions"]))

    def close(self):
        self.done.set()
        for t in self.threads:
            t.join(3)


def create(deployment, recordings=None, source=None, baseline=None, **kw):
    deployment = Path(deployment)
    engine, dep = A.load_engine(deployment, "final")
    engines = {"final": engine}
    for name in dep["model_sets"]:
        if name != "final":
            engines[name] = A.load_engine(deployment, name)[0]
    trials = []
    if recordings:
        import phantom_five_prelim as P7
        trials, _ = P7.catalog(recordings)
    predictor = None
    if baseline:
        from phantom_five_prelim import LivePredictor
        predictor = LivePredictor(baseline)
    return Live8(engines, dep, trials, predictor, source, evaluation_summary(deployment/"results.json"), **kw)


def benchmark(app, output):
    """Replays every trial at full speed through the engine (1 decision per data second); timing only."""
    rows = []
    cpu0, wall0 = time.process_time(), time.perf_counter()
    for rid, trial in sorted(app.trials.items()):
        engine = app.engines[model_set_for(trial)]
        e_ms, b_ms = [], []
        for end in range(trial["start_ns"]+A.WINDOW_NS, trial["end_ns"], 1_000_000_000):
            pts = {s: [p for p in trial["points"][s] if end-LOOKBACK_NS <= p["host_ns"] <= end] for s in RATES}
            t0 = time.perf_counter()
            engine.decide(engine.evidence(pts, end), "adaptive")
            e_ms.append((time.perf_counter()-t0)*1000)
            if app.baseline:
                t0 = time.perf_counter()
                app.baseline.predict(pts, end)
                b_ms.append((time.perf_counter()-t0)*1000)
        rows.append(dict(recording_id=rid, decisions=len(e_ms), engine_ms=stats(e_ms), baseline_ms=stats(b_ms)))
    allv = [r["engine_ms"]["median"] for r in rows]
    wall = time.perf_counter()-wall0
    result = dict(status=A.STATUS, host=A.versions(), platform=sys.platform, trials=rows,
                  engine_median_of_trial_medians_ms=float(np.median(allv)) if allv else None,
                  decisions=sum(r["decisions"] for r in rows), wall_s=wall,
                  cpu_s=time.process_time()-cpu0, memory=memory(),
                  realtime_budget="One decision per second; engine plus optional phase 7 baseline must stay well below 1000 ms",
                  scope="Timing only on recorded trials; no accuracy is computed here")
    write_new(output, result)
    return result


def follow_source(link, app, on_change, period_s=5.):
    """The collector never reuses a folder, so a restart behind a `current` symlink means this tail is stale."""
    while not app.done.wait(period_s):
        if Path(link).resolve() != app.source:
            on_change()
            return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path, help="Phase 8 run folder containing deployment.json")
    p.add_argument("--recordings", type=Path, help="Guided session folder for replay")
    p.add_argument("--source", type=Path, help="Running collector acquisition folder (read-only tail)")
    p.add_argument("--baseline", type=Path, help="Phase 7 deployment shown side by side as the original model")
    p.add_argument("--mode", choices=("LIVE", "REPLAY"))
    p.add_argument("--trial", help="Initial replay recording id")
    p.add_argument("--http-port", type=int, default=8774, help="Served on 127.0.0.1 only; use an SSH tunnel for remote viewing")
    p.add_argument("--interval", type=float, default=1., help="Seconds of data between decisions")
    p.add_argument("--benchmark", type=Path, help="Write a timing benchmark JSON (new file) and exit")
    args = p.parse_args()
    app = create(args.deployment, args.recordings, None if args.benchmark else args.source, args.baseline,
                 interval_s=args.interval, mode="REPLAY" if args.benchmark else args.mode, trial=args.trial)
    if args.benchmark:
        r = benchmark(app, args.benchmark)
        print(json.dumps({k: r[k] for k in ("host", "engine_median_of_trial_medians_ms", "decisions", "wall_s", "memory")}, indent=1))
        return

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    server = None
    try:
        from phantom_studio import handler
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port),
                                     handler(app, secrets.token_hex(24), Path(__file__).with_suffix(".html")))
        server.daemon_threads = True
        app.launch()
        if args.source and args.source.is_symlink():
            def restart():
                print(f"{args.source} now points to a new acquisition; exiting so the service restarts", flush=True)
                os.kill(os.getpid(), signal.SIGTERM)
            threading.Thread(target=follow_source, args=(args.source, app, restart), daemon=True).start()
        print(f"PHANTOM adaptive fusion http://127.0.0.1:{args.http_port} ({app.mode})", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        app.close()


if __name__ == "__main__":
    main()
