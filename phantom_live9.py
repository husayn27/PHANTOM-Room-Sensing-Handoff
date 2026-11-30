"""Phase 9 environmental intelligence dashboard: tracker, events, analytics, health, calibration, spatial view,
supervisor and SIMULATED building automation on top of the phase 8 adaptive engine. Exploratory, within-session.

It reuses the phase 8 service: LIVE mode tails the collector's hash-chained journals read-only and never opens
a serial port; REPLAY plays accepted phase 7 trials with experts that never saw them. Simulations change
in-memory copies only. Only real LIVE events are written, to an append-only hash-chained log in --data.
"""
import argparse
from collections import deque
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import threading
import time

import numpy as np

import phantom_adaptive as A
import phantom_anomaly as N
import phantom_automation as M
import phantom_calibration as C
import phantom_spatial as S
import phantom_spatial10 as SP
import phantom_supervisor as V
import phantom_temporal as T
from phantom_five import RATES
from phantom_live8 import Live8, follow_source, memory, model_set_for, simulate, stats
from phantom_recording import write_new

STATUS = "EXPLORATORY_WITHIN_SESSION"
CAVEAT = ("Exploratory within-session system: one visit, one room, one participant. Tracker timeouts, anomaly "
          "thresholds and supervisor rules were designed on the same recordings they are shown on. Spatial views "
          "are ESTIMATED on an ILLUSTRATIVE layout; automation is SIMULATED. Not independently validated.")
LOOKBACK_NS = 12_000_000_000
HISTORY9 = 600
ZONE_WINDOW_S = 60
HERE = Path(__file__).resolve().parent


def instant_reference(trial, t):
    """Reference at one instant (not a 4 s window): planned cues for entry/exit, labels for other trials."""
    import phantom_five_prelim as P7
    s = (t-trial["start_ns"])/1e9
    if trial["activity"] == "ENTRY_EXIT":
        for truth, a, b in P7.ENTRY_EXIT_REFERENCE:
            if a <= s <= b:
                return dict(occupancy=truth, basis="Planned cue times, not measured crossings")
        return None
    if s < P7.GUARD_NS/1e9 or s > trial["duration_s"]-P7.GUARD_NS/1e9:
        return None
    if trial["kind"] == "static":
        return dict(occupancy=A.occupancy(trial["label"]), basis="Static trial label")
    return dict(occupancy="OCCUPIED" if trial["count"] else "VACANT", basis="Declared people count")


def occupied_like(state):
    return "OCCUPIED" if state in T.ACTIVE else state


class Live9(Live8):
    def __init__(self, engines, deployment, trials=(), source=None, evaluation=None, training=None, room=None,
                 room_path=None, data=None, boundary_rule=False, timescale=None, history=None, interval_s=.4, **kw):
        self.data = Path(data) if data else None
        self.room_path = Path(room_path) if room_path else None
        self.room = S.Room(room)
        static = [t for t in trials if t["kind"] == "static"]
        self.training = training or C.training_baseline(deployment, static)
        self.store = C.Store(self.training, self.data/"calibration" if self.data and source else None)
        self.guide = C.Guide(self.store)
        self.tracker_cfg = dict(boundary_rule=bool(boundary_rule))
        self.supervisor = V.Supervisor()
        self.timescale = timescale
        self.automation = M.Simulator(timescale or ("live" if source else "demo"))
        self.history_summary = history
        self.live_log = T.EventLog(self.data/"events.jsonl" if self.data and source else None)
        self.p9 = None
        self.perf9 = deque(maxlen=60)
        self.perf10 = deque(maxlen=60)
        self.tamper = None
        self.combined_decision = None
        super().__init__(engines, deployment, trials, None, source, evaluation, interval_s=interval_s, **kw)

    def bands(self):
        return {r: v["boundary_bands"] for r, v in self.store.active["radar"].items()}

    def accept(self, board, e):
        # The collector logs "disconnected" again on every retry, so state_ns alone is the latest retry.
        with self.lock:
            before = self.links[board].get("state")
            super().accept(board, e)
            link = self.links[board]
            if e["kind"] == "connection" and (link.get("state") != before or link.get("onset_ns") is None):
                link["onset_ns"] = link.get("state_ns")

    def simulated(self):
        return bool(self.sim["missing"] or self.sim["csi_drop"] or self.sim["blind"] or self.tamper)

    def window_points(self, end_ns, span_ns):
        pts = super().window_points(end_ns, span_ns)
        if self.tamper and self.tamper["start_ns"] is not None:
            pts = N.tamper(pts, self.tamper["kind"], self.tamper["start_ns"])
        return pts

    def reset(self):
        if self.tamper:
            self.tamper["start_ns"] = None
        super().reset()
        self.combined_decision = None
        self.tracker = T.Tracker(self.tracker_cfg, self.bands())
        self.stable = SP.SpatialTracker(self.room, bands=self.bands())
        self.zone_log = SP.ZoneLog(ZONE_WINDOW_S)
        self.monitor = N.Monitor(self.training, self.store.active)
        live = getattr(self, "mode", None) == "LIVE"
        self.supervisor.reset()
        self.automation.set_timescale(self.timescale or ("live" if live else "demo"))
        self.automation.reset()
        self.analytics = T.Analytics(time.time_ns()-time.monotonic_ns() if live else None)
        self.log = self.live_log if live else T.EventLog(None)
        self.history9 = deque(maxlen=HISTORY9)
        self.tally9 = dict(instants=0, tracker=0, phase8=0)
        g = getattr(self, "guide", None)
        # A finished capture is self-contained, so it survives a replay loop; an unfinished one cannot.
        if g and (g.state in ("WAITING", "CAPTURING") or g.state != "IDLE" and g.source != self.calibration_source()):
            g.cancel("The replay restarted or the data source changed during calibration; start again")
        self.p9 = None

    def calibration_source(self):
        if getattr(self, "replay", None):
            return dict(kind="replay", detail=self.replay["trial"]["recording_id"])
        return dict(kind="live", detail=str(self.source))

    def record(self, kind, payload, persist):
        e = dict(payload, source=kind, mode=self.mode, simulated=bool(payload.get("simulated")) or self.simulated())
        if self.replay:
            e["replay"] = self.replay["trial"]["recording_id"]
        self.log.append(e, persist and self.mode == "LIVE" and not e["simulated"])

    def route_decision(self, out, pts, end, mask, engine):
        """Decision-routing hook called with the combined engine's decision.

        The base class always keeps the combined decision. Applications that
        support independent modality pipelines override this to re-route the
        decision consumed by the tracker, monitor, guide, supervisor, automation
        and history. The combined engine's decision stays available as
        self.combined_decision regardless of routing.
        """
        return out

    def decide_once(self):
        with self.lock:
            now = self.now()
            if self.mode == "LIVE":
                end = (now//A.STEP_NS-1)*A.STEP_NS
            else:
                start = self.replay["trial"]["start_ns"]
                end = start+(now-start)//A.STEP_NS*A.STEP_NS
            if self.last_end is not None and end-self.last_end < self.interval_ns:
                return
            generation, engine, sim, mode = self.generation, self.engine, dict(self.sim), self.mode
            trial = self.replay["trial"] if self.replay else None
            if self.tamper and self.tamper["start_ns"] is None:
                self.tamper["start_ns"] = end
            faked = {N.TAMPERS[self.tamper["kind"]][0]} if self.tamper else set()
            raw = self.window_points(end, LOOKBACK_NS)
            links = {b: dict(v, board="TX board" if b == "radar1" else "RX board") for b, v in self.links.items()}
            excluded = self.supervisor.mask()
            if len(self.cpu) == 0 or time.monotonic()-self.cpu[-1][0] >= 1:
                self.cpu.append((time.monotonic(), time.process_time()))
        tick = time.perf_counter()
        pts = simulate(raw, sim)
        mask = set(sim["missing"])
        t0 = time.perf_counter()
        ev = engine.evidence(pts, end, mask)
        if "csi1" in excluded and any(ev["experts"][r]["p"] is not None for r in A.RADARS):
            ev["experts"]["csi1"] = dict(p=None, info=ev["experts"]["csi1"]["info"],
                                         reason="Excluded by the supervisor: CSI distribution shift")
        out = engine.decide(ev, "adaptive")
        engine_ms = (time.perf_counter()-t0)*1000
        out.update(compute_ms=engine_ms, window_end_ns=end, status=A.STATUS, caveat=A.CAVEAT,
                   simulated_mask=sorted(mask), **engine.info)
        # Decision routing hook. The base class keeps the combined engine's decision;
        # applications may re-route to an independent modality pipeline. The combined
        # engine's untouched decision remains available as self.combined_decision.
        with self.lock:
            self.combined_decision = dict(out)
        out = self.route_decision(out, pts, end, mask, engine)
        dyn = T.dynamics(pts, end, self.tracker.cfg, mask)
        ref = instant_reference(trial, end) if trial else None
        with self.lock:
            if generation != self.generation or mode != self.mode:
                return
            t1 = time.perf_counter()
            self.last_end = end
            track = self.tracker.update(end, out if out["occupancy"] != "UNKNOWN" else None, dyn, mask)
            anomalies = self.monitor.update(end, pts, out, track, links if mode == "LIVE" else None, mask, faked)
            fetch = (lambda a, b: simulate(self.window_points(b, b-a+1), sim))
            before = self.guide.state
            self.guide.tick(end, out, fetch, self.training)
            calib = dict(active=self.store.active, guide=self.guide.state)
            sup = self.supervisor.assess(end, out, track, anomalies, calib, mode)
            auto = self.automation.update(end, track, out, anomalies, sup)
            self.analytics.add(track)
            for e in track["events"]:
                self.record("tracker", e, True)
            for e in anomalies["events"]:
                if e["severity"] != "info":
                    self.record("anomaly", e, True)
            for e in sup["new_actions"]:
                self.record("supervisor", dict(e, kind=e["action"]), True)
            for e in auto["new_commands"]:
                self.record("automation", dict(e, kind="COMMAND"), True)
            if before != self.guide.state and self.guide.state in ("REVIEW", "FAILED"):
                self.record("calibration", dict(kind="CAPTURE_"+self.guide.state, t_ns=int(end),
                                                passed=self.guide.state == "REVIEW"), True)
            estimate = self.room.estimate(track["radars"]) if track["state"] in T.ACTIVE else None
            self.p9 = dict(track=track, anomalies=anomalies, supervisor=sup, automation=auto, estimate=estimate,
                           reference=ref)
            self.result = dict(adaptive=out, baseline=None, reference=None, strategies=None)
            self.history.append(dict(t=end, occupancy=out["occupancy"], label=out["label"], reliability=out["reliability"],
                                     mode=out["mode"], disagree=out["disagreement"]["radars"], baseline=None,
                                     reference=ref["occupancy"] if ref else None))
            self.history9.append(dict(t=end, state=track["state"], phase8=out["occupancy"], reliability=sup["reliability"],
                                      reference=ref["occupancy"] if ref else None, partial=track["partial_exit"],
                                      events=[e["kind"] for e in track["events"]]))
            if ref:
                self.tally9["instants"] += 1
                self.tally9["tracker"] += occupied_like(track["state"]) == ref["occupancy"]
                self.tally9["phase8"] += out["occupancy"] == ref["occupancy"]
            self.perf["engine"].append(engine_ms)
            self.perf9.append((time.perf_counter()-t1)*1000+(t0-tick)*1000)
            t2 = time.perf_counter()
            roles = {r: None if d is None else dict(engaged=d["engaged"], clear=bool(dyn.get(r) and dyn[r]["clear"]))
                     for r, d in track["radars"].items()}
            est10 = self.stable.update(end, pts, out["label"], track["state"], mask, roles, track["state"] in T.ACTIVE)
            self.p9["estimate10"] = est10
            self.zone_log.add(end, SP.raw_label(estimate), None if est10 is None else tuple(est10["zone"]),
                              self.stable.mode)
            self.perf10.append((time.perf_counter()-t2)*1000)
            self.perf["tick"].append((time.perf_counter()-tick)*1000)

    def action(self, name, body):
        with self.lock:
            if name == "calibrate":
                trial = self.calibration_source()["detail"]
                if self.simulated():
                    raise ValueError("Clear the simulation before calibrating")
                if body.get("room_empty") is not True or body.get("placement_final") is not True:
                    raise ValueError("Confirm that the room is empty and the sensors are in their final positions")
                if self.mode == "REPLAY" and self.guide.state == "IDLE":
                    self.set_replay(trial, self.replay["speed"])
                self.guide.begin(self.now(), body, self.mode, self.mode == "LIVE", trial)
                self.record("calibration", dict(kind="CAPTURE_STARTED", t_ns=int(self.now()),
                                                room_empty_confirmed=True, placement_final_confirmed=True), True)
            elif name == "calibration":
                choice = body.get("decision")
                if choice == "accept":
                    b = self.guide.accept()
                    self.monitor.set_baseline(b)
                    self.tracker.bands = {r: [tuple(x) for x in v] for r, v in self.bands().items()}
                    self.stable.set_bands(self.bands())
                    self.record("calibration", dict(kind="BASELINE_ACCEPTED", id=b["id"], t_ns=int(self.now()),
                                                    sha256_baseline=b["sha256"]), True)
                elif choice in ("discard", "cancel"):
                    self.guide.cancel("Discarded" if choice == "discard" else "Cancelled")
                else:
                    raise ValueError("Decision must be accept, discard or cancel")
            elif name == "activate_baseline":
                self.store.activate(body.get("id"), self.mode == "LIVE")
                self.monitor.set_baseline(self.store.active)
                self.tracker.bands = {r: [tuple(x) for x in v] for r, v in self.bands().items()}
                self.stable.set_bands(self.bands())
            elif name == "room":
                if body.get("default") is True:
                    self.room.set(S.DEFAULT_ROOM)
                elif isinstance(body.get("room"), dict):
                    self.room.set(dict(body["room"], status="CONFIGURED",
                                       basis="Entered in the dashboard; not verified against the real room"))
                else:
                    raise ValueError("Send room: {...} or default: true")
                if self.room_path:
                    tmp = self.room_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(self.room.room, indent=1))
                    os.replace(tmp, self.room_path)
            elif name == "tracker":
                if not isinstance(body.get("boundary_rule"), bool):
                    raise ValueError("boundary_rule must be true or false")
                self.tracker_cfg = dict(self.tracker_cfg, boundary_rule=body["boundary_rule"])
                self.reset()
            elif name == "automation":
                self.automation.set_timescale(body.get("timescale"))
                self.timescale = body["timescale"]
                self.automation.reset()
            elif name == "fallback":
                if not isinstance(body.get("auto"), bool):
                    raise ValueError("auto must be true or false")
                self.supervisor.auto_fallback = body["auto"]
            elif name == "analytics":
                if body.get("reset") is not True:
                    raise ValueError("Send reset: true")
                self.analytics.reset()
            elif name == "tamper":
                kind = body.get("kind")
                if kind is not None and kind not in N.TAMPERS:
                    raise ValueError("Tamper simulation must be one of "+", ".join(N.TAMPERS)+" or none")
                if kind and self.guide.state != "IDLE":
                    raise ValueError("Finish or cancel the calibration before simulating tampering")
                previous = self.tamper["kind"] if self.tamper else None
                self.tamper = dict(kind=kind, start_ns=self.now()) if kind else None
                if kind != previous:
                    self.record("simulation", dict(kind="TAMPER_SIMULATION_"+("STARTED" if kind else "STOPPED"),
                                                   t_ns=int(self.now()), tamper=kind or previous,
                                                   simulated=True), False)
            else:
                return super().action(name, body)
            return self.state()

    def state(self):
        base = super().state()
        with self.lock:
            now = self.now()
            rel = lambda ns: None if ns is None else round((ns-now)/1e9, 2)
            p9 = self.p9
            wall = None if self.mode != "LIVE" else time.time_ns()-time.monotonic_ns()
            stamp = (lambda ns: time.strftime("%H:%M:%S", time.localtime((ns+wall)/1e9)) if wall else
                     f"{(ns-self.replay['trial']['start_ns'])/1e9:.1f} s into the trial" if self.replay else None)
            events = []
            for e in list(self.log.recent)[-80:]:
                x = {k: v for k, v in e.items() if k not in ("previous",)}
                if "t_ns" in x:
                    x["t_rel_s"] = rel(x["t_ns"])
                    x["at"] = stamp(x["t_ns"])
                if "confirmed_ns" in x:
                    x["confirmed_rel_s"] = rel(x["confirmed_ns"])
                events.append(x)
            track = None
            if p9:
                track = dict(p9["track"], since_s=None if p9["track"]["since_ns"] is None else
                             round((now-p9["track"]["since_ns"])/1e9, 1))
            history = [dict(h, t=round((h["t"]-now)/1e9, 2)) for h in self.history9]
            analytics = self.analytics.summary(now)
            for x in analytics["recent_sessions"]:
                x["at"] = stamp(x["start_ns"])
            out = dict(
                phase=9, status9=STATUS, caveat9=CAVEAT, track=track, anomalies=p9["anomalies"] if p9 else None,
                supervisor=p9["supervisor"] if p9 else None, automation=p9["automation"] if p9 else None,
                instant_reference=p9["reference"] if p9 else None, history9=history, tally9=dict(self.tally9),
                events=events, event_log=dict(path=str(self.log.path) if self.log.path else None,
                                              persisted_entries=self.log.index if self.log.path else 0,
                                              rule="Only real LIVE events are persisted; replay and simulation stay in memory"),
                analytics=analytics, acquisition_history=self.history_summary,
                calibration=dict(guide=self.guide.status(now), baselines=self.store.summary(),
                                 active=self.store.active_id, persisted=self.store.folder is not None),
                spatial=dict(coverage=self.room.coverage(), estimate=p9["estimate"] if p9 else None,
                             description=S.describe(self.room.room),
                             board_distance_m=round(S.distance_between(self.room.room), 2),
                             bands=self.bands(),
                             stabilized=p9.get("estimate10") if p9 else None,
                             mode=self.stable.mode, zone_changes=self.zone_log.summary(),
                             range_debug=self.stable.debug_series(p9["track"]["t_ns"]) if p9 else None,
                             range_debug_basis="Raw LD2410C target ranges (stationary and moving target, and the "
                                               "detection distance phase 9 used) against the phase 10 filtered "
                                               "range track; seconds before the latest decision",
                             config10=SP.config()),
                tracker_config=dict(self.tracker.cfg), states=list(T.STATES),
                tamper=dict(kind=self.tamper["kind"] if self.tamper else None,
                            description=N.TAMPERS[self.tamper["kind"]][1] if self.tamper else None,
                            elapsed_s=None if not self.tamper or self.tamper["start_ns"] is None else
                            round((now-self.tamper["start_ns"])/1e9, 1),
                            options={k: v[1] for k, v in N.TAMPERS.items()}),
                performance9=dict(pipeline_ms=stats(self.perf9), spatial10_ms=stats(self.perf10)))
        base.update(out)
        sim = base["simulation"]
        if self.tamper:
            sim.update(active=True, descriptions=sim["descriptions"]+[N.TAMPERS[self.tamper["kind"]][1]])
        return base


def create(deployment, recordings=None, source=None, run=None, history=None, room=None, **kw):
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
    from phantom_live8 import evaluation_summary
    training = None
    if run and (Path(run)/"training-baseline.json").is_file():
        training = json.loads((Path(run)/"training-baseline.json").read_text())
        if C.digest(training) != training["sha256"]:
            raise ValueError("training-baseline.json failed its integrity check")
    if training is None and not trials:
        raise ValueError("Need --recordings or a run folder with training-baseline.json")
    hist = json.loads(Path(history).read_text()) if history and Path(history).is_file() else None
    room_cfg = json.loads(Path(room).read_text()) if room and Path(room).is_file() else None
    return Live9(engines, dep, trials, source, evaluation_summary(deployment/"results.json"), training=training,
                 room=room_cfg, room_path=room, history=summarize_history(hist), **kw)


def summarize_history(h):
    if not h:
        return None
    return {k: h[k] for k in ("status", "source", "span", "analytics", "anomalies", "events_by_kind", "notes",
                              "caveat", "links", "orientation", "trials", "trials_basis", "timeline", "sessions",
                              "performance") if k in h}


def benchmark(app, output):
    """Full phase 9 pipeline per decision every 0.4 s of data time (the live cadence) on every trial; timing only."""
    rows, cpu0, wall0 = [], time.process_time(), time.perf_counter()
    for rid, trial in sorted(app.trials.items()):
        engine = app.engines[model_set_for(trial)]
        tracker, monitor = T.Tracker(app.tracker_cfg, app.bands()), N.Monitor(app.training, app.store.active)
        sup, auto, ana = V.Supervisor(), M.Simulator("demo"), T.Analytics()
        stable = SP.SpatialTracker(app.room, bands=app.bands())
        e_ms, p_ms, s_ms = [], [], []
        for end in range(trial["start_ns"]+A.WINDOW_NS, trial["end_ns"], 400_000_000):
            pts = {s: [p for p in trial["points"][s] if end-LOOKBACK_NS <= p["host_ns"] <= end] for s in RATES}
            t0 = time.perf_counter()
            out = engine.decide(engine.evidence(pts, end), "adaptive")
            t1 = time.perf_counter()
            dyn = T.dynamics(pts, end)
            track = tracker.update(end, out if out["occupancy"] != "UNKNOWN" else None, dyn)
            an = monitor.update(end, pts, out, track)
            s = sup.assess(end, out, track, an, dict(active=app.store.active), "REPLAY")
            auto.update(end, track, out, an, s)
            ana.add(track)
            if track["state"] in T.ACTIVE:
                app.room.estimate(track["radars"])
            t2 = time.perf_counter()
            roles = {r: None if d is None else dict(engaged=d["engaged"], clear=bool(dyn.get(r) and dyn[r]["clear"]))
                     for r, d in track["radars"].items()}
            stable.update(end, pts, out["label"], track["state"], set(), roles, track["state"] in T.ACTIVE)
            t3 = time.perf_counter()
            e_ms.append((t1-t0)*1000)
            p_ms.append((t2-t1)*1000)
            s_ms.append((t3-t2)*1000)
        rows.append(dict(recording_id=rid, decisions=len(e_ms), engine_ms=stats(e_ms), phase9_ms=stats(p_ms),
                         spatial10_ms=stats(s_ms), total_ms=stats([a+b+c for a, b, c in zip(e_ms, p_ms, s_ms)])))
    wall = time.perf_counter()-wall0
    result = dict(status=STATUS, host=A.versions(), trials=rows, decisions=sum(r["decisions"] for r in rows),
                  engine_median_ms=float(np.median([r["engine_ms"]["median"] for r in rows])),
                  phase9_median_ms=float(np.median([r["phase9_ms"]["median"] for r in rows])),
                  spatial10_median_ms=float(np.median([r["spatial10_ms"]["median"] for r in rows])),
                  total_p95_worst_ms=float(max(r["total_ms"]["p95"] for r in rows)), wall_s=wall,
                  cpu_s=time.process_time()-cpu0, memory=memory(),
                  realtime_budget="2.5 decisions per second; the full pipeline must stay well below 400 ms",
                  scope="Timing only on recorded trials; no accuracy is computed here")
    write_new(output, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path, help="Phase 8 run folder containing deployment.json")
    p.add_argument("--recordings", type=Path, help="Guided session folder for replay")
    p.add_argument("--source", type=Path, help="Running collector acquisition folder (read-only tail)")
    p.add_argument("--run", type=Path, help="Phase 9 run folder (training-baseline.json)")
    p.add_argument("--data", type=Path, help="Folder for the LIVE event log and calibration baselines")
    p.add_argument("--room", type=Path, help="Room layout JSON (saved here when edited in the dashboard)")
    p.add_argument("--history", type=Path, help="Acquisition history summary JSON to display")
    p.add_argument("--boundary-rule", action="store_true", help="Enable the calibrated boundary rule (off by default)")
    p.add_argument("--timescale", choices=sorted(M.TIMESCALES), help="Automation delays (default live for LIVE, demo for replay)")
    p.add_argument("--mode", choices=("LIVE", "REPLAY"))
    p.add_argument("--trial", help="Initial replay recording id")
    p.add_argument("--http-port", type=int, default=8775, help="Served on 127.0.0.1 only; use an SSH tunnel for remote viewing")
    p.add_argument("--interval", type=float, default=.4, help="Seconds of data between decisions (a multiple of the 0.2 s step)")
    p.add_argument("--benchmark", type=Path, help="Write a timing benchmark JSON (new file) and exit")
    args = p.parse_args()
    app = create(args.deployment, args.recordings, None if args.benchmark else args.source, args.run, args.history,
                 args.room, data=args.data, boundary_rule=args.boundary_rule, timescale=args.timescale,
                 interval_s=args.interval, mode="REPLAY" if args.benchmark else args.mode, trial=args.trial)
    if args.benchmark:
        r = benchmark(app, args.benchmark)
        print(json.dumps({k: r[k] for k in ("host", "engine_median_ms", "phase9_median_ms", "total_p95_worst_ms",
                                            "decisions", "wall_s", "memory")}, indent=1))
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
        print(f"PHANTOM environmental intelligence http://127.0.0.1:{args.http_port} ({app.mode})", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        app.close()


if __name__ == "__main__":
    main()
