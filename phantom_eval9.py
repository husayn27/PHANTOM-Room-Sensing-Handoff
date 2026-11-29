"""Phase 9 evaluation on the accepted phase 7 recordings and labeled simulations. Exploratory, within-session.

The real Live9 pipeline (phase 8 engine, tracker, anomaly monitor, supervisor, SIMULATED automation) is driven with
a simulated clock over every accepted trial at the live cadence (one decision per 0.4 s of data). Static trials use
held-out-block experts; event trials use the final experts, which were trained on static trials only. The reference
is an instant reference: static labels, declared people counts, and planned cue times (not measured crossings) for
entry/exit. Tracker timeouts and anomaly thresholds were designed on these same recordings and tampering is
simulated, so nothing here is an independent test.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import phantom_adaptive as A
import phantom_calibration as C
import phantom_five_prelim as P7
import phantom_live9 as L
from phantom_recording import write_new

NS = 1_000_000_000
STATUS = "EXPLORATORY_WITHIN_SESSION"
CAVEAT = ("One visit, one room, one participant. Tracker timeouts, anomaly thresholds and supervisor rules were "
          "designed on these recordings; tampering, missing and blind sensors are SIMULATED; entry/exit references "
          "are planned cue times, not measured crossings. Not independently validated.")
SCENARIOS = dict(recorded={}, boundary_rule=dict(boundary_rule=True),
                 sim_radar1_missing=dict(missing=["radar1"]), sim_radar2_missing=dict(missing=["radar2"]),
                 sim_radars_missing=dict(missing=["radar1", "radar2"]), sim_csi_missing=dict(missing=["csi1"]),
                 sim_csi_drop_50=dict(csi_drop=.5), sim_radar1_blind=dict(blind="radar1"),
                 sim_radar2_blind=dict(blind="radar2"))
EXPECTED = dict(tilt="PLACEMENT_DIFFERS_FROM_TRAINING", jolt="BOARD_HANDLED", vibration="VIBRATION",
                csi_shift="CSI_SHIFT", csi_frozen="CSI_FROZEN")
TAMPER_AT_S = 8.
REF = P7.ENTRY_EXIT_REFERENCE
ENTRY_WINDOW = (REF[0][2], REF[1][1])
EXIT_WINDOW = (REF[1][2], REF[2][1])
_APP = None


def app_for(deployment, recordings):
    global _APP
    if _APP is None:
        app = L.create(deployment, recordings, mode="REPLAY")
        clock = [0]
        app.clock = lambda: clock[0]
        app.fake_clock, app.collected = clock, []
        original = app.record

        def record(kind, payload, persist):
            original(kind, payload, False)
            app.collected.append(dict(app.log.recent[-1]))
        app.record = record
        _APP = app
    return _APP


def play(app, rid, scenario="recorded", tamper=None, tamper_at_s=TAMPER_AT_S):
    """One pass over a trial. Returns per-decision rows and every pipeline event, times in s into the trial."""
    sim = dict(SCENARIOS[scenario])
    boundary = bool(sim.pop("boundary_rule", False))
    trial = app.trials[rid]
    if sim.get("blind") and (trial["label"] == "EMPTY" or trial["block"] not in app.empties):
        return None
    with app.lock:
        app.tamper = None
        app.tracker_cfg = dict(app.tracker_cfg, boundary_rule=boundary)
        app.sim = dict(dict(missing=[], csi_drop=0., blind=None), **sim)
        app.fake_clock[0] = 0
        app.set_replay(rid, 1.)
    app.collected.clear()
    start, span, rows = trial["start_ns"], trial["end_ns"]-trial["start_ns"], []
    k = 1
    while k*app.interval_ns < span:
        at = k*app.interval_ns
        k += 1
        if tamper and app.tamper is None and at >= tamper_at_s*NS:
            app.tamper = dict(kind=tamper, start_ns=None)
        app.fake_clock[0] = at
        app.decide_once()
        p9 = app.p9
        if not p9 or p9["track"]["t_ns"] != start+at:
            continue
        track, sup, auto = p9["track"], p9["supervisor"], p9["automation"]
        rows.append(dict(t=round(at/NS, 2), state=track["state"], phase8=track["phase8_occupancy"],
                         ref=p9["reference"]["occupancy"] if p9["reference"] else None, status=sup["status"],
                         reliability=sup["reliability"], excluded=[x["sensor"] for x in sup["fallback"]["excluded"]],
                         lighting=auto["devices"]["lighting"]["state"], hvac=auto["devices"]["hvac"]["state"],
                         security=auto["devices"]["security"]["state"],
                         active={a["code"]: a["severity"] for a in p9["anomalies"]["active"]}))
    rel = lambda ns: None if ns is None else round((ns-start)/NS, 2)
    events = [dict(e, t_s=rel(e.get("t_ns")), confirmed_s=rel(e.get("confirmed_ns"))) for e in app.collected]
    return dict(rows=rows, events=[{k: v for k, v in e.items() if k not in ("t_ns", "confirmed_ns")} for e in events])


def job(args):
    deployment, recordings, scenario, tamper = args
    app = app_for(deployment, recordings)
    t0 = time.perf_counter()
    out = {rid: play(app, rid, scenario, tamper) for rid in sorted(app.trials)}
    return scenario, tamper, out, time.perf_counter()-t0


def frac(a, b):
    return round(a/b, 3) if b else None


def trial_summary(trial, run):
    rows, events = run["rows"], run["events"]
    scored = [r for r in rows if r["ref"]]
    tracker_events = Counter(e["kind"] for e in events if e["source"] == "tracker" and e["kind"] != "TRACKING_STARTED")
    raised = [dict(code=e["code"], severity=e["severity"], t_s=e["t_s"]) for e in events
              if e["source"] == "anomaly" and e["kind"] == "RAISED" and e["severity"] != "info"]
    occupied = [r for r in scored if r["ref"] == "OCCUPIED"]
    return dict(
        recording_id=trial["recording_id"], kind=trial["kind"], activity=trial["activity"], label=trial["label"],
        model_set=L.model_set_for(trial), decisions=len(rows), scored=len(scored),
        tracker=sum(L.occupied_like(r["state"]) == r["ref"] for r in scored),
        phase8=sum(r["phase8"] == r["ref"] for r in scored),
        tracker_unknown=sum(r["state"] == "UNKNOWN" for r in scored),
        phase8_unknown=sum(r["phase8"] == "UNKNOWN" for r in scored),
        tracker_events=dict(tracker_events), anomalies_raised=raised,
        supervisor=dict(Counter(r["status"] for r in rows)), reliability=dict(Counter(r["reliability"] for r in rows)),
        csi_excluded_decisions=sum(bool(r["excluded"]) for r in rows),
        automation=dict(commands=sum(e["source"] == "automation" for e in events),
                        occupied_instants=len(occupied),
                        lights_not_on_while_occupied=sum(r["lighting"] != "ON" for r in occupied),
                        hvac_setback_while_occupied=sum(r["hvac"] != "COMFORT" for r in occupied),
                        armed_while_occupied=sum(r["security"] != "DISARMED" for r in occupied)))


def first(rows, after, test):
    return next((r["t"] for r in rows if r["t"] >= after and test(r)), None)


def entry_exit_timing(run):
    rows, ev = run["rows"], [e for e in run["events"] if e["source"] == "tracker"]
    entry = next((e for e in ev if e["kind"] == "ENTRY"), None)
    exit_ = next((e for e in ev if e["kind"] == "EXIT" and entry and e["confirmed_s"] > entry["confirmed_s"]), None)
    p8_in = first(rows, ENTRY_WINDOW[0], lambda r: r["phase8"] == "OCCUPIED")
    p8_out = first(rows, EXIT_WINDOW[0], lambda r: r["phase8"] == "VACANT")
    vacant_light = first(rows, EXIT_WINDOW[0], lambda r: r["lighting"] == "OFF")
    return dict(
        planned_entry_window_s=list(ENTRY_WINDOW), planned_exit_window_s=list(EXIT_WINDOW),
        entry_onset_s=entry and entry["t_s"], entry_confirmed_s=entry and entry["confirmed_s"],
        exit_estimated_s=exit_ and exit_["t_s"], vacancy_confirmed_s=exit_ and exit_["confirmed_s"],
        phase8_first_occupied_s=p8_in, phase8_first_vacant_s=p8_out,
        vacancy_after_exit_window_s=None if not exit_ else round(exit_["confirmed_s"]-EXIT_WINDOW[1], 2),
        phase8_vacant_after_exit_window_s=None if p8_out is None else round(p8_out-EXIT_WINDOW[1], 2),
        simulated_lights_off_s=vacant_light,
        cancelled_or_aborted=[dict(kind=e["kind"], t_s=e["t_s"]) for e in ev if e["kind"] in ("EXIT_CANCELLED", "ENTRY_ABORTED")],
        basis="Planned cue times, not measured crossings; demo automation delays (lights off 5 s after vacancy)")


def aggregate(rows):
    n = sum(r["scored"] for r in rows)
    known = lambda k: n-sum(r[k+"_unknown"] for r in rows)
    return dict(scored=n, tracker_agreement=frac(sum(r["tracker"] for r in rows), n),
                phase8_agreement=frac(sum(r["phase8"] for r in rows), n),
                tracker_agreement_when_decided=frac(sum(r["tracker"] for r in rows), known("tracker")),
                phase8_agreement_when_decided=frac(sum(r["phase8"] for r in rows), known("phase8")),
                tracker_unknown=frac(sum(r["tracker_unknown"] for r in rows), n),
                phase8_unknown=frac(sum(r["phase8_unknown"] for r in rows), n))


def tamper_summary(kind, trial, run, clean):
    code, rows, at = EXPECTED[kind], run["rows"], TAMPER_AT_S
    after = [r for r in rows if r["t"] >= at]
    hit = first(rows, at, lambda r: code in r["active"])
    critical = first(rows, at, lambda r: r["active"].get(code) == "critical")
    supervisor = first(rows, at, lambda r: r["status"] in ("DEGRADED", "ATTENTION", "FAULT"))
    excluded = next((e["t_s"] for e in run["events"] if e["source"] == "supervisor"
                     and e["kind"] == "EXCLUDE_CSI_FROM_ACTIVITY"), None)
    before = sorted({c for r in rows if r["t"] < at for c, s in r["active"].items() if s != "info"})
    others = sorted({e["code"] for e in run["events"] if e["source"] == "anomaly" and e["kind"] == "RAISED"
                     and e["severity"] != "info" and e["code"] != code and e["t_s"] >= at})
    labeled = [e.get("simulated") for e in run["events"] if e["source"] == "anomaly" and e["kind"] == "RAISED"
               and e["code"] == code]
    base = {r["t"]: r["state"] for r in clean["rows"]}
    changed = sum(base.get(r["t"]) is not None and L.occupied_like(base[r["t"]]) != L.occupied_like(r["state"])
                  for r in after)
    return dict(recording_id=trial["recording_id"], observed_s=round(rows[-1]["t"]-at, 1) if rows else 0.,
                detected=hit is not None, detect_s=None if hit is None else round(hit-at, 2),
                critical_s=None if critical is None else round(critical-at, 2),
                supervisor_flagged_s=None if supervisor is None else round(supervisor-at, 2),
                csi_excluded_s=None if excluded is None else round(excluded-at, 2),
                already_active_before=before, other_conditions_raised=others,
                labeled_simulated=bool(labeled) and all(labeled),
                occupancy_changed_instants=changed, instants_after=len(after))


def calibration_table(app, clean):
    """The automatic calibration checks on 20 s of every trial (5-25 s), with that run's phase 8 decisions."""
    out = []
    for rid, trial in sorted(app.trials.items()):
        a, b = trial["start_ns"]+5*NS, trial["start_ns"]+25*NS
        decisions = [r["phase8"] for r in clean[rid]["rows"] if 5 <= r["t"] <= 25]
        passed, checks = C.checks(trial["points"], a, b, decisions)
        prof = C.profile(trial["points"], a, b)
        out.append(dict(recording_id=rid, label=trial["label"], activity=trial["activity"], passed=passed,
                        failed=[c["name"] for c in checks if c["blocking"] and not c["passed"]],
                        advisory=[c["detail"] for c in checks if not c["blocking"] and not c["passed"]],
                        radar_bands={r: v["boundary_bands"] for r, v in prof["radar"].items()},
                        rssi=prof["csi"]["rssi_mean"] if prof["csi"] else None))
    return out


def run(deployment, recordings, output, jobs=4):
    t0, cpu0 = time.perf_counter(), time.process_time()
    output = Path(output)
    app = app_for(deployment, recordings)
    tasks = [(str(deployment), str(recordings), s, None) for s in SCENARIOS]
    tasks += [(str(deployment), str(recordings), "recorded", k) for k in EXPECTED]
    results, timing = {}, {}
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            for scenario, tamper, out, wall in pool.map(job, tasks):
                results[(scenario, tamper)], timing[tamper or scenario] = out, round(wall, 1)
    else:
        for t in tasks:
            scenario, tamper, out, wall = job(t)
            results[(scenario, tamper)], timing[tamper or scenario] = out, round(wall, 1)
    clean = results[("recorded", None)]
    scenarios = {}
    for s in SCENARIOS:
        per = [trial_summary(app.trials[rid], r) for rid, r in results[(s, None)].items() if r]
        by = lambda f: aggregate([p for p in per if f(app.trials[p["recording_id"]])])
        steady = [p for p in per if app.trials[p["recording_id"]]["activity"] != "ENTRY_EXIT"]
        scenarios[s] = dict(
            overall=aggregate(per), static=by(lambda t: t["kind"] == "static"),
            entry_exit=by(lambda t: t["activity"] == "ENTRY_EXIT"), environment=by(lambda t: t["activity"] == "ENVIRONMENT"),
            per_trial=per,
            entry_exit_timing={rid: entry_exit_timing(r) for rid, r in results[(s, None)].items()
                               if r and app.trials[rid]["activity"] == "ENTRY_EXIT"},
            steady_trials_spurious_events=sum(sum(p["tracker_events"].values()) for p in steady),
            anomalies_raised=dict(Counter(a["code"] for p in per for a in p["anomalies_raised"])),
            supervisor=dict(sum((Counter(p["supervisor"]) for p in per), Counter())),
            automation={k: sum(p["automation"][k] for p in per) for k in per[0]["automation"]},
            skipped=[rid for rid, r in results[(s, None)].items() if r is None])
    tampers = {}
    for k in EXPECTED:
        per = [tamper_summary(k, app.trials[rid], r, clean[rid]) for rid, r in results[("recorded", k)].items()]
        d = [p["detect_s"] for p in per if p["detected"]]
        crit = [p["critical_s"] for p in per if p["critical_s"] is not None]
        tampers[k] = dict(expected=EXPECTED[k], started_s=TAMPER_AT_S, trials=len(per),
                          detected=sum(p["detected"] for p in per),
                          detect_s=dict(median=float(np.median(d)), max=float(max(d))) if d else None,
                          critical_s=dict(median=float(np.median(crit)), max=float(max(crit)), n=len(crit)) if crit else None,
                          labeled_simulated=all(p["labeled_simulated"] for p in per if p["detected"]),
                          occupancy_changed_instants=sum(p["occupancy_changed_instants"] for p in per),
                          instants_after=sum(p["instants_after"] for p in per), per_trial=per)
    calibration = calibration_table(app, clean)
    training = app.training
    result = dict(
        status=STATUS, caveat=CAVEAT, host=A.versions(),
        reference=dict(basis="Instant reference: static labels, declared people counts, planned entry/exit cue "
                             "times; guard intervals at trial edges and between cue windows are not scored",
                       entry_exit_cues=[list(x) for x in REF], tracker_rule="ENTERING, OCCUPIED and EXITING count as OCCUPIED",
                       differs_from_phase8="Phase 8 scored 4 s windows; this scores instants, so numbers are not comparable"),
        config=dict(step_s=app.interval_ns/NS, tracker=dict(app.tracker.cfg, boundary_rule=False),
                    anomaly=dict(app.monitor.cfg), automation_timescale="demo", tamper_start_s=TAMPER_AT_S),
        training_baseline=dict(id=training["id"], sha256=training["sha256"],
                               radar_bands={r: v["boundary_bands"] for r, v in training["radar"].items()}),
        scenarios=scenarios, tamper=tampers, calibration=calibration,
        calibration_summary=dict(passed=[c["recording_id"] for c in calibration if c["passed"]],
                                 failed=[c["recording_id"] for c in calibration if not c["passed"]]),
        spatial="Not evaluated: the room layout is illustrative and no position ground truth exists",
        runtime=dict(wall_s=round(time.perf_counter()-t0, 1), parent_cpu_s=round(time.process_time()-cpu0, 1),
                     jobs=jobs, per_job_wall_s=timing))
    output.mkdir(parents=True, exist_ok=True)
    write_new(output/"evaluation.json", result)
    if not (output/"training-baseline.json").exists():
        write_new(output/"training-baseline.json", training)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path, help="Phase 8 run folder containing deployment.json")
    p.add_argument("--recordings", type=Path, required=True, help="Guided session folder (accepted trials)")
    p.add_argument("--output", type=Path, required=True, help="Phase 9 run folder (evaluation.json must be new)")
    p.add_argument("--jobs", type=int, default=4, help="Worker processes (1 runs everything in this process)")
    args = p.parse_args()
    r = run(args.deployment, args.recordings, args.output, args.jobs)
    print(json.dumps(dict(overall={k: v["overall"] for k, v in r["scenarios"].items()},
                          timing={k: v["entry_exit_timing"] for k, v in r["scenarios"].items() if k in ("recorded", "boundary_rule")},
                          tamper={k: {x: v[x] for x in ("detected", "trials", "detect_s", "critical_s")} for k, v in r["tamper"].items()},
                          calibration=r["calibration_summary"], runtime=r["runtime"]), indent=1))


if __name__ == "__main__":
    main()
