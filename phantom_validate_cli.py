#!/usr/bin/env python3
"""Runs one timed physical validation trial against the live rig, or pools completed trials into a report.

The engine under test runs in-process from the current code and tails the collector journal read-only
(no serial port, no persistence). Decisions from the running studio on :8776 are recorded alongside for
comparison. Cues are spoken with macOS `say` because the participant is usually away from the screen.
Records are written once (never overwritten) with a new attempt number.

  python3 phantom_validate_cli.py list
  python3 phantom_validate_cli.py run T01_EMPTY_BASELINE [--markers 1,2,3] [--note TEXT] [--dry-run]
  python3 phantom_validate_cli.py report
"""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

import phantom_validation as V

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE/"experiments"/"phase11-validation-20261129"
SOURCE = HERE/"experiments"/"phase7-recovery-20261128"/"acquisition-03"
COLLECTOR = "http://127.0.0.1:8772/api/state"
STUDIO = "http://127.0.0.1:8776/api/state"
CODE = ("phantom_adaptive.py", "phantom_temporal.py", "phantom_live8.py", "phantom_live9.py", "phantom_validation.py")


def fetch(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class Voice:
    def __init__(self, enabled):
        self.enabled = enabled

    def __call__(self, text):
        print(f"  [{time.strftime('%H:%M:%S')}] {text}", flush=True)
        if self.enabled:
            subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def preflight():
    c = fetch(COLLECTOR)
    streams = dict(radar1=c["radars"]["radar1"]["status"], radar2=c["radars"]["radar2"]["status"],
                   csi1=c["csi"]["status"], accelerometer1=c["peripherals"]["accelerometer1"]["status"],
                   light1=c["peripherals"]["light1"]["status"])
    bad = {k: v for k, v in streams.items() if v != "AVAILABLE"}
    if bad or c.get("sealed"):
        raise SystemExit(f"Collector not ready: {bad or 'sealed'}")
    counters = {r: {k: c["radars"][r].get(k) for k in ("frames", "bad_frames", "discarded_bytes", "bridge_chunk_gaps",
                                                        "rejected", "epoch")} for r in ("radar1", "radar2")}
    return dict(streams=streams, counters=counters)


def code_identity():
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None
    return dict(git_head=git("rev-parse", "HEAD"), dirty=(git("status", "--porcelain") or "").splitlines(),
                sha256={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in CODE})


class Capture:
    """Captures every in-process decision exactly once (keyed by window end), plus link transitions and the
    studio's own decisions. Counterfactual variants re-run the engine on the identical raw window."""

    def __init__(self, app, t0_ns, variants=True, studio=True):
        import phantom_live8 as L8
        self.L8, self.app, self.t0 = L8, app, t0_ns
        self.variants, self.studio = variants, studio
        self.samples, self.studio_samples, self.link_events = [], [], []
        self.studio_errors = 0
        self.stop = threading.Event()
        self.threads = [threading.Thread(target=self.run, daemon=True)]
        if studio:
            self.threads.append(threading.Thread(target=self.poll_studio, daemon=True))

    def start(self):
        for t in self.threads:
            t.start()

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(5)

    def run(self):
        last, links = None, {}
        while not self.stop.wait(.05):
            app = self.app
            with app.lock:
                for b, v in app.links.items():
                    key = (v["state"], v["state_ns"])
                    if links.get(b) != key:
                        links[b] = key
                        if v["state"] is not None:
                            self.link_events.append(dict(board=b, state=v["state"], state_ns=v["state_ns"],
                                                         fault=v["fault"], seen_ns=time.monotonic_ns()))
                res, p9 = app.result, getattr(app, "p9", None)
                d = res["adaptive"] if res else None
                if d is None or d["window_end_ns"] == last or d["window_end_ns"] < self.t0:
                    continue
                last = end = d["window_end_ns"]
                track = (p9 or {}).get("track") or {}
                raw = app.window_points(end, self.L8.LOOKBACK_NS) if self.variants else None
                engine = app.engine
            self.samples.append(self.sample(d, track, end, raw, engine))

    def sample(self, d, track, end, raw, engine):
        probs = d.get("probabilities") or {}
        experts = d.get("experts") or {}
        ranges = {}
        for r in ("radar1", "radar2"):
            tr = (track.get("radars") or {}).get(r) or {}
            info = (experts.get(r) or {}).get("info") or {}
            ranges[r] = dict(tracked_m=tr.get("distance_m"), engaged=tr.get("engaged"),
                             detection_m=info.get("detection_m"), stationary_energy=info.get("stationary_energy"),
                             moving_energy=info.get("moving_energy"), p_occupied=(experts.get(r) or {}).get("p_occupied"))
        x = dict(t_s=round((end-self.t0)/1e9, 2), window_end_ns=end,
                 phase8=dict(occupancy=d.get("occupancy"), label=d.get("label"), mode=d.get("mode"),
                             reliability=d.get("reliability"), missing=d.get("missing"), basis=d.get("basis"),
                             confidence=d.get("confidence"),
                             p_occupied=None if "EMPTY" not in probs else round(1-probs["EMPTY"], 4),
                             csi_p_occupied=(experts.get("csi1") or {}).get("p_occupied"),
                             flags=(d.get("context") or {}).get("flags"), compute_ms=d.get("compute_ms")),
                 tracker=dict(state=track.get("state"), activity=track.get("activity"),
                              reliability=track.get("reliability")),
                 ranges=ranges)
        if raw is not None:
            x["variants"] = {}
            for name, sim in V.VARIANTS.items():
                v = engine.decide(engine.evidence(self.L8.simulate(raw, sim), end, set(sim["missing"])), "adaptive")
                x["variants"][name] = dict(occupancy=v["occupancy"], label=v["label"], mode=v["mode"], basis=v["basis"])
        return x

    def poll_studio(self):
        last = None
        while not self.stop.wait(.2):
            try:
                s = fetch(STUDIO, timeout=2)
            except Exception:
                self.studio_errors += 1
                continue
            d = s.get("decision")
            if not d or d.get("window_end_ns") in (None, last) or d["window_end_ns"] < self.t0:
                continue
            last = d["window_end_ns"]
            probs = d.get("probabilities") or {}
            self.studio_samples.append(dict(
                t_s=round((last-self.t0)/1e9, 2), window_end_ns=last,
                phase8=dict(occupancy=d.get("occupancy"), label=d.get("label"), mode=d.get("mode"),
                            missing=d.get("missing"),
                            p_occupied=None if "EMPTY" not in probs else round(1-probs["EMPTY"], 4)),
                tracker=dict(state=(s.get("track") or {}).get("state"))))


def start_engine():
    import phantom_app as PA
    print("Starting in-process engine (current code, read-only tail)...", flush=True)
    app = PA.create_app(source=SOURCE, mode="LIVE")
    app.launch()
    deadline = time.monotonic()+90
    while time.monotonic() < deadline:
        with app.lock:
            ready = app.result is not None and all(t.status().get("caught_up") for t in app.tails.values())
        if ready:
            return app
        time.sleep(.25)
    app.close()
    raise SystemExit("Engine did not produce a decision within 90 s")


def next_path(folder, trial_id):
    n = 1
    while (folder/f"{trial_id}-A{n:02}.json").exists():
        n += 1
    return folder/f"{trial_id}-A{n:02}.json", n


def fmt(v, pct=True):
    if v is None:
        return "n/a"
    return f"{v*100:.1f}%" if pct else f"{v}"


def summarize(m, spec):
    print("\nRESULTS  (decision-level; ~10 consecutive decisions share data, see approx_independent_windows)")
    print(f"  decisions captured {m['decisions']} of ~{m['expected_decisions']} expected; modes {m['modes']}")
    print(f"  {'source':22} {'scored':>6} {'cover':>7} {'acc':>7} {'false-vac':>9} {'false-occ':>9} {'macroF1':>8} {'brier':>6}")
    for src, o in m["occupancy"].items():
        brier = "n/a" if o["brier"] is None else f"{o['brier']:.3f}"
        print(f"  {src:22} {o['scored_decisions']:>6} {fmt(o['coverage']):>7} {fmt(o['accuracy']):>7} "
              f"{fmt(o['false_vacant_rate']):>9} {fmt(o['false_occupied_rate']):>9} {fmt(o['macro_f1']):>8} {brier:>6}")
    a = m["activity"].get("phase8")
    if a and a["scored_decisions"]:
        print(f"  activity (phase8): accuracy {fmt(a['accuracy'])} over {a['scored_decisions']}; {a['confusion']}")
    for src, lat in m["latency"].items():
        if src in ("phase8", "tracker"):
            print(f"  latency {src}: " + "; ".join(
                f"->{x['to']} at cue {x['cue_s']}s: {x['latency_s'] if x['reached'] else 'NOT REACHED'}"
                f" (state at cue {x['state_at_cue']})" for x in lat))
    for r in m.get("range", []):
        t, dct = r["tracked_m"], r["detection_m"]
        print(f"  {r['radar']} target {r['target_m']} m: tracked {t and t['median_reported_m']} m (bias {t and t['bias_m']}),"
              f" raw detection {dct and dct['median_reported_m']} m (bias {dct and dct['bias_m']}, within gate {dct and dct['within_gate']})")
    if m.get("link"):
        print(f"  link: {json.dumps(m['link'])}")


def run(args):
    spec = V.build_trial(args.trial, tuple(float(x) for x in args.markers.split(",")))
    if args.dry_run:
        spec["prep_s"] = 2
        spec["stages"] = [dict(s, end_s=min(s["end_s"], 10)) for s in spec["stages"] if s["start_s"] < 10]
        spec["transitions"] = [t for t in spec.get("transitions", []) if t["cue_s"] < 10]
        spec["duration_s"] = spec["stages"][-1]["end_s"]
    folder = Path(tempfile.mkdtemp(prefix="phantom-dryrun-")) if args.dry_run else RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    voice = Voice(not args.no_voice and not args.dry_run)

    print(f"\n=== {spec['id']}: {spec['title']} ({spec['duration_s']} s, prep {spec['prep_s']} s) ===")
    print(f"Objective: {spec['objective']}")
    for i, s in enumerate(spec["stages"]):
        truth = s["occupancy"] or "transition (unscored)"
        print(f"  {s['start_s']:>3}-{s['end_s']:<3}s  truth {truth:<22} {s['instruction']}")
    pre = preflight()
    print(f"Collector: all five streams AVAILABLE; counters {pre['counters']}")
    app = start_engine()
    aborted = []
    signal.signal(signal.SIGTERM, lambda *_: aborted.append("SIGTERM"))

    voice(spec["prep_say"])
    prep_end = time.monotonic_ns()+int(spec["prep_s"]*1e9)
    warned = False
    while time.monotonic_ns() < prep_end and not aborted:
        if not warned and spec["prep_s"] >= 15 and prep_end-time.monotonic_ns() <= 10e9:
            voice("10 seconds.")
            warned = True
        time.sleep(.05)
    t0 = time.monotonic_ns()
    cap = Capture(app, t0, variants=not args.no_variants, studio=not args.no_studio)
    cap.start()
    current = None
    try:
        while not aborted:
            t = (time.monotonic_ns()-t0)/1e9
            if t >= spec["duration_s"]:
                break
            i, s = V.stage_at(spec, t)
            if i != current:
                current = i
                voice(s["say"])
            time.sleep(.05)
    except KeyboardInterrupt:
        aborted.append("KeyboardInterrupt")
    voice("Trial aborted." if aborted else "Trial complete. You can come back.")
    time.sleep(1.0)  # lets the final window land
    cap.close()
    app.close()
    post = preflight() if not aborted else None

    metrics = V.trial_metrics(spec, cap.samples, cap.studio_samples, cap.link_events)
    path, attempt = next_path(folder, spec["id"])
    record = dict(schema="phantom-physical-validation-v1", trial_id=spec["id"], attempt=attempt,
                  status="ABORTED" if aborted else "COMPLETED", abort_reason=aborted[0] if aborted else None,
                  dry_run=args.dry_run, note=args.note, participants=args.participants,
                  recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), t0_monotonic_ns=t0,
                  clock="host monotonic ns, same domain as collector host_ns and decision window_end_ns",
                  truth_basis="Planned spoken cues; not measured crossing times",
                  source=dict(path=str(SOURCE), session_sha256=hashlib.sha256((SOURCE/"session.json").read_bytes()).hexdigest()),
                  code=code_identity(), preflight=pre, postflight=post, spec=spec,
                  variants_basis="SIMULATED counterfactuals: same physical window with sensors removed in memory",
                  studio_basis="Decisions of the running :8776 studio (process started before current code changes)",
                  studio_poll_errors=cap.studio_errors, metrics=metrics,
                  samples=cap.samples, studio_samples=cap.studio_samples, link_events=cap.link_events)
    with path.open("x") as f:
        json.dump(record, f, indent=1)
    summarize(metrics, spec)
    print(f"\nSaved {path}")
    return 1 if aborted else 0


def report(args):
    records = []
    for p in sorted(RESULTS_DIR.glob("T*-A*.json")):
        r = json.loads(p.read_text())
        if r["status"] == "COMPLETED" and not r.get("dry_run"):
            records.append(r)
    if not args.all_attempts:
        latest = {}
        for r in records:
            latest[r["trial_id"]] = r
        records = list(latest.values())
    if not records:
        raise SystemExit("No completed trials yet")
    sources = ["phase8", "tracker", "studio"] + list(V.VARIANTS)
    out = dict(schema="phantom-physical-validation-report-v1",
               generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               trials=[dict(trial_id=r["trial_id"], attempt=r["attempt"], metrics=r["metrics"]) for r in records],
               pooled={s: V.pooled([r for r in records if s != "studio" or r["studio_samples"]], s) for s in sources},
               caveat="One room, one placement, one participant, cue-timed truth; decision windows overlap, "
                      "so pooled decision counts overstate independent evidence about 10x.")
    (RESULTS_DIR/"report.json").write_text(json.dumps(out, indent=1))
    print(f"{'trial':24} {'att':>3} {'acc':>7} {'false-vac':>9} {'false-occ':>9}")
    for r in records:
        o = r["metrics"]["occupancy"]["phase8"]
        print(f"{r['trial_id']:24} {r['attempt']:>3} {fmt(o['accuracy']):>7} {fmt(o['false_vacant_rate']):>9} {fmt(o['false_occupied_rate']):>9}")
    print("\nPooled occupancy:")
    for s, o in out["pooled"].items():
        print(f"  {s:22} n={o['scored_decisions']:>5} acc {fmt(o['accuracy']):>7} false-vac {fmt(o['false_vacant_rate']):>7}"
              f" false-occ {fmt(o['false_occupied_rate']):>7} macroF1 {fmt(o['macro_f1']):>7}")
    print(f"\nSaved {RESULTS_DIR/'report.json'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("trial", choices=list(V.TRIALS))
    r.add_argument("--markers", default="1.0,2.0,3.0", help="T06 tape-measured distances from radar 1 (m)")
    r.add_argument("--participants", default="P01")
    r.add_argument("--note", default="")
    r.add_argument("--no-voice", action="store_true")
    r.add_argument("--no-studio", action="store_true")
    r.add_argument("--no-variants", action="store_true")
    r.add_argument("--dry-run", action="store_true", help="2 s prep, first 10 s only, temp folder, silent")
    rep = sub.add_parser("report")
    rep.add_argument("--all-attempts", action="store_true")
    args = p.parse_args()
    if args.cmd == "list":
        for tid, t in V.TRIALS.items():
            spec = V.build_trial(tid)
            print(f"{tid:22} {spec['duration_s']:>3}s + {t['prep_s']}s prep  people={t['people']}  {t['title']}")
    elif args.cmd == "run":
        sys.exit(run(args))
    else:
        report(args)


if __name__ == "__main__":
    main()
