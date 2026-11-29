"""Phase 9 acquisition history: the whole collector acquisition replayed through the Phase 9 pipeline.

The collector journals are read as a stream (read-only, constant memory, hash chain verified from entry 0, stopping
at the file size seen at start) and fed to the same Live9 service in LIVE mode with a simulated clock, so the
tracker, anomaly monitor, supervisor and automation see what they would have seen live. Outside the guided trials
there is no ground truth, so those outputs are system estimates. Inside the guided trials the instant reference
is used, but the final experts were trained on the static trials, so agreement there is in-sample for the engine.
"""
import argparse
from collections import Counter
import hashlib
import heapq
import json
import os
from pathlib import Path
import time

import numpy as np

import phantom_adaptive as A
import phantom_live9 as L
import phantom_temporal as T
from phantom_recording import ZERO, encode, write_new

NS = 1_000_000_000
STATUS = "EXPLORATORY_UNLABELED_HISTORY"
CAVEAT = ("Unlabeled acquisition history replayed through the Phase 9 pipeline. Outside the guided trials there "
          "is no ground truth: states, sessions and utilization are system estimates, not measurements. Link, stream "
          "and orientation findings come directly from the journals.")


def journal(path, board, verify=True):
    """Yields (host_ns, board, entry) up to the size at open; host_ns carries forward for entries without one."""
    index, previous, last = 0, ZERO, 0
    path = Path(path)
    limit = path.stat().st_size
    with path.open("rb") as f:
        while f.tell() < limit:
            line = f.readline()
            if not line.endswith(b"\n"):
                break
            e = json.loads(line)
            if verify:
                digest = e.pop("sha256")
                if hashlib.sha256(encode(e).encode()).hexdigest() != digest or e["index"] != index or \
                        e["previous"] != previous:
                    raise ValueError(f"{board} journal chain broken at entry {index}")
                index, previous = index+1, digest
                e["sha256"] = digest
            last = max(last, (e.get("payload") or {}).get("host_ns") or 0)
            yield last, board, e


def tilt_now(app, t):
    acc = [p["values"]["xyz_m_s2"] for p in app.buffers["accelerometer1"] if t-2*NS < p["host_ns"] <= t and p["values"]]
    if len(acc) < 10:
        return None, None
    g = np.mean(acc, 0)
    from phantom_anomaly import angle
    return angle(g, app.training["gravity_m_s2"]), g.tolist()


def rssi_now(app, t):
    r = [p["values"]["rssi"] for p in app.buffers["csi1"] if t-10*NS < p["host_ns"] <= t and p["values"]]
    return float(np.mean(r)) if r else None


def analyse(deployment, recordings, source, step_s=.4, verify=True, progress=None, max_s=None):
    source = Path(source)
    app = L.create(deployment, recordings, source=source, data=None, interval_s=step_s)
    clock = [0]
    app.clock = lambda: clock[0]
    app.set_live()
    collected = []
    original = app.record

    def record(kind, payload, persist):
        original(kind, payload, False)
        collected.append(dict(payload, source=kind))
    app.record = record
    trials = sorted(app.trials.values(), key=lambda t: t["start_ns"])
    sizes = {b: (source/b/"events.jsonl").stat().st_size for b in A.RADARS}
    streams = [journal(source/b/"events.jsonl", b, verify) for b in A.RADARS]
    merged = heapq.merge(*streams, key=lambda x: x[0])
    step = int(round(step_s*NS/A.STEP_NS))*A.STEP_NS
    counts, entries = Counter(), Counter()
    first = last = next_t = None
    segments, minute, links, link_state = [], [], {b: [] for b in A.RADARS}, {}
    agreement = {t["recording_id"]: dict(instants=0, tracker=0, phase8=0, unknown=0) for t in trials}
    timer, wall0, cpu0 = [], time.perf_counter(), time.process_time()
    next_minute = None

    def decide(at):
        clock[0] = at+A.STEP_NS
        t0 = time.perf_counter()
        app.decide_once()
        timer.append(time.perf_counter()-t0)
        p9 = app.p9
        if not p9 or p9["track"]["t_ns"] != at:
            return
        state = p9["track"]["state"]
        if segments and segments[-1][2] == state:
            segments[-1][1] = at
        else:
            segments.append([at, at, state])
        trial = next((t for t in trials if t["start_ns"] <= at <= t["end_ns"]), None)
        if trial:
            ref = L.instant_reference(trial, at)
            if ref:
                a = agreement[trial["recording_id"]]
                a["instants"] += 1
                a["tracker"] += L.occupied_like(state) == ref["occupancy"]
                a["phase8"] += p9["track"]["phase8_occupancy"] == ref["occupancy"]
                a["unknown"] += state == "UNKNOWN"

    for host_ns, board, e in merged:
        entries[board] += 1
        counts[e["kind"]] += 1
        if host_ns:
            first = first or host_ns
            if max_s and host_ns-first > max_s*NS:
                break
            last = host_ns
            if next_t is None:
                next_t = (host_ns+A.WINDOW_NS)//A.STEP_NS*A.STEP_NS
                next_minute = host_ns+60*NS
            while host_ns > next_t+A.STEP_NS:
                decide(next_t)
                next_t += step
            if host_ns >= next_minute:
                tilt, g = tilt_now(app, host_ns)
                minute.append(dict(t_ns=host_ns, tilt_deg=None if tilt is None else round(tilt, 2),
                                   gravity=None if g is None else [round(x, 3) for x in g],
                                   rssi=None if rssi_now(app, host_ns) is None else round(rssi_now(app, host_ns), 1),
                                   state=app.p9["track"]["state"] if app.p9 else None))
                next_minute += 60*NS
                if progress:
                    progress(host_ns-first, len(timer))
            clock[0] = max(clock[0], host_ns)
        app.accept(board, e)
        if e["kind"] == "connection":
            s = e["payload"].get("state")
            prev = link_state.get(board)
            if s == "connected" and prev != "connected":
                links[board].append([host_ns, None])
            elif s != "connected" and prev == "connected" and links[board]:
                links[board][-1][1] = host_ns
            link_state[board] = s
    if next_t is not None:
        while next_t+A.STEP_NS <= last:
            decide(next_t)
            next_t += step
    return app, dict(collected=collected, counts=counts, entries=entries, first=first, last=last, segments=segments,
                     minute=minute, links=links, agreement=agreement, timer=timer, sizes=sizes,
                     wall_s=time.perf_counter()-wall0, cpu_s=time.process_time()-cpu0, trials=trials)


def summarize(app, r, source, verify):
    first, last = r["first"], r["last"]
    offset = time.time_ns()-time.monotonic_ns()
    wall = lambda ns: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((ns+offset)/NS))
    rel = lambda ns: round((ns-first)/NS, 1)
    events = r["collected"]
    by_kind = Counter(f"{e['source']}:{e.get('kind')}" for e in events)
    raised = [e for e in events if e["source"] == "anomaly" and e["kind"] == "RAISED"]
    cleared = {}
    for e in events:
        if e["source"] == "anomaly":
            cleared.setdefault(e["code"], []).append(e)
    anomalies = {}
    for code, es in cleared.items():
        active, start = 0, None
        for e in es:
            if e["kind"] == "RAISED":
                start = e["t_ns"]
            elif start is not None:
                active += e["t_ns"]-start
                start = None
        if start is not None:
            active += last-start
        anomalies[code] = dict(raised=sum(e["kind"] == "RAISED" for e in es), active_s=round(active/NS, 1),
                               severity=es[0]["severity"], first=wall(es[0]["t_ns"]), message=es[0]["message"])
    links = {}
    for b, iv in r["links"].items():
        up = [(a, z if z is not None else last) for a, z in iv]
        connected = sum(z-a for a, z in up)
        gaps = [(down, back) for (_, down), (back, _) in zip(up, up[1:])]
        ended = bool(iv and iv[-1][1] is not None)
        links[b] = dict(connections=len(iv), connected_s=round(connected/NS, 1),
                        connected_fraction=round(connected/max(last-first, 1), 3),
                        reconnects=max(0, len(iv)-1), disconnected_at_end=ended,
                        disconnected_since=wall(iv[-1][1]) if ended else None,
                        final_outage_s=round((last-iv[-1][1])/NS, 1) if ended else 0.,
                        longest_gap_s=round(max((back-down for down, back in gaps), default=0)/NS, 1),
                        gaps=[dict(start=wall(down), duration_s=round((back-down)/NS, 1)) for down, back in gaps][-30:])
    tilts = [m for m in r["minute"] if m["tilt_deg"] is not None]
    changes = []
    for a, b in zip(tilts, tilts[1:]):
        from phantom_anomaly import angle
        d = angle(a["gravity"], b["gravity"])
        if d > 5:
            changes.append(dict(at=wall(b["t_ns"]), t_s=rel(b["t_ns"]), turned_deg=round(d, 1),
                                tilt_from_training_deg=b["tilt_deg"]))
    trials = []
    for t in r["trials"]:
        a = r["agreement"][t["recording_id"]]
        if a["instants"]:
            trials.append(dict(recording_id=t["recording_id"], kind=t["kind"], at=wall(t["start_ns"]),
                               in_sample_engine=t["kind"] == "static", **a,
                               tracker_agreement=round(a["tracker"]/a["instants"], 3),
                               phase8_agreement=round(a["phase8"]/a["instants"], 3)))
    timeline = [[rel(a), rel(z), s] for a, z, s in r["segments"]]
    ana = app.analytics.summary(last)
    notes = []
    for b, v in links.items():
        name = "TX board (radar 1)" if b == "radar1" else "RX board (radar 2, CSI, accelerometer, light)"
        if v["disconnected_at_end"]:
            notes.append(f"{name} disconnected since {v['disconnected_since']} and not back by the end of the read "
                         f"({v['final_outage_s']/60:.0f} min); the collector kept retrying")
        if v["reconnects"]:
            notes.append(f"{name} reconnected {v['reconnects']} times; longest gap {v['longest_gap_s']:.0f} s")
    for c in changes:
        notes.append(f"RX board orientation changed by {c['turned_deg']:.0f} degrees around {c['at']} "
                     f"(now {c['tilt_from_training_deg']:.0f} degrees from the training placement)")
    if tilts and tilts[-1]["tilt_deg"] > 2:
        notes.append(f"At the end of the read the RX board was {tilts[-1]['tilt_deg']:.0f} degrees from the "
                     "training placement, so live decisions there are outside the training conditions")
    times = np.array(r["timer"])*1000
    return dict(
        status=STATUS, caveat=CAVEAT,
        source=dict(path=str(source), bytes_read=r["sizes"], entries=dict(r["entries"]), kinds=dict(r["counts"]),
                    hash_chain_verified=verify, read_only=True,
                    rule="Read up to the file size seen at start; the collector kept writing during the read"),
        span=dict(start=wall(first), end=wall(last), hours=round((last-first)/NS/3600, 2),
                  clock="Host monotonic clock mapped to wall time with the current offset; approximate if the Mac slept"),
        analytics={k: ana[k] for k in ("observed_s", "known_s", "seconds", "utilization", "unknown_fraction",
                                       "activity_seconds", "sessions", "complete_sessions", "median_session_s",
                                       "longest_session_s", "entries", "exits", "hours", "basis")},
        sessions=[dict(start=wall(s["start_ns"]), duration_s=s["duration_s"], start_kind=s["start"], end_kind=s["end"])
                  for s in app.analytics.sessions][-200:],
        anomalies=anomalies, events_by_kind=dict(by_kind), links=links, orientation=dict(
            changes=changes, final_tilt_deg=tilts[-1]["tilt_deg"] if tilts else None,
            minutes=[[rel(m["t_ns"]), m["tilt_deg"], m["rssi"]] for m in r["minute"]]),
        trials=trials, trials_basis=("Instant reference inside guided trials only. Static trials were used to train "
                                     "the final experts, so those rows are in-sample for the engine; event trials were "
                                     "never trained on. Planned cue times, not measured crossings, for entry/exit."),
        timeline=timeline, notes=notes,
        performance=dict(decisions=len(times), step_s=app.interval_ns/NS,
                         decision_ms=dict(median=float(np.median(times)), p95=float(np.percentile(times, 95)),
                                          max=float(times.max())) if len(times) else None,
                         wall_s=round(r["wall_s"], 1), cpu_s=round(r["cpu_s"], 1), host=A.versions()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path, help="Phase 8 run folder containing deployment.json")
    p.add_argument("source", type=Path, help="Collector acquisition folder (read-only)")
    p.add_argument("--recordings", type=Path, required=True, help="Guided session folder (trial times and labels)")
    p.add_argument("--output", type=Path, required=True, help="Summary JSON (new file)")
    p.add_argument("--events", type=Path, help="Optional JSONL of every pipeline event (new file)")
    p.add_argument("--step", type=float, default=.4, help="Seconds of data between decisions (multiple of 0.2)")
    p.add_argument("--no-verify", action="store_true", help="Skip hash chain verification (faster)")
    p.add_argument("--max-hours", type=float, help="Stop after this much data (smoke tests)")
    args = p.parse_args()
    if args.output.exists() or (args.events and args.events.exists()):
        raise SystemExit("Output exists; choose a new file")
    started = time.time()

    def progress(span_ns, n):
        if n % 3000 < 150:
            print(f"{span_ns/NS/3600:.2f} h of data, {n} decisions, {time.time()-started:.0f} s", flush=True)
    app, r = analyse(args.deployment, args.recordings, args.source, args.step, not args.no_verify, progress,
                     args.max_hours*3600 if args.max_hours else None)
    out = summarize(app, r, args.source, not args.no_verify)
    write_new(args.output, out)
    if args.events:
        with args.events.open("x") as f:
            for e in r["collected"]:
                f.write(encode(e)+"\n")
    print(json.dumps(dict(span=out["span"], notes=out["notes"], analytics=out["analytics"]["seconds"],
                          performance=out["performance"]), indent=1))


if __name__ == "__main__":
    main()
