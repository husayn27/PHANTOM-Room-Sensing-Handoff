"""Phase 10 evaluation: the phase 9 (raw) zone estimate against the phase 10 stabilized estimate. Exploratory.

Both estimates come from the same Live9 decisions: every accepted phase 7 trial is replayed with a simulated clock
at the live cadence (one decision per 0.4 s; static trials use held-out-block experts, as in phase 9), and collector
journals are replayed in LIVE mode the way phantom_history.py does. There is no position ground truth and the room
layout is ILLUSTRATIVE, so nothing here measures localization accuracy. What is measured:
- stability while a person was instructed to stand still (STATIONARY trials): zone changes per minute, range spread,
  range jumps and centroid movement;
- responsiveness while walking: lag and error of each range input against a centred (non-causal) median of the
  moving-target range, which is the best available stand-in for the person's range;
- entry and exit: when each estimate appears, and how fast each label reacts once walking resumes;
- a SIMULATED relocation built by splicing two still recordings from different spots, with the motion cue either
  present or missing, to measure how long the stabilized label takes to follow.
The phase 10 parameters were designed on these same recordings, so this is not an independent test.
"""
import argparse
from collections import Counter
import heapq
import json
import math
from pathlib import Path
import time

import numpy as np

import phantom_adaptive as A
import phantom_eval9 as E9
import phantom_five_prelim as P7
import phantom_history as H
import phantom_live9 as L
import phantom_spatial as S
import phantom_spatial10 as SP
import phantom_temporal as T
from phantom_recording import write_new

NS = 1_000_000_000
STATUS = "EXPLORATORY_WITHIN_SESSION"
CAVEAT = ("One visit, one room, one participant, an ILLUSTRATIVE layout and no position ground truth. Phase 10 "
          "parameters were designed on these recordings; the relocation test is SIMULATED by splicing recordings. "
          "Stability and lag are measured, localization accuracy is not.")
GUARD_S = (4., 2.)
HALF_GATE_M = S.GATE_M/2
REF_HALF_S = .5
LAGS_S = [round(.2*k, 1) for k in range(16)]


def rows_from(app, at, start, frames, seen):
    """One decision row plus any new radar frames from the stabilized tracker's debug buffer."""
    p9 = app.p9
    if not p9 or p9["track"]["t_ns"] != at:
        return None
    for r in SP.RADARS:
        for x in app.stable.debug[r]:
            if x[0] > seen[r]:
                frames[r].append(((x[0]-start)/NS,)+tuple(x[1:]))
                seen[r] = x[0]
    tr, e9, e10 = p9["track"], p9["estimate"], p9.get("estimate10")
    radars = {}
    for r in SP.RADARS:
        d, o = tr["radars"].get(r), (e10 or {}).get("radars", {}).get(r) or {}
        radars[r] = dict(engaged=bool(d and d["engaged"]), phase9_m=d["distance_m"] if d else None,
                         filtered_m=o.get("dominant_m"), track_m=o.get("range_m"), status=o.get("status"))
    c9 = SP.raw_centroid(e9)
    return dict(t=at, s=round((at-start)/NS, 2), state=tr["state"], label8=app.result["adaptive"]["label"],
                mode=app.stable.mode, cue=(e10 or {}).get("activity", {}).get("fast_cue"),
                raw=SP.raw_label(e9), stable=None if e10 is None else tuple(e10["zone"]),
                raw_c=c9, stable_c=None if e10 is None else tuple(e10["centroid_m"]),
                raw_area=None if not e9 or not e9.get("cells") else round(len(e9["cells"])*S.CELL_M**2, 2),
                stable_area=None if e10 is None else e10["credible_area_m2"],
                raw_consistent=None if not e9 else e9["consistent"],
                stable_consistent=None if e10 is None else e10["consistent"], radars=radars)


def play_trial(app, rid):
    trial = app.trials[rid]
    with app.lock:
        app.tamper = None
        app.tracker_cfg = dict(app.tracker_cfg, boundary_rule=False)
        app.sim = dict(missing=[], csi_drop=0., blind=None)
        app.fake_clock[0] = 0
        app.set_replay(rid, 1.)
    start, span, rows = trial["start_ns"], trial["end_ns"]-trial["start_ns"], []
    frames, seen, k = {r: [] for r in SP.RADARS}, {r: 0 for r in SP.RADARS}, 1
    while k*app.interval_ns < span:
        at = k*app.interval_ns
        k += 1
        app.fake_clock[0] = at
        app.decide_once()
        row = rows_from(app, start+at, start, frames, seen)
        if row:
            rows.append(row)
    return dict(rows=rows, frames=frames)


def play_journal(deployment, recordings, source, max_s=None, step_s=.4):
    """LIVE-mode replay of a collector acquisition, as phantom_history.analyse does, keeping decision rows."""
    source = Path(source)
    app = L.create(deployment, recordings, source=source, data=None, interval_s=step_s)
    clock = [0]
    app.clock = lambda: clock[0]
    app.set_live()
    original = app.record
    app.record = lambda kind, payload, persist: original(kind, payload, False)
    streams = [H.journal(source/b/"events.jsonl", b, False) for b in A.RADARS]
    step = int(round(step_s*NS/A.STEP_NS))*A.STEP_NS
    rows, frames, seen = [], {r: [] for r in SP.RADARS}, {r: 0 for r in SP.RADARS}
    first = next_t = last = None

    def decide(at):
        clock[0] = at+A.STEP_NS
        app.decide_once()
        row = rows_from(app, at, first, frames, seen)
        if row:
            rows.append(row)
    for host_ns, board, e in heapq.merge(*streams, key=lambda x: x[0]):
        if host_ns:
            first = first or host_ns
            if max_s and host_ns-first > max_s*NS:
                break
            last = host_ns
            if next_t is None:
                next_t = (host_ns+A.WINDOW_NS)//A.STEP_NS*A.STEP_NS
            while host_ns > next_t+A.STEP_NS:
                decide(next_t)
                next_t += step
            clock[0] = max(clock[0], host_ns)
        app.accept(board, e)
    return dict(rows=rows, frames=frames, first_ns=first, last_ns=last, span_s=round((last-first)/NS, 1))


def label_stats(rows, key):
    c, s = SP.count_changes(rows, key)
    labels = [r[key] for r in rows if r[key] is not None]
    modal = Counter(labels).most_common(1)[0] if labels else (None, 0)
    return dict(changes=c, seconds=round(s, 1), per_min=SP.per_minute(c, s), distinct=len(set(labels)),
                modal=None if modal[0] is None else list(modal[0]), modal_fraction=round(modal[1]/len(rows), 3) if rows else None,
                missing_fraction=round(1-len(labels)/len(rows), 3) if rows else None)


def centroid_stats(rows, key):
    pts = [r[key] for r in rows if r[key] is not None]
    if len(pts) < 3:
        return None
    a = np.asarray(pts, float)
    steps = [math.dist(p, q) for p, q in zip(pts, pts[1:])]
    return dict(n=len(pts), rms_radius_m=round(float(np.sqrt(((a-a.mean(0))**2).sum(1).mean())), 3),
                step_median_m=round(float(np.median(steps)), 3), step_p95_m=round(float(np.percentile(steps, 95)), 3),
                step_max_m=round(float(max(steps)), 3))


def range_stats(rows, frames, radar):
    out = {}
    for key in ("phase9_m", "filtered_m"):
        v = [r["radars"][radar][key] for r in rows if r["radars"][radar][key] is not None and
             (key == "filtered_m" or r["radars"][radar]["engaged"])]
        if len(v) < 3:
            out[key] = None
            continue
        d = np.abs(np.diff(v))
        out[key] = dict(n=len(v), median_m=round(float(np.median(v)), 3), std_m=round(float(np.std(v)), 3),
                        p95_abs_dev_m=round(float(np.percentile(np.abs(np.subtract(v, np.median(v))), 95)), 3),
                        jumps_over_half_gate=int((d > HALF_GATE_M).sum()))
    st = [f[1]/100 for f in frames[radar] if f[1] is not None]
    out["stationary_frames"] = None if len(st) < 3 else dict(
        n=len(st), median_m=round(float(np.median(st)), 3), std_m=round(float(np.std(st)), 3),
        hops_over_gate=int((np.abs(np.diff(st)) >= S.GATE_M).sum()))
    return out


def window(run, lo, hi):
    rows = [r for r in run["rows"] if lo <= r["s"] <= hi]
    frames = {k: [f for f in v if lo <= f[0] <= hi] for k, v in run["frames"].items()}
    return rows, frames


def still_summary(rows, frames):
    return dict(decisions=len(rows), modes=dict(Counter(r["mode"] for r in rows)),
                raw=label_stats(rows, "raw"), stable=label_stats(rows, "stable"),
                centroid=dict(raw=centroid_stats(rows, "raw_c"), stable=centroid_stats(rows, "stable_c")),
                area_m2=dict(raw=median([r["raw_area"] for r in rows]), stable=median([r["stable_area"] for r in rows])),
                inconsistent=dict(raw=sum(r["raw_consistent"] is False for r in rows),
                                  stable=sum(r["stable_consistent"] is False for r in rows)),
                ranges={r: range_stats(rows, frames, r) for r in SP.RADARS})


def median(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 3) if v else None


def reference(frames, radar, t):
    """Centred median of moving-target ranges within REF_HALF_S of t (needs 3 frames)."""
    v = [f[2]/100 for f in frames[radar] if f[2] is not None and abs(f[0]-t) <= REF_HALF_S]
    return float(np.median(v)) if len(v) >= 3 else None


def lag_stats(rows, frames, radar, key):
    """Lag (s) minimizing the median absolute error between a causal range input and the centred reference."""
    use = [(r["s"], r["radars"][radar][key]) for r in rows if r["radars"][radar][key] is not None and
           (key == "filtered_m" or r["radars"][radar]["engaged"])]
    if len(use) < 10:
        return None
    best = None
    for lag in LAGS_S:
        err = [abs(v-ref) for s, v in use if (ref := reference(frames, radar, s-lag)) is not None]
        if len(err) >= 10:
            m = float(np.median(err))
            if best is None or m < best[1]:
                best = (lag, m, len(err))
    zero = [abs(v-ref) for s, v in use if (ref := reference(frames, radar, s)) is not None]
    return dict(n=len(use), best_lag_s=best and best[0], error_at_best_lag_m=best and round(best[1], 3),
                median_error_m=round(float(np.median(zero)), 3) if zero else None,
                p90_error_m=round(float(np.percentile(zero, 90)), 3) if zero else None)


def walking_summary(rows, frames):
    return dict(decisions=len(rows), modes=dict(Counter(r["mode"] for r in rows)),
                raw=label_stats(rows, "raw"), stable=label_stats(rows, "stable"),
                centroid=dict(raw=centroid_stats(rows, "raw_c"), stable=centroid_stats(rows, "stable_c")),
                area_m2=dict(raw=median([r["raw_area"] for r in rows]), stable=median([r["stable_area"] for r in rows])),
                range_vs_reference={r: dict(phase9=lag_stats(rows, frames, r, "phase9_m"),
                                            filtered=lag_stats(rows, frames, r, "filtered_m")) for r in SP.RADARS},
                reference="Centred median (+/-0.5 s) of the moving-target range; not ground truth")


def first_s(rows, after, test):
    return next((r["s"] for r in rows if r["s"] >= after and test(r)), None)


def zoned(label):
    return label is not None and label[0] not in ("BROAD", "OUTSIDE")


def entry_exit_summary(run):
    rows = run["rows"]
    onset = first_s(rows, 0, lambda r: r["state"] in ("ENTERING", "OCCUPIED"))
    _, lo, hi = P7.ENTRY_EXIT_REFERENCE[1]
    still = [r for r in rows if lo <= r["s"] <= hi]
    moved = first_s(rows, hi-4, lambda r: r["mode"] == "MOVING")
    before = lambda key: next((r[key] for r in reversed(rows) if moved is not None and r["s"] < moved and r[key]), None)
    raw0, st0 = before("raw"), before("stable")
    return dict(
        tracker_onset_s=onset,
        raw_first_estimate_s=first_s(rows, 0, lambda r: r["raw"] is not None),
        stable_first_estimate_s=first_s(rows, 0, lambda r: r["stable"] is not None),
        stable_first_zone_s=first_s(rows, 0, lambda r: zoned(r["stable"])),
        occupied_window=dict(seconds=[lo, hi], raw=label_stats(still, "raw"), stable=label_stats(still, "stable"),
                             modes=dict(Counter(r["mode"] for r in still))),
        exit=dict(walking_detected_s=moved,
                  raw_label_before=raw0 and list(raw0), stable_label_before=st0 and list(st0),
                  raw_first_change_s=first_s(rows, moved, lambda r: r["raw"] != raw0) if moved else None,
                  stable_first_change_s=first_s(rows, moved, lambda r: r["stable"] != st0) if moved else None),
        basis="Planned cue windows (vacant 2-9 s, occupied 13-29 s, vacant 36-48 s), not measured crossings")


def splice(a, b, a_s, b_s):
    """Radar frames of a (a_s seconds after its guard) then b (b_s seconds after its guard), re-timed so that a
    starts at 0 and b starts at a_s. SIMULATED: the person never walked between the two spots."""
    a0, b0 = a["start_ns"]+int(GUARD_S[0]*NS), b["start_ns"]+int(GUARD_S[0]*NS)
    out = {}
    for r in SP.RADARS:
        pa = [dict(p, host_ns=p["host_ns"]-a0) for p in a["points"][r] if a0 <= p["host_ns"] < a0+a_s*NS]
        pb = [dict(p, host_ns=p["host_ns"]-b0+int(a_s*NS)) for p in b["points"][r] if b0 <= p["host_ns"] < b0+b_s*NS]
        out[r] = pa+pb
    return out


def relocation(a, b, room, motion, a_s=20., b_s=20., cue_s=2.):
    """Stabilized and raw labels across a spliced relocation. motion: whether the walking cue is supplied
    (as an oracle WALKING label for cue_s after the join) or missing (STATIONARY throughout)."""
    pts = splice(a, b, a_s, b_s)
    join = int(a_s*NS)
    tr = SP.SpatialTracker(room)
    rows, end = [], int(A.WINDOW_NS)
    stop = int((a_s+b_s)*NS)
    while end <= stop:
        dyn = T.dynamics(pts, end)
        label = "WALKING" if motion and join <= end < join+int(cue_s*NS) else "STATIONARY"
        roles = {r: None if d is None else dict(engaged=d["engaged"], clear=d["clear"]) for r, d in dyn.items()}
        e10 = tr.update(end, pts, label, "OCCUPIED", (), roles, True)
        e9 = room.estimate({r: dict(distance_m=d["distance"], engaged=d["engaged"]) if d else None for r, d in dyn.items()})
        row = dict(t=end, s=round((end-join)/NS, 2), mode=tr.mode, raw=SP.raw_label(e9),
                   stable=None if e10 is None else tuple(e10["zone"]))
        for r in SP.RADARS:
            d, o = dyn.get(r), ((e10 or {}).get("radars") or {}).get(r) or {}
            row["phase9_"+r] = d["distance"] if d and d["engaged"] else None
            row["filtered_"+r] = o.get("dominant_m")
        rows.append(row)
        end += 400_000_000
    post = [r for r in rows if r["s"] >= 0]
    after = [r for r in rows if r["s"] >= b_s-6]
    target = {k: Counter(r[k] for r in after if r[k]).most_common(1)[0][0] for k in ("raw", "stable")}
    pre = [r for r in rows if -6 <= r["s"] < 0]
    origin = {k: Counter(r[k] for r in pre if r[k]).most_common(1)[0][0] for k in ("raw", "stable")}
    hold = 8

    def settle(test):
        """First time after the join from which test holds for hold decisions (3.2 s)."""
        for i, r in enumerate(post):
            if len(post[i:i+hold]) == hold and all(test(x) for x in post[i:i+hold]):
                return r["s"]
        return None
    ranges = {}
    for r in SP.RADARS:
        st = [p["values"]["stationary_distance_cm"]/100 for p in b["points"][r]
              if p.get("values") and SP.target_bits(p["values"]) & 2]
        a_st = [p["values"]["stationary_distance_cm"]/100 for p in a["points"][r]
                if p.get("values") and SP.target_bits(p["values"]) & 2]
        if len(st) < 10 or len(a_st) < 10:
            continue
        goal = float(np.median(st))
        near = lambda k: (lambda x: x[k] is not None and abs(x[k]-goal) <= HALF_GATE_M/1.5)
        ranges[r] = dict(from_m=round(float(np.median(a_st)), 2), to_m=round(goal, 2),
                         phase9_settle_s=settle(near("phase9_"+r)), filtered_settle_s=settle(near("filtered_"+r)))
    return dict(motion_cue="supplied" if motion else "missing", origin={k: list(v) for k, v in origin.items()},
                final={k: list(v) for k, v in target.items()},
                zone_changed=dict(raw=origin["raw"] != target["raw"], stable=origin["stable"] != target["stable"]),
                settle_s=dict(raw=settle(lambda x: x["raw"] == target["raw"]),
                              stable=settle(lambda x: x["stable"] == target["stable"])),
                range_settle=dict(tolerance_m=round(HALF_GATE_M/1.5, 2), radars=ranges),
                rows=[dict(s=r["s"], mode=r["mode"], raw=r["raw"] and list(r["raw"]), stable=r["stable"] and list(r["stable"]))
                      for r in rows])


def compact(run, every=1):
    keep = ("s", "state", "label8", "mode", "raw", "stable", "raw_c", "stable_c", "raw_area", "stable_area")
    return dict(rows=[dict({k: (list(r[k]) if isinstance(r[k], tuple) else r[k]) for k in keep},
                           **{r_: dict(r["radars"][r_]) for r_ in SP.RADARS}) for r in run["rows"][::every]])


def run(deployment, recordings, output, sources=(), max_s=None):
    t0 = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    app = E9.app_for(deployment, recordings)
    trials = app.trials
    played = {rid: play_trial(app, rid) for rid in sorted(trials)}
    per = {}
    for rid, r in played.items():
        t = trials[rid]
        lo, hi = GUARD_S[0], t["duration_s"]-GUARD_S[1]
        rows, frames = window(r, lo, hi)
        if t["activity"] in ("STATIONARY", "ENVIRONMENT"):
            per[rid] = dict(role="still" if t["activity"] == "STATIONARY" else "supplementary_still",
                            window_s=[lo, hi], **still_summary(rows, frames))
        elif t["activity"] == "WALKING":
            per[rid] = dict(role="walking", window_s=[lo, hi], **walking_summary(rows, frames))
        elif t["activity"] == "ENTRY_EXIT":
            per[rid] = dict(role="entry_exit", **entry_exit_summary(r))
        else:
            per[rid] = dict(role="empty", decisions=len(rows), raw_estimates=sum(x["raw"] is not None for x in rows),
                            stable_estimates=sum(x["stable"] is not None for x in rows))

    def pooled(role, key):
        c = sum(per[k][key]["changes"] for k in per if per[k]["role"] == role)
        s = sum(per[k][key]["seconds"] for k in per if per[k]["role"] == role)
        return dict(changes=c, seconds=round(s, 1), per_min=SP.per_minute(c, s))
    by = {r: trials[r] for r in trials}
    st = sorted(r for r in by if by[r]["activity"] == "STATIONARY")
    reloc = []
    for a, b in ((st[0], "B03-06-ENVIRONMENT-A01"), ("B03-06-ENVIRONMENT-A01", st[0])):
        if b in by and a in by:
            for motion in (True, False):
                x = relocation(by[a], by[b], app.room, motion)
                reloc.append(dict(from_trial=a, to_trial=b, **{k: v for k, v in x.items() if k != "rows"}))
    live = {}
    for src in sources:
        j = play_journal(deployment, recordings, src, max_s)
        rows = j["rows"]
        still = [r for r in rows if r["mode"] == "STILL"]
        live[Path(src).name] = dict(
            span_s=j["span_s"], decisions=len(rows), modes=dict(Counter(r["mode"] for r in rows)),
            all=dict(raw=label_stats(rows, "raw"), stable=label_stats(rows, "stable")),
            still_mode=dict(raw=dict(zip(("changes", "seconds"), SP.count_changes(rows, "raw", True))),
                            stable=dict(zip(("changes", "seconds"), SP.count_changes(rows, "stable", True)))),
            still_centroid=dict(raw=centroid_stats(still, "raw_c"), stable=centroid_stats(still, "stable_c")),
            still_ranges={r: range_stats(still, j["frames"], r) for r in SP.RADARS},
            basis="Unlabeled LIVE data: STILL is the system's own activity mode (phase 8 STATIONARY, no recent "
                  "motion), not an instruction to the person")
        for k in ("raw", "stable"):
            d = live[Path(src).name]["still_mode"][k]
            d["per_min"] = SP.per_minute(d["changes"], d["seconds"])
        write_new(output/f"decisions-{Path(src).name}.json", dict(compact(j, 1), frames=j["frames"]))
    result = dict(
        status=STATUS, caveat=CAVEAT, host=A.versions(), config=SP.config(),
        method=dict(cadence_s=app.interval_ns/NS, guard_s=list(GUARD_S), half_gate_m=HALF_GATE_M,
                    raw="Phase 9 estimate (phantom_spatial.Room.estimate on the 1 s mean detection distance of "
                        "engaged radars); its label is the zone it names, or the top two zones it lists",
                    stable="Phase 10 estimate (phantom_spatial10.SpatialTracker), the shown zone after dwell",
                    zone_changes="Consecutive decisions with a label on both sides; a gap is not a change"),
        pooled=dict(still=dict(raw=pooled("still", "raw"), stable=pooled("still", "stable")),
                    walking=dict(raw=pooled("walking", "raw"), stable=pooled("walking", "stable"))),
        trials=per, relocation=reloc, live=live,
        runtime=dict(wall_s=round(time.perf_counter()-t0, 1), spatial10_ms=L.stats(app.perf10)))
    output.mkdir(parents=True, exist_ok=True)
    write_new(output/"evaluation.json", result)
    write_new(output/"decisions-trials.json", {rid: dict(compact(r), frames=r["frames"]) for rid, r in played.items()})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment", type=Path, help="Phase 8 run folder containing deployment.json")
    p.add_argument("--recordings", type=Path, required=True, help="Guided session folder (accepted trials)")
    p.add_argument("--output", type=Path, required=True, help="Phase 10 run folder (files must be new)")
    p.add_argument("--source", type=Path, action="append", default=[], help="Collector acquisition to replay (repeatable)")
    p.add_argument("--max-s", type=float, help="Replay at most this many seconds of each acquisition")
    args = p.parse_args()
    r = run(args.deployment, args.recordings, args.output, args.source, args.max_s)
    print(json.dumps(dict(pooled=r["pooled"], relocation=[{k: x[k] for k in ("from_trial", "to_trial", "motion_cue",
                                                                              "settle_s", "zone_changed")}
                                                          for x in r["relocation"]],
                          live={k: v["still_mode"] for k, v in r["live"].items()}, runtime=r["runtime"]), indent=1))


if __name__ == "__main__":
    main()
