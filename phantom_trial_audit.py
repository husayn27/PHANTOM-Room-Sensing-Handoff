"""Phase 1 dataset audit: trial-level quality audit of a journal acquisition.

Stages:
  A  Access verification + per-sensor event index (hardware-independent; saves
     events-index.npz so later phases never re-parse JSON).
  B  Trial window mapping (wall-clock trial journal -> monotonic journal domain
     via a measured constant offset) + per-trial per-sensor quality stats.
  C  Verdicts: valid / questionable / invalid with documented thresholds.
  D  Split hygiene verification + frozen machine-readable dataset manifest.

Usage:
  python3 phantom_trial_audit.py --acq <acquisition dir> --trials <trials.jsonl> \
      --out <report dir> [--index-only]
"""
import argparse
import collections
import hashlib
import json
import os
import time

import numpy as np

SCHEMA = "phantom-trial-audit-v1"
DATA_SENSORS = ("radar1", "radar2", "csi1", "accelerometer1", "light1")
EXPECTED_HZ = {"radar1": 10.0, "radar2": 10.0, "csi1": 20.0,
               "accelerometer1": 10.0, "light1": 10.0}
# Boards: radar1 journal carries radar1 packets; radar2 journal carries radar2,
# csi1 and the multiplexed peripheral packets (accelerometer1 + light1).
BOARD_SENSORS = {"radar1": ("radar1",), "radar2": ("radar2", "csi1", "peripheral")}

# Verdict thresholds (documented in the report; do not tune silently).
MIN_DURATION_S = 5.0          # below -> invalid
QUESTIONABLE_DURATION_S = 8.0
VALID_MIN_RATE = 0.90         # achieved/expected per sensor
QUESTIONABLE_MIN_RATE = 0.70
INVALID_GAP_S = 2.0
QUESTIONABLE_GAP_S = 1.0
TRIM_MARGIN_S = 1.0           # boundary uncertainty guard (offset +/-0.5 s)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------- stage A
def build_index(acq):
    """Parse both board journals; return per-sensor ns arrays + event log."""
    index = {}
    events = []
    for board in ("radar1", "radar2"):
        path = os.path.join(acq, board, "events.jsonl")
        per = collections.defaultdict(list)
        kinds = collections.Counter()
        parse_errors = 0
        with open(path) as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    parse_errors += 1
                    continue
                kind = e.get("kind")
                kinds[kind] += 1
                p = e.get("payload") or {}
                host_ns = p.get("host_ns")
                if kind == "packet":
                    per[p.get("sensor")].append(
                        (host_ns, p.get("sequence", p.get("host_frame_sequence"))))
                elif kind == "csi_packet":
                    per["csi1"].append((host_ns, p.get("sequence")))
                elif kind == "peripheral_packet":
                    # One packet carries both aux sensors; errors dict flags health.
                    errs = p.get("errors") or {}
                    if errs.get("accelerometer1", 1) == 0:
                        per["accelerometer1"].append((host_ns, p.get("sequence")))
                    if errs.get("light1", 1) == 0:
                        per["light1"].append((host_ns, p.get("sequence")))
                elif kind in ("segment", "fault", "connection", "health", "stop"):
                    events.append(dict(board=board, kind=kind, host_ns=host_ns,
                                       reason=p.get("reason") or p.get("status") or p.get("state"),
                                       epoch=p.get("epoch")))
        index[board] = dict(
            kinds=dict(kinds), parse_errors=parse_errors,
            sensors={s: dict(host_ns=np.array([t for t, _ in v], dtype=np.int64),
                             sequence=np.array([q for _, q in v], dtype=np.int64))
                     for s, v in per.items()})
    # unify peripheral naming: radar2 board key holds radar2/csi1/accelerometer1/light1
    sensors = {}
    for board, data in index.items():
        for s, arr in data["sensors"].items():
            sensors[s] = arr
    return dict(sensors=sensors, boards=index, events=events)


def index_stats(index):
    out = {}
    for s, arr in index["sensors"].items():
        t = arr["host_ns"]
        if len(t) < 2:
            out[s] = dict(packets=len(t))
            continue
        span = (t[-1] - t[0]) / 1e9
        gaps = np.diff(t) / 1e9
        mono = bool(np.all(np.diff(t) > 0))
        out[s] = dict(packets=len(t), span_s=round(span, 2),
                      hz=round((len(t) - 1) / span, 3) if span > 0 else None,
                      max_gap_s=round(float(gaps.max()), 3),
                      gaps_over_1s=int((gaps > 1.0).sum()),
                      monotonic=mono,
                      expected_hz=EXPECTED_HZ.get(s))
    return out


# ----------------------------------------------------------------- stage B
def map_trials(trials, index, offset_ns, trim_s=TRIM_MARGIN_S):
    """Per-trial quality stats in the journal (monotonic) domain."""
    sensors = index["sensors"]
    out = []
    for rec in trials:
        w0 = rec.get("start_ns"); w1 = rec.get("end_ns")
        entry = dict(trial_id=rec["trial_id"], status=rec["status"],
                     split=rec.get("split"), repetition=rec.get("repetition"),
                     occupant_count=rec["occupant_count"],
                     participants=rec.get("participants"),
                     two_person_activity=rec.get("two_person_activity"),
                     activity=rec.get("activity"),
                     spatial_tag=rec.get("spatial_tag"),
                     distance_m=rec.get("distance_m"),
                     duration_s=rec.get("duration_s"),
                     skip_reason=rec.get("skip_reason"))
        if rec["status"] != "done" or w0 is None or w1 is None:
            entry["verdict"] = "skipped"
            out.append(entry)
            continue
        m0 = w0 - offset_ns; m1 = w1 - offset_ns
        t0 = m0 + int(trim_s * 1e9); t1 = m1 - int(trim_s * 1e9)
        entry.update(start_mono_ns=int(m0), end_mono_ns=int(m1),
                     trimmed_ns=int(t1 - t0))
        stats = {}
        worst_gap = 0.0
        epochs = set()
        for s, arr in sensors.items():
            t = arr["host_ns"]
            sel = t[(t >= t0) & (t <= t1)]
            dur = max((t1 - t0) / 1e9, 1e-9)
            hz = len(sel) / dur
            exp = EXPECTED_HZ.get(s) or 10.0
            gaps = np.diff(sel) / 1e9 if len(sel) > 1 else np.array([])
            max_gap = float(gaps.max()) if len(gaps) else dur
            worst_gap = max(worst_gap, max_gap)
            stats[s] = dict(packets=int(len(sel)), hz=round(hz, 2),
                            rate_ratio=round(hz / exp, 3),
                            max_gap_s=round(max_gap, 3),
                            gaps_over_1s=int((gaps > 1.0).sum()))
        # epochs touched by the RAW window (interruption detection)
        for ev in index["events"]:
            if ev["kind"] in ("segment", "fault") and ev["host_ns"] and m0 <= ev["host_ns"] <= m1:
                epochs.add((ev["board"], ev["kind"], ev["reason"]))
        entry["sensors"] = stats
        entry["worst_gap_s"] = round(worst_gap, 3)
        entry["in_window_events"] = sorted(map(str, epochs))
        out.append(entry)
    return out


# ----------------------------------------------------------------- stage C
def verdict(entry):
    if entry.get("verdict") == "skipped":
        return "skipped", []
    reasons = []
    dur = entry.get("duration_s") or 0
    if dur < MIN_DURATION_S:
        return "invalid", [f"duration {dur:.1f}s < {MIN_DURATION_S}s"]
    if entry["worst_gap_s"] > INVALID_GAP_S:
        reasons.append(f"gap {entry['worst_gap_s']}s > {INVALID_GAP_S}s")
        return "invalid", reasons
    ratios = [st["rate_ratio"] for st in entry["sensors"].values()]
    min_ratio = min(ratios) if ratios else 0.0
    if min_ratio < QUESTIONABLE_MIN_RATE:
        return "invalid", [f"min sensor rate {min_ratio:.2f} < {QUESTIONABLE_MIN_RATE}"]
    if entry["in_window_events"]:
        reasons.append("journal events inside window: " + "; ".join(entry["in_window_events"]))
    if dur < QUESTIONABLE_DURATION_S:
        reasons.append(f"short duration {dur:.1f}s")
    if entry["worst_gap_s"] > QUESTIONABLE_GAP_S:
        reasons.append(f"gap {entry['worst_gap_s']}s")
    if min_ratio < VALID_MIN_RATE:
        reasons.append(f"min sensor rate {min_ratio:.2f} < {VALID_MIN_RATE}")
    return ("questionable", reasons) if reasons else ("valid", [])


# ----------------------------------------------------------------- stage D
def split_audit(entries):
    """Group-leakage checks on the conductor-assigned splits."""
    problems = []
    groups = collections.defaultdict(list)
    for e in entries:
        if e["status"] != "done":
            continue
        key = (e["occupant_count"], e.get("two_person_activity"),
               tuple(sorted(a for a in (e["participants"] or {}).values() if a)),
               e["spatial_tag"], e.get("distance_m"))
        groups[key].append(e)
    # repeat chains (T002r1, T002r2, ...) must share the root trial's split
    roots = {e["trial_id"]: e for e in entries if e["status"] == "done"}
    for e in entries:
        tid = e["trial_id"]
        if len(tid) > 4 and tid[4] == "r":
            root = tid[:4]
            if root in roots and roots[root].get("split") != e.get("split"):
                problems.append(f"{tid} split {e.get('split')} != root {root} split {roots[root].get('split')}")
    # per-group split pattern should be train,train,test,...
    for key, members in groups.items():
        splits = [m["split"] for m in members]
        test_idx = [i for i, s in enumerate(splits) if s == "test"]
        for i in test_idx:
            if (i + 1) % 3 != 0 and len(members) >= 3:
                problems.append(f"group {key}: test at repetition {i+1} of {len(members)}")
    return problems, {str(k): [m["trial_id"] for m in v] for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acq", required=True)
    ap.add_argument("--trials")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset-ns", type=int, default=0,
                    help="wall-minus-monotonic offset (ns), measured via mtime anchor")
    ap.add_argument("--index-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    index = build_index(args.acq)
    stats = index_stats(index)
    np.savez_compressed(
        os.path.join(args.out, "events-index.npz"),
        **{f"{s}__{k}": v for s, a in index["sensors"].items() for k, v in a.items()})

    report = dict(schema=SCHEMA, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  acquisition=args.acq, offset_ns=args.offset_ns,
                  offset_uncertainty_s=0.5, trim_margin_s=TRIM_MARGIN_S,
                  journal_stats=stats,
                  board_kinds={b: d["kinds"] for b, d in index["boards"].items()},
                  parse_errors={b: d["parse_errors"] for b, d in index["boards"].items()},
                  journal_events=sorted(index["events"], key=lambda e: e["host_ns"] or 0))

    if not args.index_only:
        trials = [json.loads(l) for l in open(args.trials)]
        entries = map_trials(trials, index, args.offset_ns)
        for e in entries:
            v, reasons = verdict(e)
            e["verdict"] = v
            e["verdict_reasons"] = reasons
        problems, groups = split_audit(entries)
        done = [e for e in entries if e["status"] == "done"]
        counts = collections.Counter(e["verdict"] for e in entries)
        occ = collections.Counter(str(e["occupant_count"]) for e in done)
        splits = collections.Counter(e.get("split") for e in done)
        acts = collections.Counter(
            (e.get("two_person_activity") or e.get("activity")
             or "+".join(sorted(a for a in (e["participants"] or {}).values() if a)))
            for e in done)
        report.update(
            trial_count=len(entries), done=len(done),
            verdicts=dict(counts), occupant_distribution=dict(occ),
            split_distribution=dict(splits),
            activity_distribution=dict(sorted(acts.items())),
            total_done_duration_s=round(sum(e.get("duration_s") or 0 for e in done), 1),
            usable_valid=[e["trial_id"] for e in entries if e["verdict"] == "valid"],
            questionable={e["trial_id"]: e["verdict_reasons"] for e in entries if e["verdict"] == "questionable"},
            invalid={e["trial_id"]: e["verdict_reasons"] for e in entries if e["verdict"] == "invalid"},
            split_problems=problems, label_groups=groups,
            trials=entries,
            trials_sha256=sha256_file(args.trials))
        # Frozen manifest: the downstream dataset contract.
        manifest = dict(schema="phantom-dataset-v1", frozen_utc=report["generated_utc"],
                        acquisition=args.acq, trials_path=args.trials,
                        trials_sha256=report["trials_sha256"],
                        offset_ns=args.offset_ns, trim_margin_s=TRIM_MARGIN_S,
                        splits={s: [e["trial_id"] for e in done if e.get("split") == s]
                                for s in ("train", "test")},
                        verdicts={v: [e["trial_id"] for e in entries if e["verdict"] == v]
                                  for v in ("valid", "questionable", "invalid")},
                        trials=[{k: e[k] for k in
                                 ("trial_id", "status", "split", "occupant_count",
                                  "participants", "two_person_activity", "activity",
                                  "spatial_tag", "distance_m", "start_mono_ns",
                                  "end_mono_ns", "verdict") if k in e}
                                for e in entries])
        with open(os.path.join(args.out, "dataset-manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=1)

    with open(os.path.join(args.out, "audit-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: report[k] for k in
                      ("journal_stats", "parse_errors")}, indent=1))
    if not args.index_only:
        print(json.dumps({k: report[k] for k in
                          ("trial_count", "done", "verdicts", "occupant_distribution",
                           "split_distribution", "total_done_duration_s")}, indent=1))
        print("split problems:", report["split_problems"])
    print(f"audit wrote {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
