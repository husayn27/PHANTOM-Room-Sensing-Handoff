"""Phase 2 frozen baseline: score the DEPLOYED models' recorded live outputs
(comparison.predictions.{wifi,radar,combined}, experts.{radar1,radar2,csi1},
cnn) against classroom trial windows. No retraining, no re-inference: these
are the exact predictions the deployed stack produced during collection.

Truth mapping (documented):
  occupancy: occupant_count > 0
  3-class: occupant 0 -> EMPTY; sitting/standing -> STATIONARY;
           walking/fast_walking -> WALKING. Everything else: occupancy-only
           (mixed/ambiguous activity truth, excluded from 3-class).
Entry latency: for entering trials, delay from window start to first run of
  >=3 consecutive OCCUPIED ticks (approximate; +/-0.5 s alignment uncertainty).
"""
import argparse
import collections
import json
import os
import time

SCHEMA = "phantom-baseline-eval-v1"
MODALITIES = ("wifi", "radar", "combined", "radar1", "radar2", "csi1", "cnn")
STAT_ACTS = {"sitting", "standing"}
WALK_ACTS = {"walking", "fast_walking"}


def truth_occupancy(t):
    return t["occupant_count"] > 0


def truth_3class(t):
    if t["occupant_count"] == 0:
        return "EMPTY"
    if t.get("two_person_activity"):
        tp = t["two_person_activity"]
        if tp.startswith("both_sitting") or tp.startswith("both_standing") or tp == "both_stationary":
            return "STATIONARY"
        return None  # mixed two-person patterns excluded
    acts = [a for a in (t.get("participants") or {}).values() if a]
    if acts and all(a in STAT_ACTS for a in acts):
        return "STATIONARY"
    if acts and all(a in WALK_ACTS for a in acts):
        return "WALKING"
    return None


def pred_from(mod_key, dec):
    """-> (occupancy_pred bool|None, label str|None, p_occupied)"""
    comp = ((dec.get("comparison") or {}).get("predictions") or {})
    if mod_key in comp:
        p = comp[mod_key] or {}
        occ = p.get("occupancy")
        ob = None if occ in (None, "UNKNOWN") else occ == "OCCUPIED"
        return ob, (p.get("label") if ob is not None or p.get("label") != "UNKNOWN" else None), p.get("p_occupied")
    exp = (dec.get("experts") or {}).get(mod_key)
    if exp is not None:
        po = exp.get("p_occupied")
        ob = None if po is None else po >= 0.5
        return ob, exp.get("label"), po
    if mod_key == "cnn":
        c = dec.get("cnn") or {}
        occ = c.get("occupancy")
        ob = None if occ in (None, "UNKNOWN") else occ == "OCCUPIED"
        return ob, c.get("label"), None
    return None, None, None


def metrics_binary(rows):
    """rows: (truth_bool, pred_bool|None)"""
    tp = sum(1 for t, p in rows if t and p is True)
    tn = sum(1 for t, p in rows if not t and p is False)
    fp = sum(1 for t, p in rows if not t and p is True)
    fn = sum(1 for t, p in rows if t and p is False)
    abst = sum(1 for _, p in rows if p is None)
    n = tp + tn + fp + fn
    acc = (tp + tn) / n if n else None
    fpr = fp / (fp + tn) if (fp + tn) else None      # false-occupied rate
    fnr = fn / (fn + tp) if (fn + tp) else None      # false-vacant rate
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    return dict(n=n, abstain=abst, accuracy=round(acc, 4) if acc is not None else None,
                false_occupied_rate=round(fpr, 4) if fpr is not None else None,
                false_vacant_rate=round(fnr, 4) if fnr is not None else None,
                precision=round(prec, 4) if prec is not None else None,
                recall=round(rec, 4) if rec is not None else None,
                tp=tp, tn=tn, fp=fp, fn=fn)


def metrics_3class(rows):
    """rows: (truth in {EMPTY,STATIONARY,WALKING}, pred label)"""
    classes = ("EMPTY", "STATIONARY", "WALKING")
    conf = {t: {p: 0 for p in classes} for t in classes}
    n = correct = 0
    for t, p in rows:
        p = p if p in classes else None
        if p is None:
            continue
        conf[t][p] += 1
        n += 1
        correct += t == p
    per = {}
    f1s = []
    for c in classes:
        tp = conf[c][c]
        fp = sum(conf[o][c] for o in classes if o != c)
        fn = sum(conf[c][o] for o in classes if o != c)
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else None
        f1s.append(f1 or 0.0)
        per[c] = dict(precision=round(prec, 4) if prec is not None else None,
                      recall=round(rec, 4) if rec is not None else None,
                      f1=round(f1, 4) if f1 is not None else None,
                      support=sum(conf[c].values()))
    return dict(n=n, accuracy=round(correct / n, 4) if n else None,
                macro_f1=round(sum(f1s) / 3, 4), per_class=per, confusion=conf)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--live-session", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    man = json.load(open(args.manifest))
    trials = [t for t in man["trials"] if t["status"] == "done"
              and t["verdict"] in ("valid", "questionable")]
    trials.sort(key=lambda t: t["start_mono_ns"])
    spans = [(t["start_mono_ns"], t["end_mono_ns"], t) for t in trials]

    tick_rows = {m: [] for m in MODALITIES}          # (trial_id, truth_occ, pred_occ, truth3, pred_label, p_occ, t_ns)
    t0 = time.time()
    n_dec = 0
    ti = 0
    with open(args.live_session) as fh:
        first = fh.readline()
        for line in fh:
            try:
                dec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tns = dec.get("t_ns")
            if tns is None:
                continue
            n_dec += 1
            while ti < len(spans) and tns > spans[ti][1]:
                ti += 1
            if ti >= len(spans):
                break
            s0, s1, trial = spans[ti]
            if not (s0 <= tns <= s1):
                continue
            tocc = truth_occupancy(trial)
            t3 = truth_3class(trial)
            for m in MODALITIES:
                po, label, p_occ = pred_from(m, dec)
                tick_rows[m].append((trial["trial_id"], tocc, po, t3, label, p_occ, tns))

    report = dict(schema=SCHEMA,
                  generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  manifest=args.manifest, live_session=args.live_session,
                  decision_ticks=n_dec, trials_scored=len({r[0] for m in MODALITIES for r in tick_rows[m]}),
                  note="Predictions are the deployed stack's own recorded outputs; UNKNOWN -> abstain.")
    per_mod = {}
    for m in MODALITIES:
        rows = tick_rows[m]
        if not rows:
            per_mod[m] = dict(n=0)
            continue
        occ_m = metrics_binary([(r[1], r[2]) for r in rows])
        cls_rows = [(r[3], r[4]) for r in rows if r[3]]
        cls_m = metrics_3class(cls_rows)
        # trial-level majority occupancy vote
        by_trial = collections.defaultdict(list)
        for r in rows:
            by_trial[r[0]].append(r)
        tvotes = []
        flips = []
        for tid, rs in by_trial.items():
            votes = [r[2] for r in rs if r[2] is not None]
            if votes:
                tvotes.append((rs[0][1], sum(votes) > len(votes) / 2))
            seq = [r[2] for r in sorted(rs, key=lambda x: x[6]) if r[2] is not None]
            f = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
            flips.append(f / max(len(seq) - 1, 1))
        trial_m = metrics_binary(tvotes)
        p_occ_vals = [r[5] for r in rows if r[5] is not None]
        per_mod[m] = dict(
            tick_occupancy=occ_m, tick_3class=cls_m, trial_occupancy=trial_m,
            stability=dict(mean_flip_rate=round(sum(flips) / len(flips), 4) if flips else None),
            calibration=dict(mean_p_occupied=round(sum(p_occ_vals) / len(p_occ_vals), 4) if p_occ_vals else None,
                             n=len(p_occ_vals)))
    report["modalities"] = per_mod

    # entry/exit latency (approximate; see module docstring)
    entry = collections.defaultdict(list)
    for m in MODALITIES:
        by_trial = collections.defaultdict(list)
        for r in tick_rows[m]:
            by_trial[r[0]].append(r)
        for tid, rs in by_trial.items():
            trial = next(t for t in trials if t["trial_id"] == tid)
            acts = list((trial.get("participants") or {}).values())
            if "entering" not in acts and not (trial.get("two_person_activity") or "").startswith("simultaneous_entry"):
                continue
            rs = sorted(rs, key=lambda x: x[6])
            run = 0
            t0w = rs[0][6]
            for r in rs:
                run = run + 1 if r[2] is True else 0
                if run >= 3:
                    entry[m].append(round((r[6] - t0w) / 1e9, 2))
                    break
    report["entry_detection_latency_s"] = {
        m: dict(n=len(v), median=sorted(v)[len(v) // 2] if v else None,
                max=max(v) if v else None)
        for m, v in entry.items() if v}

    with open(os.path.join(args.out, "baseline-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    for m in MODALITIES:
        d = per_mod[m]
        if d.get("tick_occupancy"):
            print(m, "| tick occ acc:", d["tick_occupancy"]["accuracy"],
                  "| fvr:", d["tick_occupancy"]["false_vacant_rate"],
                  "| for:", d["tick_occupancy"]["false_occupied_rate"],
                  "| 3cls acc:", d["tick_3class"].get("accuracy"),
                  "| trial acc:", d["trial_occupancy"]["accuracy"])
    print("latency:", json.dumps(report["entry_detection_latency_s"]))
    print(f"scored {report['trials_scored']} trials from {n_dec} ticks in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
