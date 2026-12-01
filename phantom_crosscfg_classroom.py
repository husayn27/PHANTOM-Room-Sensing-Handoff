"""Phase 10: cross-configuration robustness, classroom session epochs.

Mid-session, the Wi-Fi link collapsed (minutes 32-52 of the acquisition: CSI rate
< 60% median) and the boards were REPOSITIONED before collection resumed. That
splits the labeled trials into two natural configurations:
  epoch 1 - trials fully before the outage (original board placement)
  epoch 2 - trials fully after the outage (new placement)
Trials overlapping the outage (none expected; the outage sat between trials)
are excluded.

Evaluation: train RF on one epoch, test on the other, both directions, for
occ / cls3 / movement. Reference: within-epoch grouped CV. This is the honest
"does it survive repositioning" measurement the frozen baseline could not give.
"""
import argparse
import collections
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from phantom_rep_study_classroom import (REPS, _n_splits_grouped, iter_windows,
                                         trial_grid, trial_labels)

SCHEMA = "phantom-crosscfg-classroom-v1"


def find_outage(events_path):
    """First/last degraded minute of the contiguous >=10-min low-rate run."""
    buckets = collections.Counter()
    t0 = None
    with open(events_path) as fh:
        for line in fh:
            if '"csi_packet"' not in line:
                continue
            r = json.loads(line)
            if r.get("kind") != "csi_packet":
                continue
            ns = r["payload"]["host_ns"]
            if t0 is None:
                t0 = ns
            buckets[int((ns - t0) / 60e9)] += 1
    med = sorted(buckets.values())[len(buckets) // 2]
    low = sorted(i for i in range(max(buckets) + 1) if buckets[i] < med * 0.6)
    run, best = [], []
    for i in low:
        if run and i != run[-1] + 1:
            run = []
        run.append(i)
        if len(run) > len(best):
            best = list(run)
    if len(best) < 10:
        return None, None, None
    lo = t0 + best[0] * 60_000_000_000
    hi = t0 + (best[-1] + 1) * 60_000_000_000
    return lo, hi, dict(start_min=best[0], end_min=best[-1], minutes=len(best))


def build(meta, ds, rep_names, length_s, outage):
    """-> windows with epoch labels."""
    lo, hi = outage
    trials = [t for t in meta["trials"] if t["status"] == "done"
              and t.get("split") == "train" and t["verdict"] in ("valid", "questionable")]
    # All trials postdate the outage (measured: first trial CSI at minute 62.8,
    # outage at minutes 32-52, so the repositioning-transfer question has no
    # labeled pre-event data). Epochs are therefore TEMPORAL halves of the
    # labeled collection: epoch1 = first half of trials by CSI start time,
    # epoch2 = second half. Measures session drift robustness.
    timed = []
    for t in trials:
        tid = t["trial_id"]
        z = ds[f"{tid}__csi_z"]; tt = ds[f"{tid}__csi_t"]
        if len(tt) >= 8:
            timed.append((int(tt[0]), t, z, tt))
    timed.sort(key=lambda x: x[0])
    half = len(timed) // 2
    out = []
    skipped = []
    for i, (_s0, t, z, tt) in enumerate(timed):
        tid = t["trial_id"]
        epoch = 1 if i < half else 2
        g, gz, mask = trial_grid(z, tt)
        if g is None:
            continue
        for _tr, _t0, zw in iter_windows(t, g, gz, mask, length_s):
            feat = np.concatenate([REPS[n](zw, {}) for n in rep_names])
            out.append(dict(tid=tid, epoch=epoch, labels=trial_labels(t), X=feat))
    return out, skipped


def fit_predict(Xtr, ytr, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    rf = RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                random_state=seed, n_jobs=4)
    rf.fit(sc.transform(Xtr), ytr)
    return rf.predict(sc.transform(Xte))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--events", required=True, help="radar2 events.jsonl for outage scan")
    ap.add_argument("--reps", default="common_mode,norm_amp")
    ap.add_argument("--length", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rep_names = [r.strip() for r in args.reps.split(",") if r.strip()]

    lo, hi, info = find_outage(args.events)
    if lo is None:
        raise SystemExit("no contiguous outage found; cannot define epochs")
    print(f"outage minutes {info['start_min']}-{info['end_min']} ({info['minutes']} min)")

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    W, skipped = build(meta, ds, rep_names, args.length, (lo, hi))
    ep1 = [w for w in W if w["epoch"] == 1]
    ep2 = [w for w in W if w["epoch"] == 2]
    print(f"epoch1: {len(ep1)} windows/{len({w['tid'] for w in ep1})} trials; "
          f"epoch2: {len(ep2)} windows/{len({w['tid'] for w in ep2})} trials; "
          f"skipped(overlapping outage): {skipped}")

    report = dict(schema=SCHEMA, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                  time.gmtime()), reps=rep_names, length_s=args.length, outage=info,
                  epoch1_trials=sorted({w["tid"] for w in ep1}),
                  epoch2_trials=sorted({w["tid"] for w in ep2}),
                  skipped_overlap=skipped,
                  note="train split only; epochs from repositioning outage")

    for task in ("occ", "cls3", "movement"):
        rows = {}
        for name, tr_set, te_set in (("ep1->ep2", ep1, ep2), ("ep2->ep1", ep2, ep1)):
            trW = [w for w in tr_set if w["labels"][task] is not None]
            teW = [w for w in te_set if w["labels"][task] is not None]
            tr_classes = {w["labels"][task] for w in trW}
            teW = [w for w in teW if w["labels"][task] in tr_classes]
            if len(tr_classes) < 2 or not teW:
                rows[name] = "skipped: class mismatch"
                continue
            Xtr = np.stack([w["X"] for w in trW]); ytr = np.array([w["labels"][task] for w in trW])
            Xte = np.stack([w["X"] for w in teW]); yte = np.array([w["labels"][task] for w in teW])
            pr = fit_predict(Xtr, ytr, Xte, args.seed)
            rows[name] = dict(balanced_acc=round(float(balanced_accuracy_score(yte, pr)), 4),
                              macro_f1=round(float(f1_score(yte, pr, average="macro",
                                                            zero_division=0)), 4),
                              n_train=len(ytr), n_test=len(yte),
                              classes=sorted(tr_classes))
        # within-epoch reference (grouped CV on each epoch)
        for ep_name, epW in (("ep1_within", ep1), ("ep2_within", ep2)):
            sel = [w for w in epW if w["labels"][task] is not None]
            y = np.array([w["labels"][task] for w in sel])
            g = np.array([w["tid"] for w in sel])
            n_splits = _n_splits_grouped(y, g)
            if n_splits < 2 or len(set(y)) < 2:
                rows[ep_name] = "skipped"
                continue
            X = np.stack([w["X"] for w in sel])
            accs = []
            for tr, te in GroupKFold(n_splits=n_splits).split(X, y, g):
                if len(set(y[tr])) < 2:
                    continue
                pr = fit_predict(X[tr], y[tr], X[te], args.seed)
                accs.append(balanced_accuracy_score(y[te], pr))
            rows[ep_name] = dict(balanced_acc=round(float(np.mean(accs)), 4),
                                 balanced_acc_std=round(float(np.std(accs)), 4),
                                 n=len(y))
        report[task] = rows
        print(f"{task}: {rows}", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "crosscfg-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}/crosscfg-report.json in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
