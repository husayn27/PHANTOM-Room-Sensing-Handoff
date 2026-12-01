"""Phase 6: open-set recognition, Leave-Activity-Out (LAO), classroom train split.

For each activity class U (and for "two-person configurations" as a second unknown
family), a model is trained WITHOUT U and must (a) keep classifying the known
classes and (b) reject U as unknown. No data from the test partition is used;
windows are grouped by trial for every split.

Novelty scores compared:
  rf_maxprob   - 1 - max RF class probability
  rf_margin    - 1 - (top1 - top2) probability margin
  rf_entropy   - predictive entropy
  logreg_maxprob - 1 - max logistic probability
  isoforest    - IsolationForest anomaly score on rep features
  centroid     - min Mahalanobis distance to class centroids (diagonal covariance)
  lof          - LocalOutlierFactor novelty score

Metrics per held-out unknown: AUROC, average precision, FPR at 95% TPR (window
level), plus known-class accuracy retained by the RF trained without U.
"""
import argparse
import collections
import json
import os
import time

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from phantom_rep_study_classroom import (FS, REPS, iter_windows, trial_grid,
                                         trial_labels)

SCHEMA = "phantom-openset-classroom-v1"


def build_activity_windows(meta, ds, rep_names, length_s):
    """-> dict class -> list of (tid, feat vector); single-person uniform
    activity trials plus two-person groups as a separate unknown family."""
    trials = [t for t in meta["trials"] if t["status"] == "done"
              and t.get("split") == "train" and t["verdict"] in ("valid", "questionable")]
    per_class = collections.defaultdict(list)
    for t in trials:
        tid = t["trial_id"]
        z = ds[f"{tid}__csi_z"]; tt = ds[f"{tid}__csi_t"]
        if len(tt) < 8:
            continue
        g, gz, mask = trial_grid(z, tt)
        if g is None:
            continue
        lab = trial_labels(t)
        cls = None
        if lab["activity"] is not None:
            cls = lab["activity"]
        elif t.get("two_person_activity"):
            cls = "two_person:" + t["two_person_activity"]
        if cls is None:
            continue
        for _tr, _t0, zw in iter_windows(t, g, gz, mask, length_s):
            feat = np.concatenate([REPS[n](zw, {}) for n in rep_names])
            per_class[cls].append((tid, feat))
    return per_class


def fpr_at_tpr(scores, labels, tpr_target=0.95):
    """scores higher = more unknown-like; labels 1 = unknown."""
    order = np.argsort(-scores)
    lab = labels[order]
    tp = np.cumsum(lab == 1)
    fp = np.cumsum(lab == 0)
    tpr = tp / max(1, tp[-1])
    fpr = fp / max(1, fp[-1])
    i = np.searchsorted(tpr, tpr_target)
    if i >= len(fpr):
        return None
    return round(float(fpr[i]), 4)


def lao_eval(per_class, unknown_cls, known_classes, seed):
    """Train on known_classes, reject unknown_cls. Returns metrics dict."""
    Xtr, ytr, gtr = [], [], []
    for c in known_classes:
        for tid, f in per_class[c]:
            Xtr.append(f); ytr.append(c); gtr.append(tid)
    Xtr = np.stack(Xtr); ytr = np.array(ytr); gtr = np.array(gtr)
    Xu = np.stack([f for _, f in per_class[unknown_cls]])
    gu = np.array([tid for tid, _ in per_class[unknown_cls]])

    # known-class windows scored via grouped CV; model refit on all known for unknowns
    n_splits = 4
    gkf = GroupKFold(n_splits=n_splits)
    sc_all = StandardScaler().fit(Xtr)
    rf_all = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                    random_state=seed, n_jobs=4).fit(sc_all.transform(Xtr), ytr)
    lr_all = LogisticRegression(max_iter=3000, class_weight="balanced",
                                random_state=seed).fit(sc_all.transform(Xtr), ytr)
    iso = IsolationForest(contamination=0.05, random_state=seed).fit(sc_all.transform(Xtr))
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(sc_all.transform(Xtr))
    cent = {}
    var = {}
    for c in known_classes:
        Xc = sc_all.transform(Xtr)[ytr == c]
        cent[c] = Xc.mean(axis=0)
        var[c] = Xc.var(axis=0) + 1e-3
    classes = known_classes

    known_scores = collections.defaultdict(list)
    known_truth = []
    correct = 0
    tot = 0
    for tr, te in gkf.split(Xtr, ytr, gtr):
        sc = StandardScaler().fit(Xtr[tr])
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                    random_state=seed, n_jobs=4).fit(sc.transform(Xtr[tr]), ytr[tr])
        pr = rf.predict_proba(sc.transform(Xtr[te]))
        pred = rf.classes_[pr.argmax(axis=1)]
        correct += int((pred == ytr[te]).sum()); tot += len(te)
        known_truth.extend(ytr[te])
        known_scores["rf_maxprob"].extend(1 - pr.max(axis=1))
        srt = np.sort(pr, axis=1)
        known_scores["rf_margin"].extend(1 - (srt[:, -1] - srt[:, -2]))
        ent = -(pr * np.log2(pr + 1e-12)).sum(axis=1) / np.log2(pr.shape[1])
        known_scores["rf_entropy"].extend(ent)
        known_scores["isoforest"].extend(-iso.score_samples(sc.transform(Xtr[te])))
        known_scores["lof"].extend(-lof.score_samples(sc.transform(Xtr[te])))
        dm = np.stack([((sc.transform(Xtr[te]) - cent[c]) ** 2 / var[c]).sum(axis=1)
                       for c in classes]).min(axis=0)
        known_scores["centroid"].extend(dm)
        pl = lr_all.predict_proba(sc_all.transform(Xtr[te]))
        known_scores["logreg_maxprob"].extend(1 - pl.max(axis=1))

    Xu_sc = sc_all.transform(Xu)
    pu = rf_all.predict_proba(Xu_sc)
    srt = np.sort(pu, axis=1)
    un_scores = {
        "rf_maxprob": 1 - pu.max(axis=1),
        "rf_margin": 1 - (srt[:, -1] - srt[:, -2]),
        "rf_entropy": -(pu * np.log2(pu + 1e-12)).sum(axis=1) / np.log2(pu.shape[1]),
        "isoforest": -iso.score_samples(Xu_sc),
        "lof": -lof.score_samples(Xu_sc),
        "centroid": np.stack([((Xu_sc - cent[c]) ** 2 / var[c]).sum(axis=1)
                              for c in classes]).min(axis=0),
        "logreg_maxprob": 1 - lr_all.predict_proba(Xu_sc).max(axis=1),
    }
    out = dict(unknown=unknown_cls, n_unknown_windows=len(Xu),
               n_unknown_trials=len(set(gu.tolist())),
               known_acc_retained=round(correct / max(1, tot), 4), methods={})
    for m, ks in known_scores.items():
        ks = np.array(ks); us = np.asarray(un_scores[m])
        scores = np.concatenate([ks, us])
        labels = np.concatenate([np.zeros(len(ks), int), np.ones(len(us), int)])
        try:
            auc = roc_auc_score(labels, scores)
            ap = average_precision_score(labels, scores)
        except ValueError:
            continue
        out["methods"][m] = dict(auroc=round(float(auc), 4), ap=round(float(ap), 4),
                                 fpr_at_95tpr=fpr_at_tpr(scores, labels))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--reps", default="common_mode")
    ap.add_argument("--length", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    rep_names = [r.strip() for r in args.reps.split(",") if r.strip()]

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    per_class = build_activity_windows(meta, ds, rep_names, args.length)
    counts = {c: len(set(t for t, _ in v)) for c, v in per_class.items()}
    print("class group counts:", counts, flush=True)

    single = [c for c in per_class if not c.startswith("two_person:")
              and counts[c] >= 3]
    two_person = sorted(c for c in per_class if c.startswith("two_person:"))

    report = dict(schema=SCHEMA, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                  time.gmtime()), reps=rep_names, length_s=args.length,
                  class_group_counts=counts,
                  note="LAO on train split only; grouped by trial")

    lao = []
    for u in single:
        known = [c for c in single if c != u]
        r = lao_eval(per_class, u, known, args.seed)
        lao.append(r)
        best = max(r["methods"].items(), key=lambda kv: kv[1]["auroc"])
        print(f"LAO {u}: best {best[0]} AUROC {best[1]['auroc']}", flush=True)
    report["lao_single_person"] = lao

    if two_person:
        # second unknown family: every two-person configuration at once
        agg = []
        for c in two_person:
            agg.extend(per_class[c])
        per_class["two_person:ALL"] = agg
        r = lao_eval(per_class, "two_person:ALL", single, args.seed)
        report["lao_two_person_family"] = r
        best = max(r["methods"].items(), key=lambda kv: kv[1]["auroc"])
        print(f"LAO two-person family: best {best[0]} AUROC {best[1]['auroc']}", flush=True)

    # summary: mean AUROC per method across LAO runs
    meth = collections.defaultdict(list)
    for r in lao:
        for m, v in r["methods"].items():
            meth[m].append(v["auroc"])
    report["summary_mean_auroc"] = {m: round(float(np.mean(v)), 4)
                                    for m, v in sorted(meth.items(), key=lambda kv: -np.mean(kv[1]))}
    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "openset-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print("summary:", report["summary_mean_auroc"])
    print(f"wrote {args.out}/openset-report.json in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
