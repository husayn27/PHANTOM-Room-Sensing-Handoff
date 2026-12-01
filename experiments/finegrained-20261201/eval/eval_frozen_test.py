#!/usr/bin/env python3
"""Ph17 closure: SINGLE frozen-test validation. Pre-registered, run ONCE.

Protocol (binding):
- Models were fully specified before this script existed: candidate F =
  1s/shipped/logreg/win_l2 (the Ph13-supported improvement, packaged as
  models/finegrained-v1) and its control = identical pipeline without the
  normalization (raw amplitude). No hyperparameter is chosen here or after.
- PCA ctx and scaler fit on TRAIN windows only; test windows are transformed,
  never fit.
- Metrics: pooled BA (primary), macro F1, per-class recall. Reported as-is,
  win or lose. No further tuning is permitted on the basis of these numbers.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "features"))
sys.path.insert(0, os.path.join(HERE, "..", "viz"))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
import signatures as S  # noqa: E402
from feature_lib import f_shipped  # noqa: E402
from ph11_adaptation import normalize  # noqa: E402

OUT = os.path.join(HERE, "frozen-test-results.json")


def build(split, variant, ctx=None, scale_s=1.0):
    _d, labels = S.load()
    n = int(scale_s * S.FS)
    hop = n // 2
    rows, ys, gs = [], [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != split:
            continue
        a = S.trial_arrays(tid)
        amp = normalize(a["amp"], variant, 0.0, 2.0 * S.FS)
        mask = a["mask"]
        for s in range(0, len(amp) - n + 1, hop):
            if mask[s:s + n].mean() < 0.9:
                continue
            rows.append(amp[s:s + n])
            ys.append(lab["activity"] or "")
            gs.append(tid)
    if ctx is None:  # fit on these windows (train only, ever)
        A = np.concatenate(rows)
        mu = A.mean(axis=0)
        _u, _sv, vt = np.linalg.svd((A - mu)[::max(1, len(A) // 6000)],
                                    full_matrices=False)
        ctx = {"pca_mu": mu, "pca_v": vt[:8]}
    X = np.stack([f_shipped(r, None, None, None, ctx)[0] for r in rows])
    return (np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0),
            np.asarray(ys), np.asarray(gs), ctx)


def train_eval(variant, keep_classes):
    Xtr, ytr, gtr, ctx = build("train", variant)
    act = ytr != ""
    Xtr, ytr = Xtr[act], ytr[act]
    keep = np.isin(ytr, keep_classes)
    Xtr, ytr = Xtr[keep], ytr[keep]
    Xte, yte, gte, _ = build("test", variant, ctx=ctx)
    act = yte != ""
    Xte, yte, gte = Xte[act], yte[act], gte[act]
    keep = np.isin(yte, keep_classes)
    Xte, yte, gte = Xte[keep], yte[keep], gte[keep]
    enc = {c: i for i, c in enumerate(keep_classes)}
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(scaler.transform(Xtr), np.array([enc[c] for c in ytr]))
    yp = clf.predict(scaler.transform(Xte))
    yti = np.array([enc[c] for c in yte])
    ba = round(float(balanced_accuracy_score(yti, yp)), 4)
    mf1 = round(float(f1_score(yti, yp, average="macro")), 4)
    rec = {c: round(float((yp[yti == enc[c]] == enc[c]).mean()), 3)
           for c in keep_classes if (yti == enc[c]).any()}
    return {"ba": ba, "macro_f1": mf1, "n_test_windows": int(len(yti)),
            "test_trials": sorted(set(gte)),
            "test_classes": sorted(set(yte)), "per_class_recall": rec}


def main():
    _d, labels = S.load()
    train_classes = sorted({l["activity"] for l in labels.values()
                            if l["split"] == "train" and l["activity"]})
    tc = {c: sum(1 for l in labels.values()
                 if l["split"] == "train" and l["activity"] == c)
          for c in train_classes}
    keep_classes = [c for c in train_classes if tc[c] >= 2]
    out = {"schema": "phantom-frozen-test-v1", "window_s": 1.0,
           "classes": keep_classes,
           "protocol": ("single evaluation, pre-registered; train-fit ctx and "
                        "scaler; no tuning permitted on these numbers")}
    for variant, key in (("win_l2", "candidate_F_win_l2"), ("none", "control_raw")):
        res = train_eval(variant, keep_classes)
        out[key] = res
        print(f"{key}: ba={res['ba']} macroF1={res['macro_f1']} "
              f"n={res['n_test_windows']} classes={len(res['test_classes'])}")
        print(f"  per-class: {res['per_class_recall']}")
    out["delta_candidate_minus_control"] = round(
        out["candidate_F_win_l2"]["ba"] - out["control_raw"]["ba"], 4)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"delta (candidate - control): {out['delta_candidate_minus_control']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
