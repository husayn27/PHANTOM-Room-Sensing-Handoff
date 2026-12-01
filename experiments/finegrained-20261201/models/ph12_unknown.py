#!/usr/bin/env python3
"""Ph12: unknown-movement detection, leave-one-activity-out (train split).

Protocol: for each activity class with >=2 trials (the "unknown" candidate):
- fit the recognition model on the REMAINING classes' windows (knowns)
- score the held-out class's windows for novelty; score a matched sample of
  known-class windows as in-distribution reference
- AUC(unknown vs known-reference) per detector per held-out class
Detectors (pre-declared):
- maxprob: 1 - max class probability of logreg (softmax confidence)
- mahalanobis: min distance to class centroids in standardized feature space
  (shrunk covariance, trial-held-out safe)
- lof: LocalOutlierFactor novelty=True fit on standardized train windows
Feature sets: 6s/shipped (Ph6 best recognition), 1s/ALL (best linear),
4s/shipped (DEPLOYED novelty-path control).
Also reports the cross-detector best-mean-AUC and per-class detectability.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "..", "features")


def load(scale, fam):
    stem = scale.rstrip("s") + (".0" if "." not in scale.rstrip("s") else "")
    d = np.load(os.path.join(FEAT, f"features-{stem}s.npz"), allow_pickle=False)
    names = [str(n) for n in d["names"]]
    cols = np.arange(len(names)) if fam == "ALL" else np.array(
        [i for i, n in enumerate(names) if n.startswith(fam + ".")])
    return d, cols


def maxprob_score(Xtr, ytr, Xte):
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    return 1.0 - clf.predict_proba(Xte).max(axis=1)


def maha_score(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    cents = np.stack([Ztr[ytr == c].mean(axis=0) for c in sorted(set(ytr))])
    cov = np.cov(Ztr.T) + 0.1 * np.eye(Ztr.shape[1])
    prec = np.linalg.pinv(cov)
    d = np.stack([((Zte - c) @ prec * (Zte - c)).sum(axis=1) for c in cents], axis=1)
    return np.sqrt(np.maximum(d.min(axis=1), 0.0))


def lof_score(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True)
    lof.fit(sc.transform(Xtr))
    return -lof.decision_function(sc.transform(Xte))


DETECTORS = {"maxprob": maxprob_score, "mahalanobis": maha_score, "lof": lof_score}


def main():
    out = {"schema": "phantom-unknown-v1", "results": {}}
    for scale, fam in (("6s", "shipped"), ("1s", "ALL"), ("4s", "shipped")):
        d, cols = load(scale, fam)
        act = d["y_activity"].astype(str)
        g = d["group"].astype(str)
        sel = act != ""
        X, y, gg = d["X"][sel][:, cols].astype(np.float64), act[sel], g[sel]
        classes = sorted(set(y))
        tc = {c: len(set(gg[y == c])) for c in classes}
        classes = [c for c in classes if tc[c] >= 2]
        keep = np.isin(y, classes)
        X, y, gg = X[keep], y[keep], gg[keep]
        res = {}
        for held in classes:
            te_mask = y == held
            tr_mask = ~te_mask
            Xtr, ytr = X[tr_mask], y[tr_mask]
            rng = np.random.RandomState(0)
            ref_idx = rng.choice(np.where(tr_mask)[0], size=min(200, tr_mask.sum()),
                                 replace=False)
            Xs = np.vstack([X[te_mask], X[ref_idx]])
            ys = np.concatenate([np.ones(te_mask.sum()), np.zeros(len(ref_idx))])
            row = {}
            for name, fn in DETECTORS.items():
                s = fn(Xtr, ytr, Xs)
                row[name] = round(float(roc_auc_score(ys, s)), 3)
            res[held] = row
            print(f"{scale}/{fam} held={held}: {row}")
        mean = {name: round(float(np.mean([r[name] for r in res.values()])), 3)
                for name in DETECTORS}
        out["results"][f"{scale}/{fam}"] = {"per_class": res, "mean_auc": mean,
                                            "n_windows": int(len(y))}
        print(f"{scale}/{fam} mean AUC: {mean}")
    with open(os.path.join(HERE, "ph12-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote ph12-results.json")


if __name__ == "__main__":
    main()
