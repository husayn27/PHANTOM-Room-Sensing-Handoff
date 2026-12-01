#!/usr/bin/env python3
"""Ph10: data efficiency + trial-safe augmentation (train split, grouped CV).

1. Learning curves: core5 classes have 5-6 trials each. Subsample K trials per
   class (K = 2, 3, 4, 5, all) as the TRAINING pool; held-out trials stay held
   out (grouped). One shot per K, deterministic trial order by id.
2. Trial-safe augmentation (augmented samples derive from ONE trial and stay in
   that trial's partition; augmentation happens INSIDE each training fold):
   a. jitter: feature-space Gaussian noise, sigma = 0.05 * per-trial feature std
   b. mixup: same-trial same-label window pairs, lambda ~ U(0.2, 0.8)
   c. both
   Configs: 1s/ALL/logreg (best linear) on core5 and fine; 6s/shipped/svm_rbf on fine.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "..", "features")
sys.path.insert(0, FEAT)
from ablate_families import CORE5  # noqa: E402


def logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))


def load(scale, fam):
    stem = scale.rstrip("s") + (".0" if "." not in scale.rstrip("s") else "")
    d = np.load(os.path.join(FEAT, f"features-{stem}s.npz"), allow_pickle=False)
    names = [str(n) for n in d["names"]]
    cols = np.arange(len(names)) if fam == "ALL" else np.array(
        [i for i, n in enumerate(names) if n.startswith(fam + ".")])
    return d, cols


def prep(y, g):
    classes = np.unique(y)
    tc = {c: len(set(g[y == c])) for c in classes}
    keep = np.isin(y, [c for c in classes if tc[c] >= 2])
    return keep


def cv_ba(X, y, g, make, augment=None, seed=0, train_trials_cap=None):
    """Grouped OOF BA. augment in (None, 'jitter', 'mixup', 'both').
    train_trials_cap: per-class cap on TRAIN trials (learning curve)."""
    classes = sorted(set(y))
    tc = {c: sorted(set(g[y == c])) for c in classes}
    n_splits = min(5, min(len(v) for v in tc.values()))
    enc = {c: i for i, c in enumerate(classes)}
    yi = np.array([enc[c] for c in y])
    yp = np.zeros(len(yi), dtype=int)
    rng = np.random.RandomState(seed)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yi, g):
        Xtr, ytr, gtr = X[tr], yi[tr], g[tr]
        if train_trials_cap:
            keep = np.zeros(len(ytr), bool)
            for c in set(ytr):
                trials = sorted(set(gtr[ytr == c]))[:train_trials_cap]
                keep |= np.isin(gtr, trials) & (ytr == c)
            Xtr, ytr, gtr = Xtr[keep], ytr[keep], gtr[keep]
        if augment in ("jitter", "both"):
            jit = []
            for t in set(gtr):
                m = gtr == t
                sd = Xtr[m].std(axis=0, keepdims=True) + 1e-9
                jit.append(Xtr[m] + rng.randn(*Xtr[m].shape) * 0.05 * sd)
            Xtr = np.vstack([Xtr] + jit)
            ytr = np.concatenate([ytr] + [ytr[np.isin(gtr, t)] for t in set(gtr)])
            gtr = np.concatenate([gtr] + [gtr[np.isin(gtr, t)] for t in set(gtr)])
        if augment in ("mixup", "both"):
            Xm, ym = [], []
            for t in set(gtr):
                m = np.where(gtr == t)[0]
                for c in set(ytr[m]):
                    idx = m[ytr[m] == c]
                    if len(idx) < 2:
                        continue
                    a, b = idx[:-1], idx[1:]
                    lam = rng.uniform(0.2, 0.8, len(a))[:, None]
                    Xm.append(lam * Xtr[a] + (1 - lam) * Xtr[b])
                    ym.append(ytr[idx[:-1]])
            if Xm:
                Xtr = np.vstack([Xtr] + Xm)
                ytr = np.concatenate([ytr] + ym)
        clf = make()
        clf.fit(Xtr, ytr)
        yp[te] = clf.predict(X[te])
    return round(float(balanced_accuracy_score(yi, yp)), 4)


def main():
    out = {"schema": "phantom-data-v1", "learning_curves": {}, "augmentation": {}}

    # --- learning curves on core5 (1s/ALL/logreg) --------------------------
    d, cols = load("1s", "ALL")
    act = d["y_activity"].astype(str)
    sel = np.isin(act, CORE5)
    X, y, g = d["X"][sel][:, cols], act[sel], d["group"][sel].astype(str)
    for k in (2, 3, 4, 5, None):
        ba = cv_ba(X, y, g, logreg, train_trials_cap=k)
        out["learning_curves"][f"core5_1s_ALL_logreg/k{k or 'all'}"] = ba
        print(f"learning curve core5 k={k}: {ba}")

    # --- augmentation -------------------------------------------------------
    jobs = []
    d1, cols1 = load("1s", "ALL")
    act1 = d1["y_activity"].astype(str)
    sel5 = np.isin(act1, CORE5)
    jobs.append(("core5/1s/ALL/logreg", d1["X"][sel5][:, cols1], act1[sel5],
                 d1["group"][sel5].astype(str), logreg))
    sel_f = act1 != ""
    keep = prep(act1[sel_f], d1["group"][sel_f].astype(str))
    Xf, yf, gf = d1["X"][sel_f][keep][:, cols1], act1[sel_f][keep], d1["group"][sel_f][keep].astype(str)
    jobs.append(("fine/1s/ALL/logreg", Xf, yf, gf, logreg))
    d6, cols6 = load("6s", "shipped")
    act6 = d6["y_activity"].astype(str)
    sel6 = act6 != ""
    keep6 = prep(act6[sel6], d6["group"][sel6].astype(str))
    jobs.append(("fine/6s/shipped/svm_rbf", d6["X"][sel6][keep6][:, cols6],
                 act6[sel6][keep6], d6["group"][sel6][keep6].astype(str), svm))

    for name, X, y, g, make in jobs:
        for aug in (None, "jitter", "mixup", "both"):
            ba = cv_ba(X, y, g, make, augment=aug)
            out["augmentation"][f"{name}/{aug or 'none'}"] = ba
            print(f"augment {name} {aug or 'none'}: {ba}")

    with open(os.path.join(HERE, "ph10-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote ph10-results.json")


if __name__ == "__main__":
    main()
