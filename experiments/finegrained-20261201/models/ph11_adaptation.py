#!/usr/bin/env python3
"""Ph11: environment adaptation study (train split, dev data only).

Question: which per-trial normalization makes activity features robust to
environment/gain differences? All variants are evaluated on the SAME grouped
folds with the shipped feature family (the strongest single family from Ph4).

Variants (applied to raw amplitude before feature extraction):
- none: raw amplitude
- trial_z: per-trial per-carrier z-score (trial's own mean/std)
- bg_align: subtract empty-room background mean (train empty trials only)
- first2s: subtract each trial's first-2 s per-carrier mean (self-referenced)
- win_l2: per-timestep L2 normalization of the carrier vector

Configs: 1 s logreg (fine, core5) + 6 s svm_rbf (fine). One shot each.
Also reports feature stability: per-variant mean per-trial feature drift
(mean L2 distance of identical-activity windows between trials, lower = more
environment-invariant).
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
sys.path.insert(0, os.path.join(FEAT, "..", "viz"))
import signatures as S  # noqa: E402
from ablate_families import CORE5  # noqa: E402
from feature_lib import f_shipped  # noqa: E402

VARIANTS = ("none", "trial_z", "bg_align", "first2s", "win_l2")


def normalize(amp, variant, bg, t0_len):
    a = amp.astype(np.float64)
    if variant == "none":
        return a
    if variant == "trial_z":
        mu = a.mean(axis=0, keepdims=True)
        sd = a.std(axis=0, keepdims=True) + 1e-9
        return (a - mu) / sd
    if variant == "bg_align":
        return a - bg[None, :]
    if variant == "first2s":
        k = max(1, int(t0_len))
        return a - a[:k].mean(axis=0, keepdims=True)
    if variant == "win_l2":
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    raise ValueError(variant)


def build(scale_s, variant):
    _, labels = S.load()
    # background from train empty trials
    bgs = []
    for tid, lab in labels.items():
        if lab["split"] == "train" and lab["occ"] == "EMPTY":
            a = S.trial_arrays(tid)
            bgs.append(np.where(a["mask"][:, None], a["amp"], np.nan))
    bg = np.nanmean(np.concatenate(bgs), axis=0) if bgs else 0.0
    n = int(scale_s * S.FS)
    hop = n // 2
    rows, ys, gs = [], [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train":
            continue
        a = S.trial_arrays(tid)
        amp = normalize(a["amp"], variant, bg, 2.0 * S.FS)
        mask = a["mask"]
        for s in range(0, len(amp) - n + 1, hop):
            if mask[s:s + n].mean() < 0.9:
                continue
            rows.append((tid, amp[s:s + n]))
            ys.append(lab["activity"] or "")
            gs.append(tid)
    # PCA ctx per variant on all train windows (same convention as shipped)
    A = np.concatenate([r[1] for r in rows])
    mu = A.mean(axis=0)
    _u, _sv, vt = np.linalg.svd((A - mu)[::max(1, len(A) // 6000)], full_matrices=False)
    ctx = {"pca_mu": mu, "pca_v": vt[:8]}
    X = np.stack([f_shipped(r[1], None, None, None, ctx)[0] for r in rows])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), np.asarray(ys), np.asarray(gs)


def logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def svm():
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))


def cv_ba(X, y, g, make, subset=None):
    if subset is not None:
        m = subset(y)
        X, y, g = X[m], y[m], g[m]
    classes = np.unique(y)
    tc = {c: len(set(g[y == c])) for c in classes}
    keep = np.isin(y, [c for c in classes if tc[c] >= 2])
    X, y, g = X[keep], y[keep], g[keep]
    n_splits = min(5, min(len(set(g[y == c])) for c in set(y)))
    enc = {c: i for i, c in enumerate(sorted(set(y)))}
    yi = np.array([enc[c] for c in y])
    yp = np.zeros(len(yi), dtype=int)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yi, g):
        clf = make()
        clf.fit(X[tr], yi[tr])
        yp[te] = clf.predict(X[te])
    return round(float(balanced_accuracy_score(yi, yp)), 4)


def drift(X, y, g):
    """Mean L2 between per-trial feature centroids of the same activity
    (lower = more environment/trial invariant)."""
    tot, cnt = 0.0, 0
    for c in set(y):
        cents = []
        for t in set(g[y == c]):
            cents.append(X[(y == c) & (g == t)].mean(axis=0))
        for i in range(len(cents)):
            for j in range(i + 1, len(cents)):
                tot += float(np.linalg.norm(cents[i] - cents[j]))
                cnt += 1
    return round(tot / max(cnt, 1), 3)


def main():
    out = {"schema": "phantom-adaptation-v1", "results": {}, "drift": {}}
    for variant in VARIANTS:
        for scale_s, tasks, make in ((1.0, ("fine", "core5"), logreg),
                                     (6.0, ("fine",), svm)):
            X, y, g = build(scale_s, variant)
            for task in tasks:
                sub = (lambda yy: np.isin(yy, CORE5)) if task == "core5" else (lambda yy: yy != "")
                ba = cv_ba(X, y, g, make, sub)
                key = f"{variant}/{scale_s}s/{task}"
                out["results"][key] = ba
                print(f"{key}: {ba}")
            out["drift"][f"{variant}/{scale_s}s"] = drift(X, y, g)
        print(f"drift {variant}: {out['drift']}")
    with open(os.path.join(HERE, "ph11-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote ph11-results.json")


if __name__ == "__main__":
    main()
