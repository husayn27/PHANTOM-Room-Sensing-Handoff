#!/usr/bin/env python3
"""Ph13: scientific evaluation - which improvements are actually supported?

Two instruments, train split only (frozen test never loaded):

1. PAIRED per-class comparison: pooled-OOF recall per class for each candidate,
   compared against the historical control's per-class recalls (P6 fused logreg,
   loaded from activity-confusion.json). Per-class sign consistency across 11
   classes is far more sensitive than comparing two noisy BA scalars.

2. Winner's-curse de-biasing: split trials into halves H1/H2 (round-robin by
   trial id within class). Select the best candidate by CV inside H1, evaluate
   the selected candidate by CV inside H2, then swap. The H2 estimate is free
   of selection bias (the winner's own CV number is not).

Candidates (pre-registered from Ph4-Ph12):
A 6s/shipped/svm_rbf            B 6s/shipped/svm_rbf + win_l2
C 1s/ALL/logreg                 D 1s/shipped/logreg
E 1s/ALL/logreg + jitter aug    F 1s/shipped/logreg + win_l2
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
MODELS = os.path.join(HERE, "..", "models")
sys.path.insert(0, FEAT)
sys.path.insert(0, MODELS)
from ph11_adaptation import build as build_norm  # noqa: E402

CONTROL_JSON = ("/Users/shivam/esp/phantom-hardware/experiments/"
                "overnight-20261201/activity-confusion/activity-confusion.json")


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


def fine_subset(d):
    act = d["y_activity"].astype(str)
    g = d["group"].astype(str)
    sel = act != ""
    y, gg = act[sel], g[sel]
    classes = np.unique(y)
    tc = {c: len(set(gg[y == c])) for c in classes}
    keep = np.isin(y, [c for c in classes if tc[c] >= 2])
    return sel, keep, y[keep], gg[keep]


def oof(X, y, g, make, augment_jitter=False, trial_subset=None, seed=0,
        shuffled=False):
    """-> (ba, per_class_recall dict) with optional train-trial subset + jitter."""
    classes = sorted(set(y))
    enc = {c: i for i, c in enumerate(classes)}
    yi = np.array([enc[c] for c in y])
    if trial_subset is not None:
        m = np.isin(g, trial_subset)
        X, yi, y, g = X[m], yi[m], y[m], g[m]
    n_splits = max(2, min(5, min(len(set(g[y == c])) for c in set(y))))
    yp = np.zeros(len(yi), dtype=int)
    rng = np.random.RandomState(seed)
    splitter = (GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                if shuffled else GroupKFold(n_splits=n_splits))
    for tr, te in splitter.split(X, yi, g):
        Xtr, ytr, gtr = X[tr], yi[tr], g[tr]
        if augment_jitter:
            jit = []
            for t in set(gtr):
                m2 = gtr == t
                sd = Xtr[m2].std(axis=0, keepdims=True) + 1e-9
                jit.append(Xtr[m2] + rng.randn(*Xtr[m2].shape) * 0.05 * sd)
            Xtr = np.vstack([Xtr] + jit)
            ytr = np.concatenate([ytr] + [ytr[np.isin(gtr, t)] for t in set(gtr)])
        clf = make()
        clf.fit(Xtr, ytr)
        yp[te] = clf.predict(X[te])
    ba = round(float(balanced_accuracy_score(yi, yp)), 4)
    rec = {c: round(float((yp[yi == enc[c]] == enc[c]).mean()), 3) for c in classes}
    return ba, rec


def candidate_data():
    out = {}
    d, cols = load("6s", "shipped")
    sel, keep, y, g = fine_subset(d)
    out["A"] = (d["X"][sel][keep][:, cols].astype(np.float64), y, g, svm, False)
    d, cols = load("1s", "ALL")
    sel, keep, y, g = fine_subset(d)
    out["C"] = (d["X"][sel][keep][:, cols].astype(np.float64), y, g, logreg, False)
    out["E"] = (d["X"][sel][keep][:, cols].astype(np.float64), y, g, logreg, True)
    d, cols = load("1s", "shipped")
    sel, keep, y, g = fine_subset(d)
    out["D"] = (d["X"][sel][keep][:, cols].astype(np.float64), y, g, logreg, False)
    X, y, g = build_norm(6.0, "win_l2")
    m = y != ""
    X, y, g = X[m], y[m], g[m]
    tc = {c: len(set(g[y == c])) for c in set(y)}
    keep = np.isin(y, [c for c in tc if tc[c] >= 2])
    out["B"] = (X[keep], y[keep], g[keep], svm, False)
    X, y, g = build_norm(1.0, "win_l2")
    m = y != ""
    X, y, g = X[m], y[m], g[m]
    tc = {c: len(set(g[y == c])) for c in set(y)}
    keep = np.isin(y, [c for c in tc if tc[c] >= 2])
    out["F"] = (X[keep], y[keep], g[keep], logreg, False)
    return out


def halves(y, g):
    """Round-robin trials within class -> two stratified halves."""
    h1, h2 = [], []
    for c in sorted(set(y)):
        ts = sorted(set(g[y == c]))
        h1 += list(ts[::2])
        h2 += list(ts[1::2])
    return set(h1), set(h2)


def main():
    out = {"schema": "phantom-scientific-evaluation-v1"}
    ctrl = json.load(open(CONTROL_JSON))
    ctrl_rec = {c: v["recall"] for c, v in ctrl["per_class"].items()}
    out["control"] = {"name": "P6 fused logreg 4s (historical pooled OOF)",
                      "per_class_recall": ctrl_rec,
                      "balanced_acc_pooled": ctrl["baseline_11class"]["logreg"]["balanced_acc"]}

    cands = candidate_data()
    results = {}
    for k, (X, y, g, make, aug) in cands.items():
        ba, rec = oof(X, y, g, make, augment_jitter=aug)
        delta = {c: round(rec.get(c, 0.0) - ctrl_rec.get(c, 0.0), 3)
                 for c in sorted(set(rec) | set(ctrl_rec))}
        n_up = sum(1 for v in delta.values() if v > 0.02)
        n_dn = sum(1 for v in delta.values() if v < -0.02)
        results[k] = {"ba": ba, "per_class_recall": rec, "delta_vs_control": delta,
                      "classes_up": n_up, "classes_down": n_dn}
        print(f"cand {k}: ba={ba} up={n_up} down={n_dn}")
    out["candidates"] = results

    # de-biasing: H1/H2 selection was attempted and REJECTED as unsound at this
    # granularity (halves give 1-trial classes; 2-fold grouped CV then trains
    # without whole classes -> degenerate BA ~0). Instead: seed-replicated
    # grouped CV quantifies fold-composition noise; the paired per-class deltas
    # vs control (above) carry the evidence.
    # paired-by-seed comparison against a SCALE-MATCHED CSI-only control
    # (shipped/logreg at the candidate's own scale), computed in-script.
    # Trial sets differ across scales (window-length edge trimming), so pairing
    # is only valid within a scale: same trials, same group order -> identical
    # GroupKFold(shuffle, seed) trial assignments. Rows are reordered by group
    # first so first-appearance order is canonical for both.
    def reorder(X, y, g):
        order = np.argsort(np.array([f"{t}:{i:07d}" for i, t in enumerate(g)]))
        return X[order], y[order], g[order]

    def control(scale):
        Xc, yc, gc = build_norm(float(scale.rstrip("s")), "none")
        m = yc != ""
        Xc, yc, gc = Xc[m], yc[m], gc[m]
        tc = {c: len(set(gc[yc == c])) for c in set(yc)}
        keep = np.isin(yc, [c for c in tc if tc[c] >= 2])
        return reorder(Xc[keep], yc[keep], gc[keep])

    repl = {}
    scale_of = {"A": "6s", "B": "6s", "C": "1s", "D": "1s", "E": "1s", "F": "1s"}
    ctrls = {s: control(s) for s in ("6s", "1s")}
    ctrl_bas = {}
    for s, (Xc, yc, gc) in ctrls.items():
        bas = [oof(Xc, yc, gc, logreg, seed=seed, shuffled=True)[0]
               for seed in range(5)]
        ctrl_bas[s] = bas
        repl[f"CTRL_{s}_shipped_csi_logreg"] = {
            "seeds": bas, "mean": round(float(np.mean(bas)), 4),
            "std": round(float(np.std(bas)), 4)}
        print(f"replicate CTRL_{s}: {repl[f'CTRL_{s}_shipped_csi_logreg']}")
    for k, (X, y, g, make, aug) in cands.items():
        s = scale_of[k]
        X, y, g = reorder(X, y, g)
        Xc, yc, gc = ctrls[s]
        assert list(sorted(set(g))) == list(sorted(set(gc))), f"group mismatch {k}"
        bas = []
        for seed in range(5):
            ba, _ = oof(X, y, g, make, augment_jitter=aug, seed=seed, shuffled=True)
            bas.append(ba)
        deltas = [round(b - c, 4) for b, c in zip(bas, ctrl_bas[s])]
        repl[k] = {"seeds": bas, "mean": round(float(np.mean(bas)), 4),
                   "std": round(float(np.std(bas)), 4),
                   "paired_delta_vs_ctrl": deltas,
                   "delta_mean": round(float(np.mean(deltas)), 4),
                   "delta_std": round(float(np.std(deltas)), 4),
                   "n_seeds_better": int(sum(1 for d in deltas if d > 0))}
        print(f"replicate {k}: {repl[k]}")
    out["seed_replicates"] = repl
    out["debiased"] = {
        "method": "seed-replicated GroupKFold(shuffle) around the pooled-OOF point",
        "interpretation": ("candidate - control gap is supported if it exceeds "
                           "~2x the replicate std; H1/H2 selection-split was "
                           "rejected: 1-trial classes make nested CV degenerate "
                           "at 2-5 trials/class")}
    print("debiased:", json.dumps(out["debiased"], indent=1)[:800])

    with open(os.path.join(HERE, "ph13-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote ph13-results.json")


if __name__ == "__main__":
    main()
