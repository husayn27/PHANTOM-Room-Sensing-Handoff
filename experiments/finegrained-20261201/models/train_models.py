#!/usr/bin/env python3
"""Ph6: dedicated activity models, grouped-by-trial CV, one-shot configs.

Pre-declared candidates (no tuning loops):
- feature sets: shipped (224 dims, parity control) and ALL (1171 dims)
- scales: 0.5 / 1 / 6 s (from the Ph4 sweep: sub-2s best for fine, 6s informative)
- classical archs: logreg, svm_rbf, rf, knn (same families as the heads study)
- temporal NN proxies (no torch in this environment):
  * MLP on ALL features (deep tabular baseline)
  * MLP on the FLATTENED raw 1 s amplitude window (20x56, closest available
    approximation to a temporal model on the CSI matrix)

Outputs: model-results.json (aggregate) + per-class P/R/F1 + confusion for
the best fine-task config (feeds Ph13/Ph14).
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "..", "features")
sys.path.insert(0, FEAT)
from ablate_families import CORE5, MACRO4, grouped_cv  # noqa: E402


def model_archs():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(),
                                        __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(
                                            max_iter=3000, class_weight="balanced")),
        "svm_rbf": lambda: make_pipeline(StandardScaler(),
                                         SVC(kernel="rbf", class_weight="balanced")),
        "rf": lambda: RandomForestClassifier(n_estimators=400,
                                             class_weight="balanced_subsample",
                                             random_state=0, n_jobs=4),
        "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "mlp": lambda: make_pipeline(StandardScaler(),
                                     MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                                                   early_stopping=True, random_state=0)),
    }


def load(scale):
    scale = str(scale).rstrip("s")
    stem = scale if "." in scale else scale + ".0"
    d = np.load(os.path.join(FEAT, f"features-{stem}s.npz"), allow_pickle=False)
    return {k: d[k] for k in d.files}


def task_y(d, task):
    act = d["y_activity"].astype(str)
    if task == "fine":
        return act
    if task == "core5":
        return np.where(np.isin(act, CORE5), act, "")
    return np.array([MACRO4.get(a, "") for a in act])


def family_cols(names, fam):
    if fam == "ALL":
        return np.arange(len(names))
    return np.array([i for i, n in enumerate(names) if str(n).startswith(fam + ".")])


def flat_amp_windows(scale="1"):
    """Raw amplitude windows flattened (T*56) for the temporal-MLP proxy."""
    sys.path.insert(0, os.path.join(FEAT, "..", "viz"))
    import signatures as S
    _, labels = S.load()
    n = int(float(scale) * S.FS)
    hop = n // 2
    rows, grp = [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train" or not lab["activity"]:
            continue
        a = S.trial_arrays(tid)
        amp, mask = a["amp"], a["mask"]
        for s in range(0, len(amp) - n + 1, hop):
            if mask[s:s + n].mean() < 0.9:
                continue
            rows.append(np.nan_to_num(amp[s:s + n], nan=0.0).ravel())
            grp.append(tid)
    return np.asarray(rows, dtype=np.float32), np.asarray(grp)


def per_class_report(y, yp):
    labels = sorted(set(y) | set(yp))
    p, r, f, s = precision_recall_fscore_support(y, yp, labels=labels, zero_division=0)
    cm = confusion_matrix(y, yp, labels=labels)
    return {c: {"precision": round(float(pi), 3), "recall": round(float(ri), 3),
                "f1": round(float(fi), 3), "support": int(si)}
            for c, pi, ri, fi, si in zip(labels, p, r, f, s)}, labels, cm.tolist()


def main():
    out = {"schema": "phantom-models-v1", "results": {}}
    R = out["results"]
    configs = []
    for scale in ("1", "0.5", "6"):
        for fam in ("shipped", "ALL"):
            for task in ("fine", "core5", "macro4"):
                configs.append((scale, fam, task))
    for scale, fam, task in configs:
        d = load(scale)
        cols = family_cols(d["names"], fam)
        y = task_y(d, task)
        sel = y != ""
        X, yy, gg = d["X"][sel][:, cols], y[sel], d["group"][sel]
        for arch in model_archs():
            res, dropped = grouped_cv(X, yy, gg, arch, arch_map=model_archs())
            if res:
                k = f"{scale}s/{fam}/{task}/{arch}"
                R[k] = res
                print(f"{k}: pooled={res['balanced_acc']} pf={res['balanced_acc_perfold']}")

    print("== temporal-MLP proxy: flattened 1 s amp ==")
    Xa, ga = flat_amp_windows("1")
    d1 = load("1")
    ya = task_y(d1, "fine")
    sel = ya != ""
    assert len(ga) == sel.sum(), f"alignment mismatch {len(ga)} vs {sel.sum()}"
    yy = ya[sel]
    assert (ga == d1["group"][sel]).all()
    res, _ = grouped_cv(Xa.astype(np.float64), yy, ga, "mlp", arch_map=model_archs())
    R["1s/flatamp/fine/mlp"] = res
    print(f"1s/flatamp/fine/mlp: pooled={res['balanced_acc']} pf={res['balanced_acc_perfold']}")

    # per-class detail for the best fine config (pooled OOF, logreg-based best expected)
    fine_keys = [(k, v["balanced_acc"]) for k, v in R.items() if "/fine/" in k]
    best_k, _ = max(fine_keys, key=lambda kv: kv[1])
    scale, fam, _t, arch = best_k.split("/")
    d = load(scale)
    cols = family_cols(d["names"], fam)
    y = task_y(d, "fine")
    sel = y != ""
    X, yy, gg = d["X"][sel][:, cols], y[sel], d["group"][sel]
    classes = np.unique(yy)
    keep = np.isin(yy, [c for c in classes if len(set(gg[yy == c])) >= 2])
    X, yy, gg = X[keep], yy[keep], gg[keep]
    enc = {c: i for i, c in enumerate(sorted(set(yy)))}
    dec = {i: c for c, i in enc.items()}
    yint = np.array([enc[c] for c in yy])
    yp_int = np.empty_like(yint)
    for tr, te in GroupKFold(n_splits=2).split(X, yint, gg):
        clf = model_archs()[arch]()
        clf.fit(X[tr], yint[tr])
        yp_int[te] = clf.predict(X[te])
    yy = np.array([dec[i] for i in yint])
    yp = np.array([dec[i] for i in yp_int])
    pc, labels, cm = per_class_report(yy, yp)
    out["best_fine"] = {"config": best_k, "per_class": pc,
                        "labels": labels, "confusion": cm,
                        "pooled_ba": round(float(balanced_accuracy_score(yy, yp)), 4),
                        "macro_f1": round(float(f1_score(yy, yp, average="macro")), 4)}
    print(f"best fine config: {best_k} pooled={out['best_fine']['pooled_ba']}")

    with open(os.path.join(HERE, "model-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote model-results.json")


if __name__ == "__main__":
    main()
