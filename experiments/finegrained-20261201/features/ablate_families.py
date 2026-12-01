#!/usr/bin/env python3
"""Ph4 evaluation: feature-family ablation under grouped-by-trial CV.

Discipline (same as the P6 confusion study):
- train split only; frozen test never touched
- classes with < 2 trials are dropped AND REPORTED
- GroupKFold n_splits = min(5, min per-class trial count)
- every configuration evaluated exactly once (no tuning loops)

Protocol reconciliation (Ph4 audit, verified 2026-12-01):
- The historical P6 baselines (.424/.584/.666) are FUSED (CSI+radar+aux)
  features scored as MEAN OF PER-FOLD balanced accuracy. CSI-only under the
  identical protocol scores .3104 (fine) - the fused head-start is +.11.
- This study is CSI-primary, so controls are computed both CSI-only and
  fused, and BOTH scorings are reported: pooled out-of-fold BA (primary,
  stricter) and per-fold mean BA (historical convention). Pooled OOF on the
  original pipeline's exact X reproduced my shipped family to 4 decimals
  (.2242 == .2242), verifying stream-cache parity.

Stages:
A: per-family x 3 tasks x 2 archs at 4 s (baseline scale)
B: ALL families x 6 scales x 3 tasks x 2 archs
C: per-family x 3 tasks x 2 archs at the best 2 scales from stage B
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SCALES = ("0.5", "1", "2", "4", "6", "8")
BASELINES = {"fine": 0.4238, "core5": 0.5837, "macro4": 0.6656}

# macro4 mirrors the P6 construction exactly: it is mapped from the fine
# label set AFTER single-trial classes are dropped, so stand_to_sit (1 trial)
# is excluded and transition = sit_to_stand (2 trials, n_splits=2).
MACRO4 = {"standing": "static", "sitting": "static", "squatting": "static",
          "walking": "locomotion", "fast_walking": "locomotion",
          "entering": "locomotion", "exiting": "locomotion",
          "hand_waving": "gesture", "raising_hand": "gesture", "bending": "gesture",
          "sit_to_stand": "transition"}
CORE5 = ("fast_walking", "hand_waving", "sitting", "standing", "walking")


def archs():
    """logreg matches the shipped P6 protocol exactly (balanced class weights,
    C=1.0); histgb is the untuned gradient-boosting reference."""
    return {
        "logreg": lambda: make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=3000,
                                                           class_weight="balanced")),
        "histgb": lambda: HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.08, early_stopping=False),
    }


def load(scale):
    stem = scale if "." in scale else scale + ".0"
    d = np.load(os.path.join(HERE, f"features-{stem}s.npz"), allow_pickle=False)
    return {k: d[k] for k in d.files}


def task_labels(d, task):
    act = d["y_activity"].astype(str)
    if task == "fine":
        return act
    if task == "core5":
        return np.where(np.isin(act, CORE5), act, "")
    if task == "macro4":
        return np.array([MACRO4.get(a, "") for a in act])
    raise ValueError(task)


def grouped_cv(X, y, g, arch_name, seed=0, arch_map=None):
    """Pooled out-of-fold BA (primary) + per-fold mean BA (historical)."""
    factories = arch_map or archs()
    classes = np.unique(y)
    trial_counts = {c: len(set(g[y == c])) for c in classes}
    dropped = [c for c in classes if trial_counts[c] < 2]
    keep = np.isin(y, [c for c in classes if trial_counts[c] >= 2])
    X, y, g = X[keep], y[keep], g[keep]
    if len(set(y)) < 2:
        return None, dropped
    n_splits = min(5, min(len(set(g[y == c])) for c in set(y)))
    skf = GroupKFold(n_splits=n_splits)
    enc = {c: i for i, c in enumerate(sorted(set(y)))}
    yi = np.array([enc[c] for c in y])
    yp = np.empty_like(yi)
    fold_bas = []
    for tr, te in skf.split(X, yi, g):
        clf = factories[arch_name]()
        clf.fit(X[tr], yi[tr])
        pr = clf.predict(X[te])
        yp[te] = pr
        fold_bas.append(balanced_accuracy_score(yi[te], pr))
    ba = balanced_accuracy_score(yi, yp)
    mf = f1_score(yi, yp, average="macro", zero_division=0)
    return {"balanced_acc": round(float(ba), 4),
            "balanced_acc_perfold": round(float(np.mean(fold_bas)), 4),
            "balanced_acc_perfold_std": round(float(np.std(fold_bas)), 4),
            "macro_f1": round(float(mf), 4),
            "n_splits": n_splits, "n_windows": int(len(y)),
            "classes": sorted(set(y)), "dropped_lt2_trials": dropped}, dropped


def family_columns(names, fam):
    if fam == "ALL":
        return np.arange(len(names))
    prefix = fam + "."
    return np.array([i for i, n in enumerate(names) if n.startswith(prefix)])


def run_scale(scale, families, tasks, out):
    d = load(scale)
    names = [str(n) for n in d["names"]]
    for task in tasks:
        y = task_labels(d, task)
        sel = y != ""
        for fam in families:
            cols = family_columns(names, fam)
            if len(cols) == 0:
                continue
            X = d["X"][sel][:, cols]
            yy, gg = y[sel], d["group"][sel]
            for arch in archs():
                res, _ = grouped_cv(X, yy, gg, arch)
                if res is None:
                    continue
                key = f"{scale}s/{task}/{fam}/{arch}"
                res["dim"] = int(len(cols))
                out[key] = res
                print(f"{key}: ba={res['balanced_acc']} "
                      f"pf={res['balanced_acc_perfold']} f1={res['macro_f1']} "
                      f"(n={res['n_windows']}, splits={res['n_splits']})")


def controls(out):
    """Original-pipeline controls (exact build_windows path): the reference
    every family is compared against. CSI-only AND fused."""
    import json as _json
    sys.path.insert(0, "/Users/shivam/esp/phantom-hardware")
    from phantom_heads_classroom import build_windows
    meta = _json.load(open("/Users/shivam/esp/phantom-hardware/experiments/"
                           "overnight-20261201/dataset/dataset-meta.json"))
    ds = np.load("/Users/shivam/esp/phantom-hardware/experiments/"
                 "overnight-20261201/dataset/dataset.npz")
    W = build_windows(meta, ds, ["common_mode", "pca", "norm_amp"], 4.0, split="train")
    sel = [w for w in W if w["labels"].get("activity")]
    y_act = np.array([w["labels"]["activity"] for w in sel])
    g = np.array([w["tid"] for w in sel])
    Xc = np.stack([w["X_csi"] for w in sel]).astype(np.float64)
    Xf = np.stack([w["X_fused"] for w in sel]).astype(np.float64)
    for task in ("fine", "core5", "macro4"):
        if task == "fine":
            y = y_act
        elif task == "core5":
            y = np.where(np.isin(y_act, CORE5), y_act, "")
        else:
            y = np.array([MACRO4.get(a, "") for a in y_act])
        m = y != ""
        for view, X in (("shipped_csi", Xc), ("shipped_fused", Xf)):
            res, _ = grouped_cv(X[m], y[m], g[m], "logreg")
            if res:
                res["dim"] = int(X.shape[1])
                res["historical_perfold"] = BASELINES[task] if view == "shipped_fused" else None
                out[f"control/{task}/{view}/logreg"] = res
                print(f"control/{task}/{view}/logreg: ba={res['balanced_acc']} "
                      f"pf={res['balanced_acc_perfold']} (hist pf={BASELINES[task]})")


def main():
    out = {}
    fams = ["amp_basic", "amp_temporal", "amp_bg", "phase", "freq",
            "periodicity", "burst", "corr", "shape", "shipped"]
    tasks = ["fine", "core5", "macro4"]
    print("== controls: original pipeline, csi + fused ==")
    controls(out)
    print("== stage A: per-family at 4 s ==")
    run_scale("4", fams, tasks, out)
    print("== stage B: ALL families at all scales ==")
    run_scale_many = [s for s in SCALES]
    for s in run_scale_many:
        run_scale(s, ["ALL"], tasks, out)
    # pick best 2 scales by ALL/logreg on fine
    scored = [(k, v["balanced_acc"]) for k, v in out.items()
              if k.endswith("/fine/ALL/logreg")]
    best = sorted(scored, key=lambda kv: -kv[1])[:2]
    best_scales = [k.split("s/")[0] for k, _ in best]
    print(f"== stage C: per-family at best scales {best_scales} ==")
    for s in best_scales:
        if s == "4":
            continue
        run_scale(s, fams, tasks, out)
    with open(os.path.join(HERE, "family-ablation.json"), "w") as fh:
        json.dump({"schema": "phantom-family-eval-v1", "baselines": BASELINES,
                   "results": out}, fh, indent=1)
    print("wrote family-ablation.json")


if __name__ == "__main__":
    main()
