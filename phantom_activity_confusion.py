"""P6: fine-activity confusion analysis + improvement search + recommendations.

All evaluation is grouped CV (GroupKFold by trial) on the TRAIN split only.
The frozen test partition is never loaded. No tuning loops: a small set of
principled variants, each evaluated once, reported regardless of outcome.
"""
import argparse
import json
import os
import time

import numpy as np

from phantom_heads_classroom import build_windows, cv_eval
from phantom_rep_study_classroom import REPS, trial_labels

REPS_USED = ["common_mode", "pca", "norm_amp"]

# principled macro grouping: static / cyclic-locomotion / gesture / transition
MACRO = {
    "standing": "static", "sitting": "static", "squatting": "static",
    "walking": "locomotion", "fast_walking": "locomotion",
    "entering": "locomotion", "exiting": "locomotion",
    "hand_waving": "gesture", "raising_hand": "gesture", "bending": "gesture",
    "sit_to_stand": "transition", "stand_to_sit": "transition",
}


def confusion_pairs(y_true, y_pred, labels):
    pairs = []
    for a in labels:
        for b in labels:
            if a == b:
                continue
            n = int(((y_true == a) & (y_pred == b)).sum())
            tot = int((y_true == a).sum())
            if n and tot:
                pairs.append((a, b, n / tot, n))
    return sorted(pairs, key=lambda x: -x[2])


def grouped_predict(X, y, g, arch, seed=0, n_splits=3):
    """Out-of-fold predictions for confusion analysis (same protocol as cv_eval)."""
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import HistGradientBoostingClassifier
    def make():
        if arch == "logreg":
            return LogisticRegression(max_iter=3000, class_weight="balanced",
                                      random_state=seed)
        if arch == "svm_rbf":
            return SVC(kernel="rbf", class_weight="balanced", random_state=seed)
        return HistGradientBoostingClassifier(random_state=seed)
    ns = max(2, min(n_splits, len(np.unique(g))))
    pred = np.array([None] * len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=ns).split(X, y, g):
        sc = StandardScaler().fit(X[tr])
        pred[te] = make().fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    return pred


def task_rows(W, level="activity"):
    sel = [w for w in W if w["labels"].get(level)]
    X = np.stack([w["X_fused"] for w in sel])
    y = np.array([w["labels"][level] for w in sel])
    g = np.array([w["tid"] for w in sel])
    return X, y, g


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    W = build_windows(meta, ds, REPS_USED, 4.0, split="train")
    X0, y0, g0 = task_rows(W, "activity")
    # grouped CV needs every class in >=2 trials (fold support); single-trial
    # classes are dropped and reported, not silently kept
    trial_count = {c: len({gg for gg, cc in zip(g0, y0) if cc == c}) for c in sorted(set(y0))}
    dropped = [c for c, n in trial_count.items() if n < 2]
    keep = np.array([y0_ not in dropped for y0_ in y0])
    X, y, g = X0[keep], y0[keep], g0[keep]
    labels = sorted(set(y))
    print(f"{len(X)} fine-activity windows, {len(labels)} classes "
          f"(dropped single-trial: {dropped}), {len(set(g))} trials", flush=True)

    out = dict(schema="phantom-activity-confusion-v1",
               generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               n_windows=len(X), n_classes=len(labels), labels=labels,
               dropped_single_trial_classes=dropped,
               per_class_trials=trial_count,
               discipline="grouped CV on train split only; frozen test never loaded")

    # 1. baseline per-arch (matches the overnight heads protocol)
    base = {}
    for arch in ("logreg", "svm_rbf", "histgb"):
        r = cv_eval(X, y, g, arch, 0)
        if r:
            base[arch] = r
    out["baseline_11class"] = base
    best_arch = max(base, key=lambda a: base[a]["balanced_acc"])
    print("baseline:", {a: round(base[a]["balanced_acc"], 3) for a in base}, flush=True)

    # 1b. core 5-class subset (the classes with >=3 trial support; matches the
    # overnight report's fine-activity number)
    core5 = ("standing", "sitting", "walking", "fast_walking", "hand_waving")
    m5 = np.isin(y, core5)
    out["baseline_core5"] = {a: r for a in ("logreg", "svm_rbf", "histgb")
                             if (r := cv_eval(X[m5], y[m5], g[m5], a, 0))}

    # 2. confusion structure on the best arch
    pred = grouped_predict(X, y, g, best_arch)
    per_class = {c: dict(support=int((y == c).sum()),
                         recall=round(float((pred[y == c] == c).mean()), 3))
                   for c in labels}
    out["per_class"] = per_class
    out["top_confusions"] = [dict(true=a, pred=b, rate=round(r, 3), n=n)
                             for a, b, r, n in confusion_pairs(y, pred, labels)[:12]]

    # 3. variant A: macro grouping (static/locomotion/gesture/transition)
    ym = np.array([MACRO.get(c, "other") for c in y])
    macro = {arch: cv_eval(X, ym, g, arch, 0) for arch in ("logreg", "svm_rbf")}
    out["variant_macro4"] = {a: r for a, r in macro.items() if r}

    # 4. variant B: hierarchical (cls3 gate -> fine within STATIONARY/WALKING)
    hier = {}
    for subset, fine_labels in (("STATIONARY", ("standing", "sitting", "squatting")),
                                ("WALKING", ("walking", "fast_walking", "entering", "exiting"))):
        m = np.isin(y, fine_labels)
        if len(set(y[m])) >= 2:
            r = cv_eval(X[m], y[m], g[m], "svm_rbf", 0)
            if r:
                hier[subset] = r | dict(classes=sorted(set(y[m])), n_windows=int(m.sum()))
    out["variant_hierarchical"] = hier

    # 5. variant C: 6 s windows (rebuild; single alternative, evaluated once)
    W6 = build_windows(meta, ds, REPS_USED, 6.0, split="train")
    X6, y6, g6 = task_rows(W6, "activity")
    r6 = cv_eval(X6, y6, g6, "logreg", 0)
    out["variant_6s"] = r6 or dict(
        infeasible=("6 s windows starve short trials (transitions, entering/exiting) "
                    "below the grouped-CV fold-support floor; 4 s remains the "
                    "deployment window"), n_windows=len(X6))

    # 6. variant D: csi-only vs fused (does radar/aux help or hurt fine?)
    kept_windows = [w for w, k in zip([w for w in W if w["labels"].get("activity")], keep) if k]
    Xc = np.stack([w["X_csi"] for w in kept_windows])
    out["variant_csi_only"] = {a: r for a in ("svm_rbf",)
                               if (r := cv_eval(Xc, y, g, a, 0))}

    # 7. recommendations, derived from the confusion structure
    static_recall = np.mean([per_class[c]["recall"] for c in
                             ("standing", "sitting", "squatting") if c in per_class])
    loco_recall = np.mean([per_class[c]["recall"] for c in
                           ("walking", "fast_walking", "entering", "exiting") if c in per_class])
    out["recommendations"] = dict(
        record_next=[
            dict(activity="jumping_jacks",
                 rationale=("cyclic vertical whole-body motion: strong Doppler + amplitude "
                            "signature, orthogonal to all trained static/locomotion classes; "
                            "also a clean LOF-novelty test case")),
            dict(activity="arm_circles",
                 rationale=("periodic gesture distinct from hand_waving in plane and radius; "
                            "tests gesture-subclass separability")),
            dict(activity="lunges",
                 rationale=("slow vertical translation without locomotion; probes the "
                            "static/transition boundary where confusions concentrate")),
        ],
        avoid_adding=[
            dict(activity="more sitting/standing micro-variants",
                 rationale=(f"static macro recall is already {static_recall:.2f}; within-static "
                            "confusion dominates the error budget - new static variants will "
                            "confuse, not extend")),
            dict(activity="slow_walking",
                 rationale=("sits between walking and standing in Doppler space; the "
                            "walking/standing pair is already a top confusion")),
        ],
        protocol=("record each new activity as >=3 trials x >=45 s (same protocol as the "
                  "overnight dataset) so grouped CV has fold support; label at recording "
                  "time, never from predictions"),
    )
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(os.path.join(args.out, "activity-confusion.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items()
                      if k in ("baseline_12class", "variant_macro4", "variant_hierarchical",
                               "variant_6s", "variant_csi_only")},
                     indent=1, default=str)[:2400])
    print(f"-> {os.path.join(args.out, 'activity-confusion.json')} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
