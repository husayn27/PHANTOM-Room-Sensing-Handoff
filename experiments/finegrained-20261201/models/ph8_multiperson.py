#!/usr/bin/env python3
"""Ph8: multi-person activity recognition (train split, grouped-by-trial CV).

Pre-declared one-shot tasks:
1. count3 (0/1/2) — reference control vs the shipped count head
2. n_moving / n_stationary (0/1/2) — derived per-trial labels (constant per trial)
3. two-person fine (10 classes; <2-trial classes dropped and reported)
4. multi-label per-person activities (binary relevance, occupied trials)
5. count separability check: single walking vs both_walking (Ph3 found chance
   on 23-d signatures; retest with the full 1 s feature set)

Primary config: ALL families @ 1 s, logreg. Control: shipped @ 4 s (deployment parity).
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "..", "features")
sys.path.insert(0, FEAT)
from ablate_families import grouped_cv  # noqa: E402

LABELS = os.path.join(HERE, "..", "data", "streams-labels.json")


def load(scale):
    stem = scale if "." in scale else scale + ".0"
    return np.load(os.path.join(FEAT, f"features-{stem}s.npz"), allow_pickle=False)


def logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def run(R, name, X, y, g, min_trials=2):
    res, dropped = grouped_cv(X, y, g, "logreg")
    if res:
        res["dropped_lt2_trials"] = [str(x) for x in dropped]
        R[name] = res
        print(f"{name}: pooled={res['balanced_acc']} pf={res['balanced_acc_perfold']} "
              f"(n={res['n_windows']}, splits={res['n_splits']}, dropped={dropped})")


def main():
    L = json.load(open(LABELS))["trials"]
    d1 = load("1")          # primary
    d4 = load("4")          # control
    out = {"schema": "phantom-multiperson-v1", "results": {}}
    R = out["results"]

    for tag, d in (("1s_ALL", d1), ("4s_shipped", d4)):
        X = d["X"]
        if tag == "4s_shipped":
            cols = np.array([i for i, n in enumerate(d["names"])
                             if str(n).startswith("shipped.")])
            X = X[:, cols]
        g = d["group"].astype(str)
        y_count = d["y_count"].astype(str)
        y_two = d["y_two"].astype(str)
        y_multi = d["y_multi"].astype(str)
        y_occ = d["occ"] if "occ" in d.files else d["y_occ"]
        y_occ = y_occ.astype(str)

        # 1. count3
        run(R, f"{tag}/count3", X, y_count, g)

        # 2./3. n_moving / n_stationary (occupied only)
        nm = np.array([str(L[t]["n_moving"]) if t in L and L[t]["n_moving"] is not None else ""
                       for t in g])
        ns = np.array([str(L[t]["n_stationary"]) if t in L and L[t]["n_stationary"] is not None else ""
                       for t in g])
        occ = y_occ == "OCCUPIED"
        run(R, f"{tag}/n_moving", X[occ & (nm != "")], nm[occ & (nm != "")], g[occ & (nm != "")])
        run(R, f"{tag}/n_stationary", X[occ & (ns != "")], ns[occ & (ns != "")], g[occ & (ns != "")])

        # 4. two-person fine
        m2 = y_two != ""
        run(R, f"{tag}/two_person_fine", X[m2], y_two[m2], g[m2])

        # 6. count separability: single walking vs both_walking
        y_act = d["y_activity"].astype(str)
        m_sep = (y_act == "walking") | (y_two == "both_walking")
        y_sep = np.where(y_two[m_sep] == "both_walking", "two", "one")
        run(R, f"{tag}/one_vs_two_walking", X[m_sep], y_sep, g[m_sep])

        # 5. multi-label (binary relevance) on occupied trials with multi labels
        ml = [m.split(",") if m else [] for m in y_multi]
        labels = sorted({a for mm in ml for a in mm} - {""})
        label_trials = {lab: set(g[i] for i in range(len(g)) if lab in ml[i]) for lab in labels}
        labels = [lab for lab in labels if len(label_trials[lab]) >= 2]
        if labels:
            Y = np.zeros((len(g), len(labels)))
            for j, lab in enumerate(labels):
                Y[:, j] = [1.0 if lab in mm else 0.0 for mm in ml]
            sel = occ
            yp = np.zeros_like(Y[sel])
            ns_ = min(5, min(len(label_trials[lab]) for lab in labels))
            for tr, te in GroupKFold(n_splits=ns_).split(X[sel], Y[sel], g[sel]):
                for j in range(len(labels)):
                    if len(set(Y[sel][tr, j])) < 2:
                        yp[te, j] = 0.0
                        continue
                    clf = logreg()
                    clf.fit(X[sel][tr], Y[sel][tr, j])
                    yp[te, j] = clf.predict(X[sel][te])
            per_label = {lab: {"f1": round(float(f1_score(Y[sel][:, j], yp[:, j])), 3),
                               "prevalence": round(float(Y[sel][:, j].mean()), 3),
                               "trials_pos": len(label_trials[lab])}
                         for j, lab in enumerate(labels)}
            exact = float((yp == Y[sel]).all(axis=1).mean())
            R[f"{tag}/multilabel"] = {"per_label_f1": per_label,
                                      "exact_match": round(exact, 3),
                                      "n_windows": int(sel.sum()), "n_splits": ns_}
            print(f"{tag}/multilabel: exact={exact:.3f} labels={labels}")

    with open(os.path.join(HERE, "ph8-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote ph8-results.json")


if __name__ == "__main__":
    main()
