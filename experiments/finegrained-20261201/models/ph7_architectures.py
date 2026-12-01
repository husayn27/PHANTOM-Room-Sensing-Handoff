#!/usr/bin/env python3
"""Ph7: flat vs hierarchical vs multi-task architectures (grouped OOF, train split).

Base representation: ALL families @ 1 s (Ph4 stage-C winner region) with the
shipped family as control. Every variant evaluated once.

Variants:
1. flat logreg (reference, reuses Ph6 protocol)
2. hierarchical: macro4 gate -> fine within gate (covers all 11 classes;
   the P6 cls3-gate hierarchy left gesture classes ungated)
3. multi-task proxy: MLP with shared hidden layers on concatenated task
   one-hots [macro4(4) + fine(11)] decoded per block
4. stacked: OOF macro4 predictions appended as features to the fine head

Also reports hierarchical coherence: fraction of fine predictions whose
implied macro group matches the macro head's prediction.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.path.join(HERE, "..", "features")
sys.path.insert(0, FEAT)
from ablate_families import MACRO4  # noqa: E402

MACRO_OF = MACRO4
GATE_MEMBERS = {}
for _a, _m in MACRO_OF.items():
    GATE_MEMBERS.setdefault(_m, []).append(_a)


def logreg():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced"))


def oof_predict(X, yi, g, make, n_splits):
    yp = np.zeros(len(yi), dtype=int)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yi, g):
        clf = make()
        clf.fit(X[tr], yi[tr])
        yp[te] = clf.predict(X[te])
    return yp


def main():
    d = np.load(os.path.join(FEAT, "features-1.0s.npz"), allow_pickle=False)
    X_all, g = d["X"], d["group"].astype(str)
    act = d["y_activity"].astype(str)
    out = {"schema": "phantom-architectures-v1", "results": {}}

    # fine task subset (drop <2-trial classes, same as Ph4/Ph6)
    trial_counts = {c: len(set(g[act == c])) for c in set(act) if c}
    dropped = [c for c, n in trial_counts.items() if 0 < n < 2]
    sel = (act != "") & ~np.isin(act, dropped)
    X, y, gg = X_all[sel], act[sel], g[sel]
    ym = np.array([MACRO_OF[c] for c in y])
    enc_f = {c: i for i, c in enumerate(sorted(set(y)))}
    enc_m = {c: i for i, c in enumerate(sorted(set(ym)))}
    yf = np.array([enc_f[c] for c in y])
    ymi = np.array([enc_m[c] for c in ym])
    n_splits = min(5, min(trial_counts[c] for c in set(y) if trial_counts[c]))
    R = out["results"]
    out["dropped"] = dropped
    out["n_windows"] = int(len(y))

    # 1. flat
    yp_flat = oof_predict(X, yf, gg, logreg, n_splits)
    R["flat"] = {"fine_pooled_ba": round(float(balanced_accuracy_score(yf, yp_flat)), 4)}

    # 2. hierarchical macro gate
    yp_gate = oof_predict(X, ymi, gg, logreg, n_splits)
    yp_hier = np.zeros(len(yf), dtype=int)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yf, gg):
        gate = logreg().fit(X[tr], ymi[tr])
        gate_pred = gate.predict(X[te])
        for m_name, members in GATE_MEMBERS.items():
            idx_tr = np.isin(y[tr], members)
            idx_te = te[gate_pred == enc_m[m_name]]
            if not len(idx_te):
                continue
            if len(set(y[tr][idx_tr])) < 2:
                # gate cell with <2 classes in train: fall back to macro prior class
                yp_hier[idx_te] = enc_f[sorted(set(y[tr][idx_tr]))[0]] if idx_tr.any() else 0
                continue
            sub = logreg().fit(X[tr][idx_tr], yf[tr][idx_tr])
            preds = sub.predict(X[idx_te])
            yp_hier[idx_te] = preds
    R["hierarchical_macro"] = {
        "fine_pooled_ba": round(float(balanced_accuracy_score(yf, yp_hier)), 4),
        "gate_pooled_ba": round(float(balanced_accuracy_score(ymi, yp_gate)), 4)}

    # 3. multi-task proxy: MLP on concatenated one-hots
    Y = np.zeros((len(yf), len(enc_f) + len(enc_m)))
    Y[np.arange(len(yf)), yf] = 1.0
    Y[np.arange(len(yf)), len(enc_f) + ymi] = 1.0
    yp_mt_f = np.zeros(len(yf), dtype=int)
    yp_mt_m = np.zeros(len(yf), dtype=int)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yf, gg):
        mlp = make_pipeline(StandardScaler(),
                            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                                          early_stopping=True, random_state=0))
        mlp.fit(X[tr], Y[tr])
        P = mlp.predict(X[te])
        yp_mt_f[te] = P[:, :len(enc_f)].argmax(axis=1)
        yp_mt_m[te] = P[:, len(enc_f):].argmax(axis=1)
    R["multitask_mlp"] = {
        "fine_pooled_ba": round(float(balanced_accuracy_score(yf, yp_mt_f)), 4),
        "macro_pooled_ba": round(float(balanced_accuracy_score(ymi, yp_mt_m)), 4)}

    # 4. stacked: OOF macro preds as features
    Xs = np.column_stack([X, np.eye(len(enc_m))[yp_gate]])
    yp_stack = oof_predict(Xs, yf, gg, logreg, n_splits)
    R["stacked_macro_feats"] = {"fine_pooled_ba": round(float(balanced_accuracy_score(yf, yp_stack)), 4)}

    # coherence of flat fine preds with macro head
    macro_of_fine = np.array([ymi[np.argmax(yf == c)] for c in range(len(enc_f))])
    coh = float((macro_of_fine[yp_flat] == yp_gate).mean())
    R["coherence_flat_vs_gate"] = round(coh, 3)

    with open(os.path.join(HERE, "ph7-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
