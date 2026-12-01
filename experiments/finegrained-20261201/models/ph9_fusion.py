#!/usr/bin/env python3
"""Ph9: sensor fusion study (train split, grouped-by-trial CV, one-shot).

Question: do radar/aux add anything ON TOP of the improved CSI features?
Controls showed fused shipped@4s adds +.11 over CSI-only at 4 s. Retest at
the Ph4/Ph6 scales with the Ph6 archs.

Views per scale (1 s and 6 s):
- csi: CSI features (shipped family at 6 s; ALL at 1 s)
- rad: radar1+radar2 window stats (shipped-compatible construction)
- aux: aux window stats
- early: csi+rad+aux concatenated (early fusion)
- late: average of OOF class-probabilities of csi-only and rad+aux models

Archs: logreg + svm_rbf (the Ph6 winners). Tasks: fine, core5, macro4, count3.
Output: ph9-results.json + per-class recall deltas (Wi-Fi contribution per activity).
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
DATA = os.path.join(HERE, "..", "data")
sys.path.insert(0, FEAT)
sys.path.insert(0, os.path.join(FEAT, "..", "viz"))
from ablate_families import CORE5, MACRO4  # noqa: E402
import signatures as S  # noqa: E402


def arch(name):
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                               probability=True, random_state=0))



def feat_path(scale):
    stem = scale.rstrip("s")
    if "." not in stem:
        stem += ".0"
    return os.path.join(FEAT, f"features-{stem}s.npz")

def radar_feats(t, x, lo, hi):
    m = (t >= lo) & (t < hi)
    if not m.any():
        return np.zeros(7)
    w = x[m]
    return np.array([w[:, 0].mean(), w[:, 0].std(), w[:, 0].max(),
                     w[:, 1].mean(), w[:, 1].std(), w[:, 1].max(), m.sum() / 10.0],
                    dtype=np.float64)


def aux_feats(t, x, lo, hi):
    m = (t >= lo) & (t < hi)
    if not m.any():
        return np.zeros(6)
    w = x[m]
    mag = np.sqrt((w[:, :3] ** 2).sum(axis=1))
    return np.array([mag.mean(), mag.std(), mag.max(), w[:, 3].mean(), w[:, 3].std(),
                     w[:, 3].max()], dtype=np.float64)


def motion_window_feats(scale):
    """Radar/aux stats per cached window (aligned by tid + win_start via grid_t0)."""
    import json as _json
    L = _json.load(open(os.path.join(DATA, "streams-labels.json")))["trials"]
    ds = np.load(os.path.join(DATA, "streams.npz"))
    d = np.load(feat_path(scale), allow_pickle=False)
    out_r, out_a = [], []
    scale_f = float(scale.rstrip("s"))
    for tid, ws in zip(d["group"].astype(str), d["win_start"]):
        r1t, r1x = ds[f"{tid}__radar1_t"], ds[f"{tid}__radar1_x"]
        r2t, r2x = ds[f"{tid}__radar2_t"], ds[f"{tid}__radar2_x"]
        at, ax = ds[f"{tid}__aux_t"], ds[f"{tid}__aux_x"]
        lo = L[tid]["grid_t0"] + float(ws) * 1e9
        hi = lo + scale_f * 1e9
        out_r.append(np.concatenate([radar_feats(r1t, r1x, lo, hi),
                                     radar_feats(r2t, r2x, lo, hi)]))
        out_a.append(aux_feats(at, ax, lo, hi))
    return np.asarray(out_r), np.asarray(out_a)


def task_y(d, task):
    act = d["y_activity"].astype(str)
    if task == "fine":
        return act
    if task == "core5":
        return np.where(np.isin(act, CORE5), act, "")
    if task == "macro4":
        return np.array([MACRO4.get(a, "") for a in act])
    return d["y_count"].astype(str)


def cv_probs(X, yi, g, name, n_splits):
    """OOF predictions + probabilities (SVC probability / logreg predict_proba)."""
    yp = np.zeros(len(yi), dtype=int)
    P = np.zeros((len(yi), len(set(yi))))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, yi, g):
        clf = arch(name)
        clf.fit(X[tr], yi[tr])
        yp[te] = clf.predict(X[te])
        P[te][:, clf.classes_] = clf.predict_proba(X[te])
    return yp, P


def prep(y, g):
    classes = np.unique(y)
    tc = {c: len(set(g[y == c])) for c in classes}
    keep = np.isin(y, [c for c in classes if tc[c] >= 2])
    y, g = y[keep], g[keep]
    enc = {c: i for i, c in enumerate(sorted(set(y)))}
    yi = np.array([enc[c] for c in y])
    n_splits = min(5, min(len(set(g[y == c])) for c in set(y)))
    return yi, g, enc, n_splits, keep


def main():
    out = {"schema": "phantom-fusion-v1", "results": {}}
    R = out["results"]
    for scale, fam in (("6s", "shipped"), ("1s", "ALL")):
        d = np.load(feat_path(scale), allow_pickle=False)
        names = [str(n) for n in d["names"]]
        cols = (np.arange(len(names)) if fam == "ALL"
                else np.array([i for i, n in enumerate(names) if n.startswith("shipped.")]))
        Xcsi = d["X"][:, cols]
        Xrad, Xaux = motion_window_feats(scale)
        g_all = d["group"].astype(str)
        for task in ("fine", "core5", "macro4", "count3"):
            y = task_y(d, task)
            sel = y != ""
            yi, gg, enc, n_splits, keep2 = prep(y[sel], g_all[sel])
            views = {"csi": Xcsi[sel][keep2], "rad_aux": np.hstack([Xrad, Xaux])[sel][keep2],
                     "early": np.hstack([Xcsi, Xrad, Xaux])[sel][keep2]}
            probs = {}
            for view, X in views.items():
                for a in ("logreg", "svm_rbf"):
                    yp, P = cv_probs(X, yi, gg, a, n_splits)
                    ba = balanced_accuracy_score(yi, yp)
                    R[f"{scale}/{task}/{view}/{a}"] = {
                        "balanced_acc": round(float(ba), 4), "n_windows": int(len(yi)),
                        "n_splits": n_splits, "dim": int(X.shape[1])}
                    probs[(view, a)] = P
            for a in ("logreg", "svm_rbf"):
                P = 0.5 * (probs[("csi", a)] + probs[("rad_aux", a)])
                yp = P.argmax(axis=1)
                R[f"{scale}/{task}/late/{a}"] = {
                    "balanced_acc": round(float(balanced_accuracy_score(yi, yp)), 4),
                    "n_windows": int(len(yi)), "n_splits": n_splits}
            print(f"{scale}/{task}: " + " ".join(
                f"{v}/{a}={R[f'{scale}/{task}/{v}/{a}']['balanced_acc']:.3f}"
                for v in ("csi", "rad_aux", "early", "late") for a in ("logreg", "svm_rbf")))

    # per-class recall deltas: csi vs early, best arch, fine task, both scales
    detail = {}
    for scale, fam in (("6s", "shipped"), ("1s", "ALL")):
        d = np.load(feat_path(scale), allow_pickle=False)
        names = [str(n) for n in d["names"]]
        cols = (np.arange(len(names)) if fam == "ALL"
                else np.array([i for i, n in enumerate(names) if n.startswith("shipped.")]))
        Xcsi = d["X"][:, cols]
        Xrad, Xaux = motion_window_feats(scale)
        y = d["y_activity"].astype(str)
        g_all = d["group"].astype(str)
        sel = y != ""
        yi, gg, enc, n_splits, keep2 = prep(y[sel], g_all[sel])
        dec = {i: c for c, i in enc.items()}
        recalls = {}
        for view, X in (("csi", Xcsi[sel][keep2]), ("early", np.hstack([Xcsi, Xrad, Xaux])[sel][keep2])):
            yp, _P = cv_probs(X, yi, gg, "svm_rbf", n_splits)
            recalls[view] = {dec[c]: float(((yp[yi == c] == c).mean()) if (yi == c).any() else 0.0)
                             for c in sorted(set(yi))}
        detail[scale] = {c: {"csi": round(recalls["csi"][c], 3),
                             "fused": round(recalls["early"][c], 3),
                             "delta": round(recalls["early"][c] - recalls["csi"][c], 3)}
                         for c in recalls["csi"]}
    out["per_class_recall_delta"] = detail

    with open(os.path.join(HERE, "ph9-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote ph9-results.json")


if __name__ == "__main__":
    main()
