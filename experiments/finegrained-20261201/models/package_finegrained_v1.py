#!/usr/bin/env python3
"""Ph15: package the finegrained supported model as a checkpointed bundle.

Configuration: the ONLY Ph13-supported improvement - 1s windows, shipped
feature family (common_mode + norm_amp + pca8), win_l2 normalization, logreg.
Trained on ALL train trials (frozen test never loaded). Metrics recorded
honestly: paired-seed protocol (primary) + deterministic fold (labeled
fold-composition-dependent). Output: models/finegrained-v1/ in repo root,
mirroring the activity-v1 checkpoint conventions (sha256-verified load).
"""
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "features"))
sys.path.insert(0, os.path.join(HERE, "..", "viz"))
import signatures as S  # noqa: E402
from feature_lib import f_shipped  # noqa: E402
from ph11_adaptation import normalize  # noqa: E402

OUT = "/Users/shivam/esp/phantom-hardware/models/finegrained-v1"
PH13 = os.path.join(HERE, "..", "eval", "ph13-results.json")

BUNDLE_SCHEMA = "phantom-finegrained-bundle-v1"


def build_train(scale_s=1.0):
    """Replicates ph11_adaptation.build(win_l2) exactly, also returning ctx."""
    _d, labels = S.load()
    n = int(scale_s * S.FS)
    hop = n // 2
    rows, ys, gs = [], [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train":
            continue
        a = S.trial_arrays(tid)
        amp = normalize(a["amp"], "win_l2", 0.0, 2.0 * S.FS)
        mask = a["mask"]
        for s in range(0, len(amp) - n + 1, hop):
            if mask[s:s + n].mean() < 0.9:
                continue
            rows.append(amp[s:s + n])
            ys.append(lab["activity"] or "")
            gs.append(tid)
    A = np.concatenate(rows)
    mu = A.mean(axis=0)
    _u, _sv, vt = np.linalg.svd((A - mu)[::max(1, len(A) // 6000)],
                                full_matrices=False)
    ctx = {"pca_mu": mu, "pca_v": vt[:8]}
    X = np.stack([f_shipped(r, None, None, None, ctx)[0] for r in rows])
    return (np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0),
            np.asarray(ys), np.asarray(gs), ctx)


def main():
    X, y, g, ctx = build_train(1.0)
    act = y != ""
    X, y, g = X[act], y[act], g[act]
    classes = sorted(set(y))
    tc = {c: len(set(g[y == c])) for c in classes}
    keep_classes = [c for c in classes if tc[c] >= 2]
    keep = np.isin(y, keep_classes)
    X, y = X[keep], y[keep]
    enc = {c: i for i, c in enumerate(keep_classes)}
    yi = np.array([enc[c] for c in y])
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(scaler.transform(X), yi)

    ph13 = json.load(open(PH13))
    f_rep = ph13["seed_replicates"]["F"]
    f_det = ph13["candidates"]["F"]
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "task": "fine-activity",
        "labels": keep_classes,
        "window_s": 1.0,
        "normalization": "win_l2",
        "features": "shipped(common_mode + norm_amp + pca8, 224 dims)",
        "pca_ctx": ctx,
        "scaler": scaler,
        "model": clf,
        "inference": ("win_l2-normalize each 20 Hz packet's 56-carrier vector; "
                      "window 1.0 s (20 samples); f_shipped with pca_ctx; "
                      "scaler.transform; model.predict_proba"),
    }
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "bundle.joblib")
    joblib.dump(bundle, path)
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    meta = {
        "schema": "phantom-activity-checkpoint-v1",
        "file": "bundle.joblib",
        "sha256": digest,
        "deployable": False,
        "research_only": True,
        "bundle_schema": BUNDLE_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": {
            "dataset": "experiments/finegrained-20261201 streams, train split only",
            "training": "grouped-by-trial discipline; frozen test never loaded",
            "evaluation": "experiments/finegrained-20261201/eval/ph13-results.json",
        },
        "cv_metrics": {
            "paired_seed_protocol": {
                "mean_ba": f_rep["mean"], "std_ba": f_rep["std"],
                "per_seed_ba": f_rep["seeds"],
                "paired_delta_vs_1s_control": f_rep["paired_delta_vs_ctrl"],
                "delta_mean": f_rep["delta_mean"],
                "seeds_better_than_control": f_rep["n_seeds_better"],
                "note": "PRIMARY, honest estimate (Ph13 protocol)"},
            "deterministic_fold": {
                "ba": f_det["ba"],
                "note": "fold-composition-dependent; do not quote without the "
                        "paired-seed numbers"},
        },
        "labels": keep_classes,
        "notes": ("research bundle: task schema (fine-activity-11) differs from "
                  "the studio activity-v1 engine (occ/count/cls3/movement); not "
                  "wired into live inference. Selector: --activity-bundle only "
                  "loads phantom-activity-bundle-v1 schema dirs."),
    }
    with open(os.path.join(OUT, "checkpoint.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote {OUT} sha256={digest[:16]}... labels={len(keep_classes)}")
    print(f"paired-seed BA {f_rep['mean']}+-{f_rep['std']}, "
          f"delta {f_rep['delta_mean']} ({f_rep['n_seeds_better']}/5 seeds)")


if __name__ == "__main__":
    main()
