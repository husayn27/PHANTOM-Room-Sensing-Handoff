"""Phase 1/3: train and package the PHANTOM activity intelligence bundle.

Trains occupancy / occupant-count / 3-class / movement heads for three feature
views (csi-only, radar-only, fused) on the classroom TRAIN split only, fits the
LOF novelty gate and class centroids, runs grouped-CV to attach per-head CV
metrics (for the validated-vs-experimental badges), and writes:

  models/activity-v1/bundle.joblib   (all parameters, one file)
  models/activity-v1/checkpoint.json (sha256, provenance, metrics, deployable)

The frozen test partition is never loaded here (build_windows split="train").
The previously deployed models are untouched; this bundle is an additional,
independent artifact.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from phantom_heads_classroom import build_windows, cv_eval

BUNDLE_SCHEMA = "phantom-activity-bundle-v1"
VIEWS = ("csi", "radar", "fused")
HEADS = ("occ", "count", "cls3", "movement")
ARCH = dict(occ="logreg", count="logreg", cls3="svm_rbf", movement="histgb")
REPS_USED = ("common_mode", "pca", "norm_amp")
WIN_S = 4.0
HOP_S = 2.0
FS = 20.0


def _make_head(name, seed):
    if ARCH[name] == "logreg":
        return LogisticRegression(max_iter=3000, class_weight="balanced",
                                  random_state=seed)
    if ARCH[name] == "svm_rbf":
        return SVC(kernel="rbf", class_weight="balanced", probability=True,
                   random_state=seed)
    if ARCH[name] == "histgb":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(name)


def _git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=os.path.dirname(os.path.abspath(__file__))
                                       ).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="models/activity-v1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    W, fit_ctx = build_windows(meta, ds, list(REPS_USED), WIN_S, split="train",
                               return_ctx=True)
    print(f"{len(W)} train windows (test partition untouched)")

    # label sets per head
    labels = {h: np.array([w["labels"]["occ"] if h == "occ" else
                           w["count"] if h == "count" else
                           w["labels"][h] for w in W]) for h in HEADS}
    groups = np.array([w["tid"] for w in W])
    Xview = {v: np.stack([w["X_csi"] if v == "csi" else
                          w["X_radar"] if v == "radar" else w["X_fused"] for w in W])
             for v in VIEWS}

    bundle = dict(schema=BUNDLE_SCHEMA, created_utc=time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seed=args.seed,
        feature_spec=dict(reps=list(REPS_USED), window_s=WIN_S, hop_s=HOP_S, fs=FS,
                          dims={v: int(Xview[v].shape[1]) for v in VIEWS}),
        labels={h: sorted({v for v in labels[h] if v is not None}) for h in HEADS},
        heads={}, scalers={}, cv={}, pca_ctx=None, lof=None, lof_thr=None,
        centroids={})

    # Persist the EXACT PCA context that build_windows used to featurize the
    # training windows. A separate refit is unsafe: SVD sign/order changes
    # shift the pca feature block between training and inference.
    bundle["pca_ctx"] = dict(pca_mu=fit_ctx["pca_mu"], pca_v=fit_ctx["pca_v"])

    for view in VIEWS:
        X = Xview[view]
        sc = StandardScaler().fit(X)
        Xs = sc.transform(X)
        bundle["scalers"][view] = sc
        for head in HEADS:
            y = labels[head]
            sel = np.array([v is not None for v in y])
            if len(set(y[sel])) < 2:
                continue
            m = _make_head(head, args.seed).fit(Xs[sel], y[sel])
            r = cv_eval(X[sel], y[sel], groups[sel], ARCH[head], args.seed)
            bundle["heads"][f"{view}:{head}"] = m
            bundle["cv"][f"{view}:{head}"] = (r and dict(
                balanced_acc=r["balanced_acc"], balanced_acc_std=r["balanced_acc_std"],
                macro_f1=r["macro_f1"], n_windows=r["n_windows"], n_splits=r["n_splits"],
                arch=ARCH[head]))
        print(f"view {view} done", flush=True)

    # novelty gate + cls3 centroids on scaled fused features
    Xf = bundle["scalers"]["fused"].transform(Xview["fused"])
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xf)
    bundle["lof"] = lof
    bundle["lof_thr"] = float(np.quantile(-lof.score_samples(Xf), 0.95))
    for c in bundle["labels"]["cls3"]:
        bundle["centroids"][c] = Xf[labels["cls3"] == c].mean(axis=0)

    # provenance
    with open(args.dataset, "rb") as fh:
        dataset_sha = hashlib.sha256(fh.read()).hexdigest()
    metrics = {k: v for k, v in bundle["cv"].items()}
    provenance = dict(git=_git_hash(), dataset_sha256=dataset_sha,
                      dataset=os.path.basename(args.dataset),
                      training="classroom train split, grouped-by-trial CV only; "
                               "frozen test partition never loaded",
                      archived_test_eval="experiments/overnight-20261201/replay/"
                                         "replay-metrics-by-split.json")

    os.makedirs(args.out, exist_ok=True)
    bundle_path = os.path.join(args.out, "bundle.joblib")
    joblib.dump(bundle, bundle_path, compress=3)
    with open(bundle_path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    checkpoint = dict(schema="phantom-activity-checkpoint-v1", file="bundle.joblib",
                      sha256=sha, deployable=True, research_only=False,
                      bundle_schema=BUNDLE_SCHEMA, created_utc=bundle["created_utc"],
                      seed=args.seed, provenance=provenance, cv_metrics=metrics,
                      lof_thr=bundle["lof_thr"], labels=bundle["labels"],
                      feature_spec=bundle["feature_spec"],
                      elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(args.out, "checkpoint.json"), "w") as fh:
        json.dump(checkpoint, fh, indent=1)
    print(f"wrote {bundle_path} ({sha[:12]}...) + checkpoint.json in {checkpoint['elapsed_s']}s")


if __name__ == "__main__":
    main()
