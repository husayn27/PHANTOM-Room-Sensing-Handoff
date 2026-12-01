"""Phase 4/5: hierarchical heads + architecture comparison on the classroom train split.

Multimodal windows: CSI representation features (from Phase 3 winners, CLI-selectable)
+ radar1/radar2 stats + aux (accel/light) stats. All evaluation is GroupKFold-by-trial
on the frozen TRAIN split; the test partition is never loaded.

Heads:
  flat      - one multiclass classifier per task
  cascade   - occupancy gate -> movement state -> fine activity (hierarchical)
Architectures: logreg, rf, histgb, knn, svm_rbf, mlp (+ dummy majority baseline).
Also reports trial-level accuracy via window majority vote (deployment-style metric)
and the counting head (0/1/2 persons) for the P9 coupling.
"""
import argparse
import collections
import json
import os
import time

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from phantom_rep_study_classroom import (FS, REPS, _n_splits_grouped, iter_windows,
                                         trial_grid, trial_labels)

SCHEMA = "phantom-heads-classroom-v1"
ARCHS = dict(
    dummy=lambda s: DummyClassifier(strategy="most_frequent"),
    logreg=lambda s: LogisticRegression(max_iter=3000, class_weight="balanced",
                                        random_state=s),
    rf=lambda s: RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                        random_state=s, n_jobs=4),
    histgb=lambda s: HistGradientBoostingClassifier(random_state=s),
    knn=lambda s: KNeighborsClassifier(n_neighbors=7),
    svm_rbf=lambda s: SVC(kernel="rbf", class_weight="balanced", random_state=s),
    mlp=lambda s: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                                random_state=s, early_stopping=True),
)


def radar_feats(t, x, lo, hi):
    """Stats over radar rows with lo <= host_ns < hi. x cols: dist_m, mvE, stE,
    mvFlag, stFlag, presence."""
    m = (t >= lo) & (t < hi)
    if not m.any():
        return np.zeros(14)
    w = x[m]
    rate = max(1e-6, (t[m][-1] - t[m][0]) / 1e9)
    feats = [w[:, 0].mean(), w[:, 0].std(), w[:, 0].min(), w[:, 0].max(),
             w[:, 1].mean(), w[:, 1].std(), w[:, 1].max(),
             w[:, 2].mean(), w[:, 2].std(), w[:, 2].max(),
             w[:, 3].mean(), w[:, 4].mean(), w[:, 5].mean(), m.sum() / rate / 10.0]
    return np.array(feats, dtype=np.float32)


def aux_feats(t, x, lo, hi):
    """aux cols: ax, ay, az, light."""
    m = (t >= lo) & (t < hi)
    if not m.any():
        return np.zeros(6)
    w = x[m]
    mag = np.sqrt((w[:, :3] ** 2).sum(axis=1))
    return np.array([mag.mean(), mag.std(), mag.max(), w[:, 3].mean(), w[:, 3].std(),
                     w[:, 3].max()], dtype=np.float32)


def build_windows(meta, ds, rep_names, length_s=4.0, split="train", return_ctx=False):
    """-> list of dict(tid, label dict, X_csi, X_radar, X_aux, X_fused).

    pca/bgsub representations need fitted context: fit once on the full TRAIN
    window set (never test). Within-CV folds share this fit, which is mildly
    optimistic but identical for every architecture, so comparisons stay fair.
    With return_ctx=True, returns (windows, ctx) so callers (model packaging)
    can persist the EXACT context used at training time - refitting separately
    is not safe (SVD sign/order changes shift the pca feature block).
    """
    trials = [t for t in meta["trials"] if t["status"] == "done"
              and t.get("split") == split and t["verdict"] in ("valid", "questionable")]
    staged = []
    for t in trials:
        tid = t["trial_id"]
        z = ds[f"{tid}__csi_z"]; tt = ds[f"{tid}__csi_t"]
        if len(tt) < 8:
            continue
        g, gz, mask = trial_grid(z, tt)
        if g is None:
            continue
        for _tr, t0, zw in iter_windows(t, g, gz, mask, length_s):
            staged.append((t, tid, int(t0), zw))

    ctx = {}
    if "pca" in rep_names:
        A = np.concatenate([np.abs(zw) for *_x, zw in staged])
        mu = A.mean(axis=0)
        _u, _s, vt = np.linalg.svd((A - mu)[::max(1, len(A) // 6000)], full_matrices=False)
        ctx["pca_mu"] = mu
        ctx["pca_v"] = vt[:8]
    if "bgsub" in rep_names:
        empty = [np.abs(zw) for (t, _tid, _t0, zw) in staged if t["occupant_count"] == 0]
        src = empty if empty else [np.abs(zw) for *_x, zw in staged]
        ctx["bg"] = np.concatenate(src).mean(axis=0)

    out = []
    for t, tid, t0, zw in staged:
        r1t, r1x = ds[f"{tid}__radar1_t"], ds[f"{tid}__radar1_x"]
        r2t, r2x = ds[f"{tid}__radar2_t"], ds[f"{tid}__radar2_x"]
        at, ax = ds[f"{tid}__aux_t"], ds[f"{tid}__aux_x"]
        lo = t0; hi = int(t0 + length_s * 1e9)
        csi = np.concatenate([REPS[n](zw, ctx) for n in rep_names])
        r1 = radar_feats(r1t, r1x, lo, hi)
        r2 = radar_feats(r2t, r2x, lo, hi)
        au = aux_feats(at, ax, lo, hi)
        rad = np.concatenate([r1, r2])
        out.append(dict(tid=tid, labels=trial_labels(t), X_csi=csi, X_radar=rad,
                        X_aux=au, X_fused=np.concatenate([csi, rad, au]),
                        count=str(t["occupant_count"])))
    if return_ctx:
        return out, ctx
    return out


def cv_eval(X, y, groups, arch, seed):
    classes = sorted(set(y))
    n_splits = _n_splits_grouped(y, groups)
    if n_splits < 2 or len(classes) < 2:
        return None
    enc = {c: i for i, c in enumerate(classes)}
    yi = np.array([enc[c] for c in y])
    gkf = GroupKFold(n_splits=n_splits)
    accs, f1s = [], []
    conf = np.zeros((len(classes), len(classes)), int)
    for tr, te in gkf.split(X, yi, groups):
        model = make_pipeline(StandardScaler(), ARCHS[arch](seed))
        if len(set(yi[tr])) < 2:
            pr = np.repeat(yi[tr][0], len(te))
        else:
            model.fit(X[tr], yi[tr])
            pr = model.predict(X[te])
        accs.append(balanced_accuracy_score(yi[te], pr))
        f1s.append(f1_score(yi[te], pr, average="macro", zero_division=0))
        for t, p in zip(yi[te], pr):
            conf[t, p] += 1
    return dict(arch=arch, classes=classes, n_windows=len(y), n_splits=n_splits,
                balanced_acc=round(float(np.mean(accs)), 4),
                balanced_acc_std=round(float(np.std(accs)), 4),
                macro_f1=round(float(np.mean(f1s)), 4), confusion=conf.tolist())


def trial_vote_eval(X, y, groups, arch, seed):
    """Deployment-style: predict every window, majority-vote per trial."""
    n_splits = _n_splits_grouped(y, groups)
    if n_splits < 2:
        return None
    enc = {c: i for i, c in enumerate(sorted(set(y)))}
    yi = np.array([enc[c] for c in y])
    gkf = GroupKFold(n_splits=n_splits)
    trial_correct, trial_total = 0, 0
    for tr, te in gkf.split(X, yi, groups):
        model = make_pipeline(StandardScaler(), ARCHS[arch](seed))
        if len(set(yi[tr])) < 2:
            continue
        model.fit(X[tr], yi[tr])
        pr = model.predict(X[te])
        per_trial = collections.defaultdict(list)
        truth = {}
        for i, p in zip(te, pr):
            per_trial[groups[i]].append(p)
            truth[groups[i]] = yi[i]
        for tid, votes in per_trial.items():
            maj = collections.Counter(votes).most_common(1)[0][0]
            trial_correct += int(maj == truth[tid])
            trial_total += 1
    return round(trial_correct / max(1, trial_total), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--reps", default="raw_amp",
                    help="comma-separated Phase-3 representation names")
    ap.add_argument("--length", type=float, default=4.0)
    ap.add_argument("--archs", default="dummy,logreg,rf,histgb,knn,svm_rbf,mlp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    rep_names = [r.strip() for r in args.reps.split(",") if r.strip()]
    for r in rep_names:
        assert r in REPS, f"unknown rep {r}"
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    W = build_windows(meta, ds, rep_names, args.length, split="train")
    print(f"{len(W)} windows from {len({w['tid'] for w in W})} train trials "
          f"(reps={rep_names}, {args.length}s)")

    views = ("X_csi", "X_radar", "X_fused")
    report = dict(schema=SCHEMA, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                  time.gmtime()), reps=rep_names, length_s=args.length, seed=args.seed,
                  n_windows=len(W),
                  note="train-split GroupKFold-by-trial only; test frozen")

    # ---------------- flat architecture comparison, per task/view
    flat = {}
    for task in ("occ", "cls3", "movement", "activity"):
        sel = [w for w in W if w["labels"][task] is not None]
        if len({w["labels"][task] for w in sel}) < 2:
            flat[task] = "skipped"
            continue
        y = np.array([w["labels"][task] for w in sel])
        g = np.array([w["tid"] for w in sel])
        for view in views:
            X = np.stack([w[view] for w in sel])
            for arch in archs:
                r = cv_eval(X, y, g, arch, args.seed)
                if r is None:
                    continue
                r["trial_acc"] = (trial_vote_eval(X, y, g, arch, args.seed)
                                  if arch not in ("dummy",) else None)
                flat.setdefault(task, {}).setdefault(view, {})[arch] = r
        print(f"flat {task} done", flush=True)
    report["flat"] = flat

    # ---------------- counting head (P9 coupling)
    cnt = {}
    y = np.array([w["count"] for w in W])
    g = np.array([w["tid"] for w in W])
    for view in views:
        X = np.stack([w[view] for w in W])
        for arch in ("logreg", "rf", "histgb"):
            r = cv_eval(X, y, g, arch, args.seed)
            if r:
                cnt.setdefault(view, {})[arch] = r
    report["counting"] = cnt
    print("counting done", flush=True)

    # ---------------- cascade (hierarchical) on fused view
    def train_stage(sel, key, arch):
        y = np.array([w["labels"][key] for w in sel])
        X = np.stack([w["X_fused"] for w in sel])
        model = make_pipeline(StandardScaler(), ARCHS[arch](args.seed))
        model.fit(X, y)
        return model

    casc = {}
    for arch in ("logreg", "rf"):
        n_splits = _n_splits_grouped(np.array([w["labels"]["occ"] for w in W]),
                                     np.array([w["tid"] for w in W]))
        gkf = GroupKFold(n_splits=n_splits)
        yocc = np.array([w["labels"]["occ"] for w in W])
        gtid = np.array([w["tid"] for w in W])
        leaf_correct, tot, stage_rows = 0, 0, []
        for tr, te in gkf.split(np.zeros(len(W)), yocc, gtid):
            trW = [W[i] for i in tr]; teW = [W[i] for i in te]
            occ_model = train_stage(trW, "occ", arch)
            # fit the movement stage ONCE per fold on occupied train windows
            sel = [s for s in trW if s["labels"]["movement"] is not None
                   and s["labels"]["occ"] == "OCCUPIED"]
            mvm = train_stage(sel, "movement", arch) if sel else None
            Xte = np.stack([w["X_fused"] for w in teW])
            p_occ = occ_model.predict(Xte)
            for w, po in zip(teW, p_occ):
                if w["labels"]["movement"] is None:
                    continue
                leaf_ok = (po == w["labels"]["occ"])
                if po != "EMPTY" and mvm is not None:
                    pm = mvm.predict(np.stack([w["X_fused"]]))
                    leaf_ok = leaf_ok and (pm[0] == w["labels"]["movement"])
                leaf_correct += int(leaf_ok)
                tot += 1
        casc[arch] = dict(end_to_end_occ_movement_acc=round(leaf_correct / max(1, tot), 4),
                          n_windows=tot)
    report["cascade"] = casc
    report["elapsed_s"] = round(time.time() - t_start, 1)

    with open(os.path.join(args.out, "heads-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}/heads-report.json in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
