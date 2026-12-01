"""Phase 3: CSI representation study on the frozen classroom dataset (train split only).

Discipline:
- Test partition is NEVER touched: all model development runs on manifest train
  trials with GroupKFold by trial_id (no window leaks across trials).
- Fold-dependent representations (pca_proj, bgsub) are REFIT inside each fold
  on that fold's train windows. Global preprocessing fits nothing on test.
- 20 Hz native vs 5 Hz decimate comparison on the leading representations.
- Window-length sweep on the reference representation only (bounded compute).
"""
import argparse
import collections
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SCHEMA = "phantom-rep-study-classroom-v1"
FS = 20.0
MOTION_BAND = (0.25, 2.0)
STAT = {"sitting", "standing"}
WALK = {"walking", "fast_walking"}
SUBTLE = {"typing", "hand_raising", "phone_call"}
MODERATE = {"walking", "bending", "squatting", "sit_to_stand", "stand_to_sit",
            "hand_waving", "entering", "exiting"}
RAPID = {"fast_walking"}
WINDOW_SWEEP = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0)


# ------------------------------------------------------------- labels
def trial_labels(t):
    """-> dict(occ, cls3, movement, activity) or None-able entries."""
    occ = "EMPTY" if t["occupant_count"] == 0 else "OCCUPIED"
    acts = [a for a in (t.get("participants") or {}).values() if a]
    tp = t.get("two_person_activity")
    cls3 = None
    if t["occupant_count"] == 0:
        cls3 = "EMPTY"
    elif tp:
        cls3 = "STATIONARY" if tp in ("both_sitting", "both_standing", "both_stationary") else None
    elif acts and all(a in STAT for a in acts):
        cls3 = "STATIONARY"
    elif acts and all(a in WALK for a in acts):
        cls3 = "WALKING"
    movement = None
    if t["occupant_count"] == 0:
        movement = "stationary"
    elif acts and not tp:
        if all(a in STAT for a in acts):
            movement = "stationary"
        elif all(a in SUBTLE for a in acts):
            movement = "subtle"
        elif all(a in MODERATE for a in acts):
            movement = "moderate"
        elif all(a in RAPID for a in acts):
            movement = "rapid"
    elif tp:
        if tp in ("both_sitting", "both_standing", "both_stationary"):
            movement = "stationary"
        elif tp in ("both_walking", "both_moving", "crossing_paths",
                    "same_direction", "opposite_directions"):
            movement = "moderate"
    activity = None
    if t["occupant_count"] == 1 and len(acts) == 1 and not tp:
        activity = acts[0]
    return dict(occ=occ, cls3=cls3, movement=movement, activity=activity)


# ------------------------------------------------------------- windowing
def trial_grid(z, t):
    """Uniform 20 Hz grid; complex interp of I/Q; NaN where gaps > 0.5 s."""
    if len(t) < 8:
        return None, None, None
    span = (t[-1] - t[0]) / 1e9
    n = int(span * FS)
    if n < 8:
        return None, None, None
    grid = t[0] + np.arange(n) * (1e9 / FS)
    zr = np.stack([np.interp(grid, t, z.real[:, j]) for j in range(z.shape[1])], axis=1)
    zi = np.stack([np.interp(grid, t, z.imag[:, j]) for j in range(z.shape[1])], axis=1)
    mask = np.ones(n, bool)
    gaps = np.where(np.diff(t) > 0.5e9)[0]
    for g in gaps:
        a = int((t[g] - t[0]) / 1e9 * FS)
        b = int((t[g + 1] - t[0]) / 1e9 * FS)
        mask[max(0, a - 1):min(n, b + 1)] = False
    return grid, (zr + 1j * zi).astype(np.complex64), mask


def iter_windows(trial, grid, z, mask, length_s, hop_frac=0.5):
    w = int(length_s * FS)
    hop = max(1, int(w * hop_frac))
    n = len(grid)
    for s in range(0, n - w + 1, hop):
        m = mask[s:s + w]
        if m.mean() < 0.9:
            continue
        yield trial, grid[s], z[s:s + w]


# ------------------------------------------------------------- featurizers
def _amp(z):
    return np.abs(z)


def _stats(x):
    """per-column mean+std flattened."""
    return np.concatenate([np.nanmean(x, axis=0), np.nanstd(x, axis=0)])


def rep_raw_amp(z, ctx):
    return _stats(_amp(z))


def rep_norm_amp(z, ctx):
    a = _amp(z)
    n = a / np.maximum(a.sum(axis=1, keepdims=True), 1e-9)
    return _stats(n)


def rep_db(z, ctx):
    return _stats(20 * np.log10(np.maximum(_amp(z), 1.0)))


def rep_common_mode(z, ctx):
    a = _amp(z)
    return _stats(a - a.mean(axis=1, keepdims=True))


def rep_bgsub(z, ctx):
    return _stats(_amp(z) - ctx["bg"])


def rep_iq(z, ctx):
    return np.concatenate([_stats(z.real), _stats(z.imag)])


def _phase(z):
    return np.unwrap(np.angle(z), axis=0)


def rep_phase_san(z, ctx):
    ph = _phase(z)
    t = np.arange(len(ph))[:, None]
    coef = np.polyfit(np.arange(len(ph)), ph, 1)
    detr = ph - (t * coef[0] + coef[1])
    return _stats(detr)


def rep_phase_diff_adj(z, ctx):
    ph = _phase(z)
    return _stats(np.diff(ph, axis=1))


def rep_phase_ref(z, ctx):
    ph = _phase(z)
    ref = ph[:, [28]].copy()  # carrier +1 (index of k=+1 in CARRIERS order)
    return _stats(ph - ref)


def rep_corr_eig(z, ctx):
    a = _amp(z)
    a = a - a.mean(axis=0, keepdims=True)
    c = np.corrcoef(a.T)
    c = np.nan_to_num(c, nan=0.0)
    w = np.linalg.eigvalsh(c)[::-1][:8]
    off = c[~np.eye(len(c), dtype=bool)].mean()
    return np.concatenate([w, [off]])


def rep_pca(z, ctx):
    a = _amp(z) - ctx["pca_mu"]
    proj = a @ ctx["pca_v"].T
    return np.concatenate([proj.mean(axis=0), proj.std(axis=0)])


def _bandpowers(x, fs):
    """Welch-lite: rfft band powers on demeaned series."""
    x = x - x.mean()
    sp = np.abs(np.fft.rfft(x)) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / fs)
    bands = [(0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0)]
    tot = sp.sum() + 1e-12
    return np.array([sp[(fr >= lo) & (fr < hi)].sum() / tot for lo, hi in bands])


def rep_stft(z, ctx):
    a = _amp(z).mean(axis=1)
    bp = _bandpowers(a, FS)
    per_sub = np.stack([_bandpowers(_amp(z)[:, j], FS) for j in range(z.shape[1])])
    return np.concatenate([bp, per_sub.mean(axis=0), per_sub.max(axis=0)])


def rep_autocorr(z, ctx):
    a = _amp(z).mean(axis=1)
    a = a - a.mean()
    n = len(a)
    ac = np.correlate(a, a, "full")[n - 1:] / (np.arange(n, 0, -1) * a.var() + 1e-12)
    lags = [1, 2, 5, 10, 20]
    per_sub = []
    for j in range(z.shape[1]):
        x = _amp(z)[:, j] - _amp(z)[:, j].mean()
        acj = np.correlate(x, x, "full")[len(x) - 1:] / (np.arange(len(x), 0, -1) * x.var() + 1e-12)
        per_sub.append([acj[l] if l < len(acj) else 0.0 for l in lags])
    return np.array([ac[l] if l < len(ac) else 0.0 for l in lags] + list(np.mean(per_sub, axis=0)))


def rep_periodicity(z, ctx):
    a = _amp(z).mean(axis=1)
    x = a - a.mean()
    sp = np.abs(np.fft.rfft(x)) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / FS)
    band = (fr >= MOTION_BAND[0]) & (fr <= MOTION_BAND[1])
    if not band.any() or sp[band].sum() <= 0:
        return np.zeros(6)
    peak_i = np.argmax(sp[band])
    peak_f = fr[band][peak_i]
    ratio = sp[band][peak_i] / (sp.sum() + 1e-12)
    p = sp / sp.sum()
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    per_sub_peak = 0.0
    for j in range(z.shape[1]):
        xj = _amp(z)[:, j] - _amp(z)[:, j].mean()
        spj = np.abs(np.fft.rfft(xj)) ** 2
        if spj.sum() > 0:
            per_sub_peak = max(per_sub_peak, spj[band].max() / spj.sum())
    return np.array([peak_f, ratio, ent, sp[band].sum() / sp.sum(), per_sub_peak, len(x) / FS])


def rep_temporal_var(z, ctx):
    db = 20 * np.log10(np.maximum(_amp(z), 1.0))
    return np.concatenate([db.var(axis=0), np.diff(db, axis=0).var(axis=0)])


def _haar_levels(x):
    levels = []
    cur = x.astype(float)
    n = len(cur)
    while n >= 2 and len(levels) < 8:
        h = n // 2
        avg = (cur[:2 * h:2] + cur[1:2 * h:2]) / 2
        dif = (cur[:2 * h:2] - cur[1:2 * h:2]) / 2
        levels.append(dif)
        cur = avg
        n = h
    return levels


def rep_wavelet(z, ctx):
    a = _amp(z).mean(axis=1)
    levels = _haar_levels(a)
    tot = sum((np.abs(d) ** 2).sum() for d in levels) + 1e-12
    feats = [float((np.abs(d) ** 2).sum() / tot) for d in levels[:6]]
    return np.array(feats + [0.0] * (6 - len(feats)))


def rep_rssi(z, ctx):
    return ctx["rssi_feat"]


REPS = dict(raw_amp=rep_raw_amp, norm_amp=rep_norm_amp, db=rep_db,
            common_mode=rep_common_mode, bgsub=rep_bgsub, iq_raw=rep_iq,
            phase_san=rep_phase_san, phase_diff_adj=rep_phase_diff_adj,
            phase_ref=rep_phase_ref, corr_eig=rep_corr_eig, pca=rep_pca,
            stft=rep_stft, autocorr=rep_autocorr, periodicity=rep_periodicity,
            temporal_var=rep_temporal_var, wavelet=rep_wavelet, rssi=rep_rssi)


# ------------------------------------------------------------- CV runner
def _n_splits_grouped(y, groups):
    """Splits limited by the smallest per-class GROUP count (not window count)."""
    grp_class = {}
    for g, c in zip(groups, y):
        grp_class.setdefault(c, set()).add(g)
    return min(5, min(len(s) for s in grp_class.values()))


def run_cv(X, y, groups, seed=42):
    """GroupKFold CV; returns metrics dict. Fold-dependent reps handled outside."""
    classes = sorted(set(y))
    n_splits = _n_splits_grouped(y, groups)
    if n_splits < 2 or len(classes) < 2:
        return None
    gkf = GroupKFold(n_splits=n_splits)
    accs, f1s, aucs = [], [], []
    fr, fv = [], []
    conf = np.zeros((len(classes), len(classes)), int)
    for tr, te in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                    random_state=seed, n_jobs=4)
        if len(set(y[tr])) < 2:
            pr = np.repeat(y[tr][0], len(te))
            prob = None
        else:
            rf.fit(sc.transform(X[tr]), y[tr])
            pr = rf.predict(sc.transform(X[te]))
            prob = rf.predict_proba(sc.transform(X[te]))[:, 1] if len(classes) == 2 else None
        accs.append(balanced_accuracy_score(y[te], pr))
        f1s.append(f1_score(y[te], pr, average="macro", zero_division=0))
        for t, p in zip(y[te], pr):
            conf[classes.index(t), classes.index(p)] += 1
        if len(classes) == 2 and prob is not None and len(set(y[te])) == 2:
            aucs.append(roc_auc_score((np.array(y[te]) == classes[1]).astype(int), prob))
            pos = np.array(y[te]) == classes[1]
            fv.append(float((pr[pos] != classes[1]).mean()) if pos.any() else np.nan)
            fr.append(float((pr[~pos] == classes[1]).mean()) if (~pos).any() else np.nan)
    out = dict(classes=classes, n_windows=len(y), n_splits=n_splits,
               balanced_acc=round(float(np.mean(accs)), 4),
               balanced_acc_std=round(float(np.std(accs)), 4),
               macro_f1=round(float(np.mean(f1s)), 4),
               confusion=conf.tolist())
    if aucs:
        out["auroc"] = round(float(np.nanmean(aucs)), 4)
        out["false_vacant_rate"] = round(float(np.nanmean(fv)), 4)
        out["false_occupied_rate"] = round(float(np.nanmean(fr)), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    meta = json.load(open(args.meta))
    ds = np.load(args.dataset)
    trials = [t for t in meta["trials"] if t["status"] == "done"
              and t.get("split") == "train" and t["verdict"] in ("valid", "questionable")]
    print(f"train trials: {len(trials)} (test partition untouched)")

    # ---- per-trial grids (20 Hz and 5 Hz decimate)
    grids = {}
    for t in trials:
        tid = t["trial_id"]
        z = ds[f"{tid}__csi_z"]; tt = ds[f"{tid}__csi_t"]
        if len(tt) < 8:
            continue
        g, gz, m = trial_grid(z, tt)
        if g is None:
            continue
        rssi = ds[f"{tid}__csi_rssi"]
        grids[tid] = dict(grid=g, z=gz, mask=m, rssi=rssi, trial=t)

    def windows_for(length_s, rate_hz):
        step = max(1, int(round(FS / rate_hz)))
        for tid, G in grids.items():
            for trial, _t0, zw in iter_windows(G["trial"], G["grid"], G["z"], G["mask"], length_s):
                yield tid, zw[::step]

    def build_task(length_s, rate_hz, task):
        """-> (ZW list, labels array, groups array) for one task."""
        ZW, labels, groups = [], [], []
        for tid, zw in windows_for(length_s, rate_hz):
            trial = grids[tid]["trial"]
            lab = trial_labels(trial)[task]
            if lab is None:
                continue
            ZW.append(zw)
            labels.append(lab)
            groups.append(tid)
        return ZW, np.array(labels), np.array(groups)

    report = dict(schema=SCHEMA, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  dataset=args.dataset, seed=args.seed, fs_native=FS,
                  note="train-split GroupKFold(trial) only; test frozen")

    # ---------------- window sweep (raw_amp, RF) on occ + cls3
    sweep = {}
    for task in ("occ", "cls3"):
        per_len = {}
        for L in WINDOW_SWEEP:
            ZW, y, g = build_task(L, FS, task)
            if len(set(y)) < 2:
                continue
            X = np.stack([rep_raw_amp(zw, {}) for zw in ZW])
            r = run_cv(X, y, g, args.seed)
            if r:
                per_len[str(L)] = r
        sweep[task] = per_len
    report["window_sweep_raw_amp"] = sweep
    print("window sweep done", {k: {l: v["balanced_acc"] for l, v in p.items()} for k, p in sweep.items()})

    # ---------------- representation comparison at 4 s native
    L0 = 4.0
    rep_results = {}
    for task in ("occ", "cls3", "movement", "activity"):
        ZW, labels, groups = build_task(L0, FS, task)
        if task == "activity":
            # keep only classes with >=3 trial groups so grouped CV is viable
            grp = collections.defaultdict(set)
            for l, g in zip(labels, groups):
                grp[l].add(g)
            keep = {l for l, gs in grp.items() if len(gs) >= 3}
            drop = sorted(set(labels) - keep)
            m = np.array([l in keep for l in labels])
            ZW = [z for z, k in zip(ZW, m) if k]
            labels = labels[m]; groups = groups[m]
            print(f"activity classes kept: {sorted(keep)}; dropped (<3 groups): {drop}")
        if len(set(labels)) < 2:
            rep_results[task] = "skipped: <2 classes after mapping"
            continue
        per_rep = {}
        for name, fn in REPS.items():
            t0 = time.time()
            if name in ("pca", "bgsub"):
                r = run_cv_refit(ZW, labels, groups, name, task, trials, args.seed)
            elif name == "rssi":
                feats = []
                for tid in dict.fromkeys(groups):
                    r_arr = grids[tid]["rssi"]
                    feats.append((tid, np.array([r_arr.mean(), r_arr.std(),
                                                 np.polyfit(np.arange(len(r_arr)), r_arr, 1)[0]])))
                per_trial = dict(feats)
                X = np.stack([per_trial[g] for g in groups])
                r = run_cv(X, labels, groups, args.seed)
            else:
                X = np.stack([fn(zw, {}) for zw in ZW])
                r = run_cv(X, labels, groups, args.seed)
            if r:
                r["compute_s"] = round(time.time() - t0, 1)
                per_rep[name] = r
        rep_results[task] = per_rep
        best = max(per_rep.items(), key=lambda kv: kv[1]["balanced_acc"]) if per_rep else None
        print(f"task {task}: best rep {best[0] if best else None} "
              f"acc {best[1]['balanced_acc'] if best else '-'}", flush=True)

    report["representation_comparison_4s"] = rep_results

    # ---------------- 20 Hz vs 5 Hz on the top-3 reps of cls3 + occ
    rate_cmp = {}
    for task in ("occ", "cls3"):
        per_rep = rep_results.get(task) or {}
        top = sorted(per_rep.items(), key=lambda kv: -kv[1]["balanced_acc"])[:3]
        for name, _ in top:
            if name == "rssi":
                continue  # trial-level stat, rate-independent by construction
            ZW, labels, groups = build_task(L0, 5.0, task)
            if name in ("pca", "bgsub"):
                r = run_cv_refit(ZW, labels, groups, name, task, trials, args.seed)
            else:
                X = np.stack([REPS[name](zw, {}) for zw in ZW])
                r = run_cv(X, labels, groups, args.seed)
            if r:
                rate_cmp.setdefault(task, {})[name] = {"5hz": r, "20hz": per_rep[name]}
    report["rate_comparison"] = rate_cmp
    report["elapsed_s"] = round(time.time() - t_start, 1)

    with open(os.path.join(args.out, "rep-study-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}/rep-study-report.json in {report['elapsed_s']}s")


def run_cv_refit(ZW, y, groups, rep_name, task, trials, seed):
    """CV with per-fold refit of PCA / background on train windows only."""
    classes = sorted(set(y))
    n_splits = _n_splits_grouped(y, groups)
    if n_splits < 2 or len(classes) < 2:
        return None
    gkf = GroupKFold(n_splits=n_splits)
    idx = np.arange(len(ZW))
    accs, f1s, aucs = [], [], []
    fr, fv = [], []
    conf = np.zeros((len(classes), len(classes)), int)
    amps = [np.abs(zw) for zw in ZW]
    for tr, te in gkf.split(idx, y, groups):
        if rep_name == "pca":
            mu = np.concatenate([amps[i] for i in tr]).mean(axis=0)
            X = np.concatenate([amps[i] for i in tr]) - mu
            _, _, vt = np.linalg.svd(X[::max(1, len(X) // 4000)], full_matrices=False)
            V = vt[:8]
            def fe(i):
                proj = (amps[i] - mu) @ V.T
                return np.concatenate([proj.mean(axis=0), proj.std(axis=0)])
        else:
            tr_trials = {groups[i] for i in tr}
            empty_idx = [i for i in tr if y[i] == "EMPTY"]
            src = empty_idx if empty_idx else list(tr)
            bg = np.concatenate([amps[i] for i in src]).mean(axis=0)
            def fe(i):
                d = amps[i] - bg
                return np.concatenate([d.mean(axis=0), d.std(axis=0)])
        Xtr = np.stack([fe(i) for i in tr]); Xte = np.stack([fe(i) for i in te])
        sc = StandardScaler().fit(Xtr)
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                    random_state=seed, n_jobs=4)
        if len(set(y[tr])) < 2:
            pr = np.repeat(y[tr][0], len(te))
            prob = None
        else:
            rf.fit(sc.transform(Xtr), y[tr])
            pr = rf.predict(sc.transform(Xte))
            prob = rf.predict_proba(sc.transform(Xte))[:, 1] if len(classes) == 2 else None
        accs.append(balanced_accuracy_score(y[te], pr))
        f1s.append(f1_score(y[te], pr, average="macro", zero_division=0))
        for t, p in zip(y[te], pr):
            conf[classes.index(t), classes.index(p)] += 1
        if len(classes) == 2 and prob is not None and len(set(y[te])) == 2:
            aucs.append(roc_auc_score((y[te] == classes[1]).astype(int), prob))
            pos = y[te] == classes[1]
            fv.append(float((pr[pos] != classes[1]).mean()) if pos.any() else np.nan)
            fr.append(float((pr[~pos] == classes[1]).mean()) if (~pos).any() else np.nan)
    out = dict(classes=classes, n_windows=len(y), n_splits=n_splits,
               balanced_acc=round(float(np.mean(accs)), 4),
               balanced_acc_std=round(float(np.std(accs)), 4),
               macro_f1=round(float(np.mean(f1s)), 4), confusion=conf.tolist(),
               refit="per-fold")
    if aucs:
        out["auroc"] = round(float(np.nanmean(aucs)), 4)
        out["false_vacant_rate"] = round(float(np.nanmean(fv)), 4)
        out["false_occupied_rate"] = round(float(np.nanmean(fr)), 4)
    return out


if __name__ == "__main__":
    main()
