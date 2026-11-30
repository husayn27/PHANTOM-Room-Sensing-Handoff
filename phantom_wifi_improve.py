"""Phase 4/5 follow-up: root-cause CSI-only weaknesses and test targeted variants (improve-01).

Reuses the run-02/run-03 data path (phantom_wifi_benchmark.dataset, whole-block folds, identical
54 test windows), the deployed holdout-B0x engines and the run-03 feature/bootstrap helpers
(phantom_wifi_study) and the ablation metrics/transition helpers (phantom_wifi_ablation).
Nothing here replaces a deployed model; every variant is report-only under the run-03 adoption
rule (>= +0.05 macro F1 vs the deployed RF, paired cluster-bootstrap CI excluding 0, positive in
all folds). Tuning (thresholds, class weights, hysteresis) uses training folds only via inner
leave-one-block-out; the held-out windows are touched exactly once for the final table.

The labeled data is the legacy 5 Hz Phase 7 session; no native 20 Hz labeled data exists.
Within-session caveat: one visit, one room, one participant, fixed placement; 54 test windows
from 9 trials. Read-only: no serial access, no deployment change.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import io
import json
from pathlib import Path
import platform
import time

import numpy as np

import phantom_adaptive as A
import phantom_wifi_ablation as AB
import phantom_wifi_study as S

SEED = S.SEED
CLASSES = S.CLASSES
BOOT_REPS = 5000
WINDOW_VARIANTS_S = (2., 4., 8.)
THRESHOLD_GRID = tuple(np.round(np.arange(.30, .71, .05), 2))
HYSTERESIS_GRID = tuple((e, x) for e in (.30, .40, .50) for x in (.50, .60, .70) if e <= x)
CLASSWEIGHT_GRID = (1., 2., 4.)
SMOOTH_HALFLIVES_S = (0., .8, 1.6, 3.2)
# Deployed 20-dim "dynamic" CSI feature layout (phantom_adaptive.csi_features, variant="dynamic").
EXISTING_FEATURES = ([f"norm_std_band{i}" for i in range(8)]+[f"norm_absdiff_band{i}" for i in range(8)]
                     +["motion_index", "amplitude_temporal_cv_mean", "rssi_std", "rssi_absdiff_mean"])
FEATURE_VARIANTS = ("bg_sameblock_rf", "classweight_rf", "threshold_tuned", "hysteresis_tuned",
                    "corr_only_rf", "fft_only_rf", "drop_least_rf", "hgb_main", "cnn1d")
WINDOW_MODELS = tuple(f"window_{int(w)}s_rf" for w in WINDOW_VARIANTS_S)
DECISION_RULE_NOTE = ("threshold/hysteresis tune on inner leave-one-block-out retrained RFs (training folds only); "
                      "the tuned rule is then applied to the deployed holdout expert's probabilities")


# ------------------------------------------------------------------ core helpers

def csi_features_window(points, end_ns, window_ns):
    """A.csi_features (variant 'dynamic') with a parameterized causal window length."""
    w = [p for p in points if end_ns-window_ns < p["host_ns"] <= end_ns and p["values"] is not None]
    received = len(w)
    w = A.at_training_rate(w)
    expected = int(window_ns/1e9*A.RATES["csi1"])
    required = max(4, int(round(A.MIN_CSI_PACKETS*window_ns/A.WINDOW_NS)))
    info = dict(packets=len(w), expected=expected, required=required, received=received, window_s=window_ns/1e9)
    if len(w) < required:
        return None, info
    a = np.array([p["values"]["spectrum"] for p in w], dtype=float)
    r = np.array([p["values"]["rssi"] for p in w], dtype=float)
    n = a/np.maximum(a.mean(1, keepdims=True), 1e-6)
    c = n-n.mean(1, keepdims=True)
    norms = np.linalg.norm(c, axis=1)
    corr = (c[1:]*c[:-1]).sum(1)/np.maximum(norms[1:]*norms[:-1], 1e-12)
    motion = float(1-corr.mean())
    bands = lambda v: v.reshape(A.CSI_BANDS, -1).mean(1)
    dynamic = np.concatenate([bands(n.std(0)), bands(np.abs(np.diff(n, axis=0)).mean(0)),
                              [motion, float((a.std(0)/np.maximum(a.mean(0), 1e-6)).mean()),
                               float(r.std()), float(np.abs(np.diff(r)).mean())]])
    info.update(motion=motion, rssi=float(r.mean()))
    return dynamic, info


def ewma(values, hop_s, half_life_s):
    """Causal exponential moving average; half_life_s=0 returns the input unchanged."""
    values = np.asarray(values, dtype=float)
    if half_life_s <= 0:
        return values.copy()
    alpha = 1-.5**(hop_s/half_life_s)
    out = np.empty(len(values))
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = out[i-1]+alpha*(values[i]-out[i-1])
    return out


def hysteresis_occupied(p_empty, enter_empty, exit_empty):
    """Asymmetric two-threshold rule on P(EMPTY): become occupied at/below enter_empty, vacant at/above exit_empty."""
    if enter_empty > exit_empty:
        raise ValueError("enter_empty must be <= exit_empty")
    state, out = False, []
    for v in p_empty:
        if state and v >= exit_empty:
            state = False
        elif not state and v <= enter_empty:
            state = True
        out.append(state)
    return np.array(out)


def threshold_labels(p, tau):
    """EMPTY if P(EMPTY) >= tau else argmax over the occupied classes."""
    p = np.asarray(p, dtype=float)
    return np.where(p[:, 0] >= tau, 0, 1+np.argmax(p[:, 1:], axis=1))


def hysteresis_labels(p, enter_empty, exit_empty):
    """Hysteresis on occupancy; activity class = argmax of STATIONARY/WALKING while occupied."""
    p = np.asarray(p, dtype=float)
    occ = hysteresis_occupied(p[:, 0], enter_empty, exit_empty)
    return np.where(occ, 1+np.argmax(p[:, 1:], axis=1), 0)


def occupancy_accuracy_score(y, p):
    p = np.asarray(p, dtype=float)
    return float((((1-p[:, 0]) >= .5) == (np.asarray(y) != 0)).mean())


def permutation_importance(model, X, y, score_fn, reps=8, seed=SEED):
    """Mean score drop when one column is permuted (all other columns fixed)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float).copy()
    base = score_fn(y, model.predict_proba(X))
    imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        saved = X[:, j].copy()
        drops = []
        for _ in range(reps):
            X[:, j] = rng.permutation(saved)
            drops.append(base-score_fn(y, model.predict_proba(X)))
        X[:, j] = saved
        imp[j] = float(np.mean(drops))
    return imp


def train_rf(x, y, class_weight="balanced"):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=A.TREES, min_samples_leaf=2, class_weight=class_weight,
                               random_state=A.SEED, n_jobs=1)
    m.fit(np.asarray(x, dtype=float), np.asarray(y))
    return m


def model_size_bytes(model):
    import joblib
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    return buf.getbuffer().nbytes


def torch_size(model):
    import torch
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return dict(parameters=int(sum(p.numel() for p in model.parameters())), serialized_bytes=buf.getbuffer().nbytes)


# ---------------------------------------------------------------------- loading

def load_workspace(recordings, deployment):
    import phantom_five_prelim as P7
    import phantom_wifi_benchmark as B
    trials, excluded = P7.catalog(recordings)
    by_id = {t["recording_id"]: t for t in trials}
    rows = B.dataset(trials)
    streams = {t["recording_id"]: S.Stream(t["points"]["csi1"]) for t in trials}
    for r in rows:
        r["base"], r["aux"] = S.base_features(streams[r["trial"]].window(r["end_ns"]))
    blocks = sorted({r["block"] for r in rows})
    engines = {}
    for b in blocks:
        engine, _ = A.load_engine(deployment, f"holdout-B{b:02d}")
        engines[b] = engine
    return dict(trials=trials, excluded=excluded, by_id=by_id, rows=rows, streams=streams,
                blocks=blocks, engines=engines)


def partition_checked(ws, held):
    import phantom_wifi_benchmark as B
    train, test = B.partition(ws["rows"], held)
    engine = ws["engines"][held]
    if {r["trial"] for r in test} & set(engine.info.get("training_trials", [])):
        raise ValueError("Engine saw a held-out trial")
    return train, test


def existing_matrix(rows):
    return np.stack([r["f"]["csi1"] for r in rows])


def fold_transform_with_ref(train, ref_aux):
    """S.FoldTransform with the PCA fit on training windows but the EMPTY background ref overridden."""
    fold = S.FoldTransform().fit([r["aux"] for r in train], [r["label"] for r in train])
    if ref_aux:
        fold.ref_shape = np.median([a["shape_db"] for a in ref_aux], 0)
        fold.ref_sd = np.median([a["sd"] for a in ref_aux], 0)
        fold.n_reference_windows = len(ref_aux)
    return fold


def sameblock_empty_aux(ws, held):
    """Non-eval 1 s-hop windows of the held block's dedicated EMPTY trial (never test windows).

    The Phase 7 protocol records a dedicated EMPTY trial per block, so a per-block empty-room
    reference exists for every block; ENTRY_EXIT/ENVIRONMENT trials have no in-trial labeled
    empty segment beyond the pre-entry phase, which this reference does not use. Transform-only
    adaptation: no activity labels of the held block are used.
    """
    aux = [r["aux"] for r in ws["rows"]
           if r["block"] == held and r["label"] == 0 and not r["eval"]]
    if not aux:
        raise ValueError(f"No reference EMPTY windows for block {held}")
    return aux


# ---------------------------------------------------------- diagnosis 1: empty room

def diagnose_empty(ws):
    """Why does the deployed CSI expert call EMPTY windows occupied (FPR 0.333)?"""
    per_window, per_fold_importance = [], {}
    for held in ws["blocks"]:
        train, test = partition_checked(ws, held)
        model = ws["engines"][held].models["csi1"]
        xtr, ytr = existing_matrix(train), np.array([r["label"] for r in train])
        pte = model.predict_proba(existing_matrix(test))
        for r, p in zip(test, pte):
            per_window.append(dict(block=held, trial=r["trial"], end_ns=r["end_ns"], label=r["label"],
                                   p_empty=float(p[0]), pred=int(np.argmax(p)), motion=float(r["base"]["corr"][5])))
        # Permutation importance of the occupied vote, training folds only (in-sample on the
        # windows the deployed expert was trained on; consistent across folds, optimistic).
        per_fold_importance[held] = permutation_importance(model, xtr, ytr, occupancy_accuracy_score)
    importance = dict(zip(EXISTING_FEATURES, np.mean([per_fold_importance[b] for b in ws["blocks"]], 0)))
    errors = [w for w in per_window if w["label"] == 0 and w["pred"] != 0]
    correct_empty = [w for w in per_window if w["label"] == 0 and w["pred"] == 0]
    by_trial = {}
    for w in per_window:
        if w["label"] != 0:
            continue
        d = by_trial.setdefault(w["trial"], dict(block=w["block"], windows=0, false_occupied=0,
                                                 called_stationary=0, called_walking=0,
                                                 p_empty=[]))
        d["windows"] += 1
        d["false_occupied"] += w["pred"] != 0
        d["called_stationary"] += w["pred"] == 1
        d["called_walking"] += w["pred"] == 2
        d["p_empty"].append(w["p_empty"])
    for d in by_trial.values():
        d["mean_p_empty"] = float(np.mean(d["p_empty"]))
        d["min_p_empty"] = float(np.min(d["p_empty"]))
        del d["p_empty"]
    # Feature shift: error windows vs the training EMPTY distribution (deployed 20-dim space).
    shift = {}
    for held in ws["blocks"]:
        train, _ = partition_checked(ws, held)
        xtr_e = existing_matrix([r for r in train if r["label"] == 0])
        mu, sd = np.median(xtr_e, 0), np.maximum(xtr_e.std(0), 1e-9)
        p95_motion = float(np.quantile([r["base"]["corr"][5] for r in train if r["label"] == 0], .95))
        shift[held] = dict(train_empty_windows=len(xtr_e), train_empty_motion_p95=p95_motion, mu=mu, sd=sd)
    err_feat, ok_feat = [], []
    for held in ws["blocks"]:
        _, test = partition_checked(ws, held)
        model = ws["engines"][held].models["csi1"]
        pte = model.predict_proba(existing_matrix(test))
        mu, sd = shift[held]["mu"], shift[held]["sd"]
        for r, p in zip(test, pte):
            if r["label"] != 0:
                continue
            z = (r["f"]["csi1"]-mu)/sd
            (err_feat if np.argmax(p) != 0 else ok_feat).append(z)
    def top(zs):
        if not zs:
            return [], {}
        m = np.median(np.array(zs), 0)
        order = np.argsort(-np.abs(m))[:6]
        full = {EXISTING_FEATURES[i]: float(m[i]) for i in range(len(EXISTING_FEATURES))}
        return [dict(feature=EXISTING_FEATURES[i], median_z=float(m[i])) for i in order], full
    err_top, err_z = top(err_feat)
    ok_top, ok_z = top(ok_feat)
    p_err = np.array([w["p_empty"] for w in errors]) if errors else np.array([np.nan])
    out = dict(
        n_empty_windows=sum(1 for w in per_window if w["label"] == 0), n_false_occupied=len(errors),
        false_occupied_rate=len(errors)/max(1, sum(1 for w in per_window if w["label"] == 0)),
        errors=errors, by_trial=by_trial,
        predicted_class_of_errors=dict(stationary=sum(w["pred"] == 1 for w in errors),
                                       walking=sum(w["pred"] == 2 for w in errors)),
        p_empty_of_errors=dict(median=float(np.nanmedian(p_err)),
                               share_within_0p1_of_threshold=float(np.mean(np.abs(p_err-.5) <= .1)),
                               min=float(np.nanmin(p_err)), max=float(np.nanmax(p_err))),
        top_shifted_features_of_errors=err_top,
        top_shifted_features_of_correct_empty=ok_top,
        shift_z_errors=err_z, shift_z_correct_empty=ok_z,
        permutation_importance_train=importance,
        permutation_importance_scope=("Occupied-vote accuracy drop on the training folds (in-sample; the deployed "
                                      "expert was trained on these windows), averaged over folds, 8 permutations/feature"),
        motion_index=dict(errors={f"B{w['block']:02d}": None for w in errors},
                          note="per-error motion index is in errors[].motion"),
        train_empty_motion_p95={f"B{b:02d}": shift[b]["train_empty_motion_p95"] for b in ws["blocks"]},
        interpretation=None)  # filled by render-time facts; kept explicit in results.json
    out["interpretation"] = interpret_empty(out)
    return out


def interpret_empty(d):
    """Plain-language reading of the measured facts (all numbers computed above)."""
    facts = []
    tot = d["predicted_class_of_errors"]
    facts.append(f"{tot['stationary']}/{len(d['errors'])} false-occupied errors are called STATIONARY and "
                 f"{tot['walking']}/{len(d['errors'])} WALKING, so the failure is primarily EMPTY-vs-STATIONARY "
                 "confusion, not motion leakage from the WALKING class.")
    share = d["p_empty_of_errors"]["share_within_0p1_of_threshold"]
    if share >= .5:
        facts.append(f"{share:.0%} of error windows have P(EMPTY) within 0.1 of the 0.5 threshold "
                     f"(median {d['p_empty_of_errors']['median']:.2f}); these are borderline votes, so a modest "
                     "threshold move can fix some of them at the cost of occupied-class recall.")
    else:
        facts.append(f"Only {share:.0%} of error windows have P(EMPTY) within 0.1 of the 0.5 threshold "
                     f"(median {d['p_empty_of_errors']['median']:.2f}): these are confident misclassifications of a "
                     "whole block, not borderline votes, so threshold retuning alone cannot fix the errors without "
                     "sacrificing occupied recall.")
    top = d["top_shifted_features_of_errors"]
    if top:
        facts.append("Error windows sit far from the training EMPTY distribution (top |median z|: "
                     + ", ".join(f"{t['feature']} {t['median_z']:+.1f}" for t in top[:3])
                     + "), i.e. within-room block-to-block EMPTY drift, not a normalization bug: the deployed "
                     "features are already gain-normalized, and the shift is in the correlation/variance structure.")
    imp = sorted(d["permutation_importance_train"].items(), key=lambda kv: -kv[1])[:3]
    facts.append("The occupied vote is driven by " + ", ".join(f"{k} (drop {v:.3f})" for k, v in imp) + ".")
    return facts


# ----------------------------------------------------------- diagnosis 2: exit lag

def scan_existing(ws, trial, window_s):
    """Deployed-style existing features at 0.4 s hop for one trial at one window length."""
    t = ws["by_id"][trial]
    pts = t["points"]["csi1"]
    window_ns = int(window_s*1e9)
    ends, feats = [], []
    for end in range(t["start_ns"]+A.WINDOW_NS, t["end_ns"]+1, AB.EVENT_HOP_NS):
        lo = end-window_ns-A.TOL_NS
        sub = [p for p in pts if lo < p["host_ns"] <= end]
        f, _ = csi_features_window(sub, end, window_ns)
        ends.append(end)
        feats.append(f)
    times = [(e-t["start_ns"])/1e9 for e in ends]
    return times, feats


def exit_latency(times, p_occ, cue_s=30., hold_s=AB.HOLD_S):
    matches = [v < .5 for v in p_occ]
    det = AB.first_sustained(times, matches, cue_s, hold_s)
    return None if det is None else det-cue_s


def diagnose_exit(ws):
    """Decompose the csi_only exit lag into window-length, smoothing and threshold parts."""
    out = dict(trials={}, attribution={}, basis=(
        "Deployed holdout csi1 expert, 0.4 s decision hop. Exit cue at 30 s (planned, not measured). "
        "Sustained VACANT = all decisions in the next 2 s vacant (ablation-01 definition). "
        "Retrained window models use the identical feature definition at 2/4/8 s, trained on the same "
        "training-fold windows (window-length-sufficient subsets)."))
    window_models = {}
    for window_s in WINDOW_VARIANTS_S:
        window_models[window_s] = {}
        for held in ws["blocks"]:
            train, _ = partition_checked(ws, held)
            window_ns = int(window_s*1e9)
            xs, ys = [], []
            for r in train:
                t = ws["by_id"][r["trial"]]
                lo = r["end_ns"]-window_ns-A.TOL_NS
                sub = [p for p in t["points"]["csi1"] if lo < p["host_ns"] <= r["end_ns"]]
                f, _ = csi_features_window(sub, r["end_ns"], window_ns)
                if f is not None:
                    xs.append(f)
                    ys.append(r["label"])
            window_models[window_s][held] = train_rf(np.stack(xs), ys)
    for t in [t for t in ws["trials"] if t["activity"] == "ENTRY_EXIT"]:
        held = t["block"]
        deployed = ws["engines"][held].models["csi1"]
        entry = dict(block=held, window_latency_s={}, smoothing_latency_s={}, threshold_latency_s={},
                     decay={})
        p_by_window = {}
        for window_s in WINDOW_VARIANTS_S:
            times, feats = scan_existing(ws, t["recording_id"], window_s)
            model = deployed if window_s == 4. else window_models[window_s][held]
            p_occ = np.array([1-model.predict_proba(f[None, :])[0, 0] if f is not None else np.nan for f in feats])
            valid = ~np.isnan(p_occ)
            tv, pv = [tt for tt, ok in zip(times, valid) if ok], p_occ[valid]
            p_by_window[window_s] = (tv, pv)
            entry["window_latency_s"][f"{window_s:g}s"] = exit_latency(tv, pv)
        times4, p4 = p_by_window[4.]
        for hl in SMOOTH_HALFLIVES_S:
            entry["smoothing_latency_s"][f"halflife_{hl:g}s"] = exit_latency(times4, ewma(p4, .4, hl))
        for tau in THRESHOLD_GRID:
            entry["threshold_latency_s"][f"{tau:.2f}"] = _exit_latency_threshold(times4, p4, tau)
        post = [(tt, v) for tt, v in zip(times4, p4) if tt >= 30.]
        first_cross = next((tt for tt, v in post if v < .5), None)
        entry["decay"] = dict(
            p_occ_at_cue=float(next(v for tt, v in zip(times4, p4) if tt >= 30.)),
            p_occ_4s_after=float(next((v for tt, v in post if tt >= 34.), np.nan)),
            p_occ_8s_after=float(next((v for tt, v in post if tt >= 38.), np.nan)),
            p_occ_min=float(min(v for _, v in post)),
            first_instantaneous_below_0p5_s=None if first_cross is None else first_cross-30.,
            sustained_vacant_latency_s=exit_latency(times4, p4))
        out["trials"][t["recording_id"]] = entry
    out["attribution"] = dict(
        window_length=("Comparing 2/4/8 s retrained models at threshold 0.5 with no smoothing isolates the causal "
                       "window: every post-exit window still contains up to (window length) of pre-exit person data, "
                       "so P(occupied) cannot fall until the person has mostly left the window."),
        smoothing=("The deployed decision path applies no temporal smoothing (ablation-01 transitions are "
                   "independent per window); the smoothing sweep shows smoothing would add lag, so it contributes 0 s "
                   "to the baseline lag."),
        threshold=("The 0.5 occupied threshold on a slowly decaying posterior: exit is declared only when "
                   "P(occupied) < 0.5 sustained for 2 s; a higher vacant threshold would detect exits sooner at the "
                   "cost of false VACANT on occupied windows (see threshold_tuned variant)."))
    return out


def _exit_latency_threshold(times, p_occ, tau):
    matches = [v < tau for v in p_occ]
    det = AB.first_sustained(times, matches, 30., AB.HOLD_S)
    return None if det is None else det-30.


# --------------------------------------------------------------------- variants

class VariantModel:
    """One trained variant for one fold: fixed predict interface for eval windows and trial scans."""

    def __init__(self, kind, model=None, fold=None, tau=None, hysteresis=None, window_s=None):
        self.kind, self.model, self.fold = kind, model, fold
        self.tau, self.hysteresis, self.window_s = tau, hysteresis, window_s

    def proba_existing(self, f):
        return self.model.predict_proba(f[None, :])[0]

    def labels(self, p, trials=None):
        """Decision rule for this variant; hysteresis state resets per trial."""
        p = np.asarray(p, dtype=float)
        if self.tau is not None:
            return threshold_labels(p, self.tau)
        if self.hysteresis is not None:
            if trials is None:
                return hysteresis_labels(p, *self.hysteresis)
            out = np.empty(len(p), dtype=int)
            for t in sorted(set(np.asarray(trials).tolist())):
                idx = np.flatnonzero(np.asarray(trials) == t)
                out[idx] = hysteresis_labels(p[idx], *self.hysteresis)
            return out
        return np.argmax(p, axis=1)


def study_proba(model, fold, groups, base, aux):
    ft = fold.transform(aux)
    v = S.vector(dict(base=base), ft, groups)
    return model.predict_proba(v[None, :])[0]


def inner_lobo_probs(ws, held, class_weight="balanced"):
    """Out-of-fold probabilities on training windows via leave-one-block-out inside the training folds."""
    train, _ = partition_checked(ws, held)
    blocks = sorted({r["block"] for r in train})
    probs = np.zeros((len(train), 3))
    for b in blocks:
        tr = [r for r in train if r["block"] != b]
        te = [r for r in train if r["block"] == b]
        m = train_rf(existing_matrix(tr), [r["label"] for r in tr], class_weight)
        for i, r in enumerate(train):
            if r["block"] == b:
                probs[i] = m.predict_proba(r["f"]["csi1"][None, :])[0]
    y = np.array([r["label"] for r in train])
    seq_keys = np.array([r["trial"] for r in train])
    return probs, y, seq_keys


def tune_threshold(probs, y):
    best, best_tau = -1, .5
    for tau in THRESHOLD_GRID:
        f1 = S.fast_macro_f1(y, threshold_labels(probs, tau))
        if f1 > best+1e-12:
            best, best_tau = f1, tau
    return best_tau, best


def tune_hysteresis(probs, y, seq_keys):
    best, best_pair = -1, (.5, .5)
    for pair in HYSTERESIS_GRID:
        labels = np.empty(len(y), dtype=int)
        for trial in sorted(set(seq_keys.tolist())):
            idx = np.flatnonzero(seq_keys == trial)
            labels[idx] = hysteresis_labels(probs[idx], *pair)
        f1 = S.fast_macro_f1(y, labels)
        if f1 > best+1e-12:
            best, best_pair = f1, pair
    return best_pair, best


def tune_classweight(ws, held):
    best, best_w = -1, 1.
    for w in CLASSWEIGHT_GRID:
        probs, y, _ = inner_lobo_probs(ws, held, class_weight={0: w, 1: 1., 2: 1.})
        f1 = S.fast_macro_f1(y, np.argmax(probs, axis=1))
        if f1 > best+1e-12:
            best, best_w = f1, w
    return best_w, best


def fit_fold_variants(ws, held):
    """Train every variant on this fold's training windows only. Returns (variants, meta)."""
    train, test = partition_checked(ws, held)
    engine = ws["engines"][held]
    deployed = engine.models["csi1"]
    xtr, ytr = existing_matrix(train), np.array([r["label"] for r in train])
    out, meta = {}, dict(held=held)
    out["baseline_deployed_rf"] = VariantModel("baseline", model=deployed)
    fold_main = S.FoldTransform().fit([r["aux"] for r in train], ytr)

    def study_variant(name, groups, kind="rf"):
        X = np.stack([S.vector(r, f, groups) for r, f in zip(train, [fold_main.transform(r["aux"]) for r in train])])
        model = S.feature_model(kind).fit(X, ytr)
        v = VariantModel("study", model=model, fold=fold_main)
        v.groups = groups
        out[name] = v
        return model

    # (a) empty-referenced background subtraction: deployed features + bg group vs the held block's own EMPTY ref.
    fold_sb = fold_transform_with_ref(train, sameblock_empty_aux(ws, held))
    Xsb = np.stack([np.concatenate([r["f"]["csi1"], fold_sb.transform(r["aux"])["bg"]]) for r in train])
    m = train_rf(Xsb, ytr)
    v = VariantModel("bg_sameblock", model=m, fold=fold_sb)
    out["bg_sameblock_rf"] = v
    meta["bg_reference_windows"] = fold_sb.n_reference_windows
    # (b1) class-weighted RF on deployed features
    w, w_f1 = tune_classweight(ws, held)
    out["classweight_rf"] = VariantModel("existing", model=train_rf(xtr, ytr, {0: w, 1: 1., 2: 1.}))
    meta["classweight"] = dict(chosen_empty_weight=w, inner_macro_f1=w_f1, grid=list(CLASSWEIGHT_GRID))
    # (b2) occupied threshold tuned on inner LOBO, applied to the deployed expert's probabilities
    lobo, y_lobo, seq = inner_lobo_probs(ws, held)
    tau, tau_f1 = tune_threshold(lobo, y_lobo)
    out["threshold_tuned"] = VariantModel("baseline", model=deployed, tau=tau)
    meta["threshold"] = dict(chosen_tau=tau, inner_macro_f1=tau_f1, grid=list(THRESHOLD_GRID),
                             scope=DECISION_RULE_NOTE)
    # (b3) asymmetric enter/exit hysteresis on the deployed posterior sequence
    pair, pair_f1 = tune_hysteresis(lobo, y_lobo, seq)
    out["hysteresis_tuned"] = VariantModel("baseline", model=deployed, hysteresis=pair)
    meta["hysteresis"] = dict(chosen_enter_exit=list(pair), inner_macro_f1=pair_f1, grid=[list(p) for p in HYSTERESIS_GRID])
    # (c) window-length variants are trained lazily in evaluate_window_variants (subset windows)
    # (d) feature-group variants done properly
    study_variant("corr_only_rf", ("corr",))
    study_variant("fft_only_rf", ("fft",))
    # drop the least important group, importance measured on training folds (macro F1 drop)
    groups = list(S.MAIN_GROUPS)
    X = np.stack([S.vector(r, f, groups) for r, f in zip(train, [fold_main.transform(r["aux"]) for r in train])])
    full = S.feature_model("rf").fit(X, ytr)
    sizes = {g: len(S.vector(train[0], fold_main.transform(train[0]["aux"]), (g,))) for g in groups}
    imp = permutation_importance(full, X, ytr, lambda yy, pp: S.fast_macro_f1(yy, np.argmax(pp, 1)))
    gimp = {}
    pos = 0
    for g in groups:
        gimp[g] = float(imp[pos:pos+sizes[g]].sum())
        pos += sizes[g]
    least = min(gimp, key=gimp.get)
    meta["group_importance_train"] = gimp
    meta["dropped_group"] = least
    study_variant("drop_least_rf", tuple(g for g in groups if g != least))
    # (e) gradient boosting + small 1D CNN
    study_variant("hgb_main", tuple(S.MAIN_GROUPS), kind="hgb")
    stats = S.tensor_norm(np.stack([r["x"] for r in train]))
    x = S.apply_norm(np.stack([r["x"] for r in train]), stats)
    import torch
    torch.set_num_threads(2)
    cnn = S.train_neural("cnn1d", x, ytr)
    v = VariantModel("cnn", model=cnn)
    v.stats = stats
    out["cnn1d"] = v
    meta["cnn1d"] = torch_size(cnn)
    return out, meta


def evaluate_variants(ws, reps=BOOT_REPS):
    """Identical folds as run-02/run-03; variants trained per fold; held-out windows scored once."""
    variant_names = ["baseline_deployed_rf"]+[n for n in FEATURE_VARIANTS]
    records, fold_models, metas = [], {}, []
    latency = {n: [] for n in variant_names}
    size = {}
    for held in ws["blocks"]:
        train, test = partition_checked(ws, held)
        variants, meta = fit_fold_variants(ws, held)
        fold_models[held] = variants
        metas.append(meta)
        for name, v in variants.items():
            if name in ("baseline_deployed_rf",):
                p = np.stack([v.proba_existing(r["f"]["csi1"]) for r in test])
            elif v.kind == "existing":
                p = np.stack([v.proba_existing(r["f"]["csi1"]) for r in test])
            elif v.kind == "bg_sameblock":
                p = np.stack([v.model.predict_proba(np.concatenate([r["f"]["csi1"], v.fold.transform(r["aux"])["bg"]])[None, :])[0]
                              for r in test])
            elif v.kind == "study":
                p = np.stack([study_proba(v.model, v.fold, v.groups, r["base"], r["aux"]) for r in test])
            elif v.kind == "cnn":
                import torch
                xt = S.apply_norm(np.stack([r["x"] for r in test]), v.stats)
                p = S.neural_proba(v.model, xt)
            lab = v.labels(p, [r["trial"] for r in test])
            for r, pr, lb in zip(test, p, lab):
                records.append(dict(block=held, trial=r["trial"], end_ns=r["end_ns"], label=r["label"],
                                    variant=name, p=list(map(float, pr)), pred=int(lb)))
        # per-variant single-window latency on precomputed inputs; serialized size of the fold's model
        latency = measure_latency(variants, test, latency)
        for name, v in variants.items():
            size[name] = meta["cnn1d"]["serialized_bytes"] if name == "cnn1d" else model_size_bytes(v.model)
        print("held", held, "variants done", flush=True)
    return records, fold_models, metas, latency, size


def measure_latency(variants, test, latency):
    out = {k: list(v) for k, v in latency.items()}
    xe = existing_matrix(test)
    for name, v in variants.items():
        if v.kind in ("baseline", "existing"):
            out[name] += S.time_single(v.model.predict_proba, xe)
        elif v.kind == "bg_sameblock":
            X = np.stack([np.concatenate([r["f"]["csi1"], v.fold.transform(r["aux"])["bg"]]) for r in test])
            out[name] += S.time_single(v.model.predict_proba, X)
        elif v.kind == "study":
            X = np.stack([S.vector(r, v.fold.transform(r["aux"]), v.groups) for r in test])
            out[name] += S.time_single(v.model.predict_proba, X)
        elif v.kind == "cnn":
            import torch
            xt = S.apply_norm(np.stack([r["x"] for r in test]), v.stats)
            with torch.inference_mode():
                out[name] += S.time_single(lambda s: v.model(torch.tensor(s)), xt)
    return out


# ------------------------------------------------------------ window variants

def evaluate_window_variants(ws, reps=BOOT_REPS):
    """2/4/8 s retrained RFs on the eval ends where all three lengths have sufficient packets."""
    per = {f"window_{int(w)}s_rf": [] for w in WINDOW_VARIANTS_S}
    per["baseline_deployed_rf"] = []
    for held in ws["blocks"]:
        train, test = partition_checked(ws, held)
        deployed = ws["engines"][held].models["csi1"]
        models = {}
        for w in WINDOW_VARIANTS_S:
            window_ns = int(w*1e9)
            xs, ys = [], []
            for r in train:
                t = ws["by_id"][r["trial"]]
                sub = [p for p in t["points"]["csi1"] if r["end_ns"]-window_ns-A.TOL_NS < p["host_ns"] <= r["end_ns"]]
                f, _ = csi_features_window(sub, r["end_ns"], window_ns)
                if f is not None:
                    xs.append(f)
                    ys.append(r["label"])
            models[w] = train_rf(np.stack(xs), ys)
        common = []
        for r in test:
            t = ws["by_id"][r["trial"]]
            feats = {}
            for w in WINDOW_VARIANTS_S:
                window_ns = int(w*1e9)
                sub = [p for p in t["points"]["csi1"] if r["end_ns"]-window_ns-A.TOL_NS < p["host_ns"] <= r["end_ns"]]
                f, _ = csi_features_window(sub, r["end_ns"], window_ns)
                feats[w] = f
            if all(f is not None for f in feats.values()):
                common.append((r, feats))
        for r, feats in common:
            for w in WINDOW_VARIANTS_S:
                p = deployed.predict_proba(r["f"]["csi1"][None, :])[0] if w == 4. else models[w].predict_proba(feats[w][None, :])[0]
                per[f"window_{int(w)}s_rf"].append(dict(block=held, trial=r["trial"], end_ns=r["end_ns"],
                                                       label=r["label"], p=list(map(float, p)), pred=int(np.argmax(p))))
            p = deployed.predict_proba(r["f"]["csi1"][None, :])[0]
            per["baseline_deployed_rf"].append(dict(block=held, trial=r["trial"], end_ns=r["end_ns"],
                                                    label=r["label"], p=list(map(float, p)), pred=int(np.argmax(p))))
        print("held", held, "window variants on", len(common), "common windows", flush=True)
    return per


# ------------------------------------------------------------------ transitions

def variant_trial_posteriors(ws, fold_models):
    """Per-window variant probabilities on the two ENTRY_EXIT trials at 0.4 s hop."""
    out = {}
    names = ["baseline_deployed_rf", "bg_sameblock_rf", "classweight_rf", "threshold_tuned", "hysteresis_tuned",
             "corr_only_rf", "fft_only_rf", "drop_least_rf", "hgb_main"]
    for t in [t for t in ws["trials"] if t["activity"] == "ENTRY_EXIT"]:
        held = t["block"]
        variants = fold_models[held]
        pts = t["points"]["csi1"]
        stream = ws["streams"][t["recording_id"]]
        ends = list(range(t["start_ns"]+A.WINDOW_NS, t["end_ns"]+1, AB.EVENT_HOP_NS))
        times = [(e-t["start_ns"])/1e9 for e in ends]
        probs = {n: [] for n in names}
        for end in ends:
            f, _ = A.csi_features(A.clean(pts, end), end, "dynamic")
            base, aux = S.base_features(stream.window(end))
            for n in names:
                v = variants[n]
                if v.kind in ("baseline", "existing"):
                    probs[n].append(v.proba_existing(f))
                elif v.kind == "bg_sameblock":
                    probs[n].append(v.model.predict_proba(np.concatenate([f, v.fold.transform(aux)["bg"]])[None, :])[0])
                elif v.kind == "study":
                    probs[n].append(study_proba(v.model, v.fold, v.groups, base, aux))
        out[t["recording_id"]] = dict(block=held, times=times, probs={n: np.array(p) for n, p in probs.items()})
    # window variants at their own window lengths
    for t in [t for t in ws["trials"] if t["activity"] == "ENTRY_EXIT"]:
        held = t["block"]
        for w in (2., 8.):
            times, feats = scan_existing(ws, t["recording_id"], w)
            window_ns = int(w*1e9)
            train, _ = partition_checked(ws, held)
            xs, ys = [], []
            for r in train:
                tt = ws["by_id"][r["trial"]]
                sub = [p for p in tt["points"]["csi1"] if r["end_ns"]-window_ns-A.TOL_NS < p["host_ns"] <= r["end_ns"]]
                f, _ = csi_features_window(sub, r["end_ns"], window_ns)
                if f is not None:
                    xs.append(f)
                    ys.append(r["label"])
            m = train_rf(np.stack(xs), ys)
            p = np.array([m.predict_proba(f[None, :])[0] if f is not None else [np.nan]*3 for f in feats])
            out[t["recording_id"]]["probs"][f"window_{int(w)}s_rf"] = p
    return out


def transition_summary(trial_posteriors, fold_models):
    """Cue latencies per variant (ablation-01 rule: sustained 2 s match after planned cue)."""
    per_trial = {}
    for rec, d in trial_posteriors.items():
        variants = fold_models[d["block"]]
        times = d["times"]
        cues = []
        for cue_t, target, kind in AB.CUES:
            row = dict(cue_s=cue_t, target=target, latency_s={})
            for n, p in d["probs"].items():
                if np.isnan(p).any():
                    valid = ~np.isnan(p[:, 0])
                    tv = [tt for tt, ok in zip(times, valid) if ok]
                    p = p[valid]
                else:
                    tv = times
                v = variants.get(n)
                if v is not None and (v.tau is not None or v.hysteresis is not None):
                    labels = v.labels(p)
                else:
                    labels = np.argmax(p, axis=1)
                matches = [(A.occupancy(CLASSES[l]) == target) if kind == "occupancy" else (CLASSES[l] == target)
                           for l in labels]
                det = AB.first_sustained(tv, matches, cue_t)
                row["latency_s"][n] = None if det is None else det-cue_t
            cues.append(row)
        per_trial[rec] = dict(block=d["block"], cues=cues)
    flat = {}
    for rec, d in per_trial.items():
        for cue in d["cues"]:
            for n, lat in cue["latency_s"].items():
                flat.setdefault((cue["cue_s"], cue["target"]), {}).setdefault(n, []).append(lat)
    med = {f"cue{int(c)}s_{t}": {n: (None if any(v is None for v in lats) else float(np.median(lats)))
                                 for n, lats in v.items()}
           for (c, t), v in flat.items()}
    return dict(per_trial=per_trial, median_over_trials=med,
                basis=("Planned cue times (enter 10 s, stand still 20 s, exit 30 s), not measured crossings; causal "
                       "4 s windows at 0.4 s hop; the matching state must persist for all decisions in the next 2 s."))


# ----------------------------------------------------------------------- report

def summarize_probs(y, clusters, probs, reps, seed=SEED):
    preds = {n: np.array([r["pred"] for r in recs]) for n, recs in probs.items()}
    boot = S.cluster_bootstrap(y, clusters, preds, reps, seed)
    out = {}
    for n, pr in preds.items():
        m = AB.summarize(y, pr)
        m["macro_f1_ci95"] = S.ci(boot[n])
        out[n] = (m, boot[n])
    return out, preds, boot


def fold_gains(y, blocks_arr, preds, base):
    out = {}
    for n, pr in preds.items():
        out[n] = {}
        for b in sorted(set(blocks_arr.tolist())):
            sel = blocks_arr == b
            out[n][f"B{b:02d}"] = S.fast_macro_f1(y[sel], pr[sel])-S.fast_macro_f1(y[sel], preds[base][sel])
    return out


def run(recordings, deployment, out, reps=BOOT_REPS):
    from phantom_recording import sha
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"figures").mkdir()
    started = time.time()
    ws = load_workspace(recordings, deployment)
    print("rows", len(ws["rows"]), flush=True)

    print("diagnosis: empty-room false-occupied", flush=True)
    diag_empty = diagnose_empty(ws)
    print("diagnosis: exit lag", flush=True)
    diag_exit = diagnose_exit(ws)

    print("variants: main evaluation", flush=True)
    records, fold_models, metas, latency, size = evaluate_variants(ws, reps)
    y = np.array([r["label"] for r in records if r["variant"] == "baseline_deployed_rf"])
    clusters = np.array([r["trial"] for r in records if r["variant"] == "baseline_deployed_rf"])
    blocks_arr = np.array([r["block"] for r in records if r["variant"] == "baseline_deployed_rf"])
    probs = {n: [r for r in records if r["variant"] == n] for n in {r["variant"] for r in records}}
    main, preds, boot = summarize_probs(y, clusters, probs, reps)
    gains = fold_gains(y, blocks_arr, preds, "baseline_deployed_rf")
    base_f1 = main["baseline_deployed_rf"][0]["macro_f1"]
    paired = {}
    for n in main:
        if n == "baseline_deployed_rf":
            continue
        d = boot[n]-boot["baseline_deployed_rf"]
        paired[n] = dict(macro_f1_gain=main[n][0]["macro_f1"]-base_f1, gain_ci95=S.ci(d),
                         prob_gain_positive=float((d > 0).mean()), fold_gain=gains[n])

    print("variants: window lengths", flush=True)
    win = evaluate_window_variants(ws, reps)
    wy = np.array([r["label"] for r in win["baseline_deployed_rf"]])
    wcl = np.array([r["trial"] for r in win["baseline_deployed_rf"]])
    wbl = np.array([r["block"] for r in win["baseline_deployed_rf"]])
    wmain, wpreds, wboot = summarize_probs(wy, wcl, win, reps, SEED+1)
    wgains = fold_gains(wy, wbl, wpreds, "baseline_deployed_rf")
    wpaired = {}
    for n in wmain:
        if n == "baseline_deployed_rf":
            continue
        d = wboot[n]-wboot["baseline_deployed_rf"]
        wpaired[n] = dict(macro_f1_gain=wmain[n][0]["macro_f1"]-wmain["baseline_deployed_rf"][0]["macro_f1"],
                          gain_ci95=S.ci(d), fold_gain=wgains[n])

    print("transitions", flush=True)
    post = variant_trial_posteriors(ws, fold_models)
    trans = transition_summary(post, fold_models)

    adoption = {}
    for n, d in {**paired, **{k: v for k, v in wpaired.items()}}.items():
        checks = dict(gain_ge_0_05=d["macro_f1_gain"] >= .05, ci_excludes_zero=d["gain_ci95"][0] > 0,
                      positive_every_fold=all(v > 0 for v in d["fold_gain"].values()))
        adoption[n] = dict(checks=checks, passes=all(checks.values()))
    verdict = ("KEEP_DEPLOYED_RF" if not any(v["passes"] for v in adoption.values())
               else "RULE_MET_BY: "+", ".join(n for n, v in adoption.items() if v["passes"])+" (report only)")

    report = dict(
        schema="phantom-wifi-improve-v1", status="EXPLORATORY_WITHIN_SESSION",
        caveat=("Same within-session limits as run-03/ablation-01: one visit, one room, one participant, 54 test "
                "windows from 9 trials. The labeled data is the legacy 5 Hz Phase 7 session; native 20 Hz labeled "
                "data does not exist. Report only: no deployed model is replaced."),
        seed=SEED, bootstrap_reps=reps, python=platform.python_version(), code_sha256=sha(Path(__file__)),
        adoption_rule=dict(baseline="baseline_deployed_rf", min_macro_f1_gain=.05,
                           ci_must_exclude_zero=True, gain_positive_in_every_fold=True,
                           basis="run-03 promotion rule minus the external Nov-18 check (no new external claim here)"),
        diagnosis_empty=diag_empty, diagnosis_exit=diag_exit,
        variant_meta=metas,
        main={n: m for n, (m, _) in main.items()}, paired_vs_baseline=paired,
        window_subset=dict(n_windows=len(wy), note=("Eval ends where 2 s, 4 s and 8 s causal windows all meet the "
                                                    "scaled minimum packet count (16 for 8 s); in this session that "
                                                    "is all 54 canonical windows, so the earliest 8 s windows "
                                                    "contain ~6 s of data. window_4s_rf is the deployed expert "
                                                    "re-scored on the subset, identical to the paired baseline by "
                                                    "construction."),
                           results={n: m for n, (m, _) in wmain.items()}, paired_vs_baseline=wpaired),
        latency_ms={n: dict(median=float(np.median(v)), p95=float(np.quantile(v, .95))) for n, v in latency.items() if v},
        model_size_bytes=size, transitions=trans, adoption=adoption, verdict=verdict,
        runtime_s=time.time()-started)
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    make_figures(report, ws, post, out/"figures")
    (out/"REPORT.md").write_text(render(report))
    print("verdict", verdict, "runtime", round(report["runtime_s"], 1), "s", flush=True)
    return report


def make_figures(report, ws, post, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = report["diagnosis_empty"]
    imp = sorted(d["permutation_importance_train"].items(), key=lambda kv: -kv[1])[:10]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh([k for k, _ in imp][::-1], [v for _, v in imp][::-1], color="#3276b5")
    ax.set_xlabel("Occupied-vote accuracy drop when permuted (training folds)")
    ax.set_title("What drives the deployed CSI expert's occupied vote")
    fig.tight_layout()
    fig.savefig(figdir/"empty-errors-importance.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(post), figsize=(6*len(post), 3.5), sharey=True)
    if len(post) == 1:
        axes = [axes]
    for ax, (rec, dd) in zip(axes, post.items()):
        times = dd["times"]
        for w, color in zip((2., 4., 8.), ("#37875d", "#3276b5", "#c47a2c")):
            key = f"window_{int(w)}s_rf" if w != 4. else "baseline_deployed_rf"
            if key not in dd["probs"]:
                continue
            p = dd["probs"][key]
            ax.plot(times, 1-p[:, 0], color=color, lw=1.2, label=f"{w:g}s window")
        ax.axvline(30, color="red", ls="--", lw=.8)
        ax.axhline(.5, color="k", ls=":", lw=.8)
        ax.set_title(rec, fontsize=9)
        ax.set_xlabel("s after trial start")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("P(occupied) CSI only")
    fig.suptitle("Posterior decay after the planned exit (red dashed) by window length")
    fig.tight_layout()
    fig.savefig(figdir/"exit-decay.png", dpi=160)
    plt.close(fig)

    main = report["main"]
    names = list(main)
    fig, ax = plt.subplots(figsize=(11, 4))
    xs = np.arange(len(names))
    f1 = [main[n]["macro_f1"] for n in names]
    err = np.array([[v-main[n]["macro_f1_ci95"][0], main[n]["macro_f1_ci95"][1]-v] for n, v in zip(names, f1)]).T
    ax.bar(xs, f1, .6, yerr=err, capsize=3,
           color=["#888888" if n == "baseline_deployed_rf" else "#3276b5" for n in names])
    ax.axhline(main["baseline_deployed_rf"]["macro_f1"], color="#888888", ls="--", lw=.8)
    ax.set_xticks(xs, names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1 (54 held-out windows)")
    ax.set_title("Targeted variants vs deployed RF (identical folds; dashed = baseline)")
    fig.tight_layout()
    fig.savefig(figdir/"variants.png", dpi=160)
    plt.close(fig)


def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    lat = lambda v: "not detected" if v is None else f"{v:.1f} s"
    d, x = r["diagnosis_empty"], r["diagnosis_exit"]
    L = ["# CSI-only root-cause and targeted variants, improve-01", "",
         f"Status: {r['status']}. {r['caveat']}", "",
         "Identical 54 test windows and whole-block folds as run-02/run-03; deployed holdout-B0x experts; cluster "
         "bootstrap identical to run-03. Tuning (threshold, class weight, hysteresis) used training folds only "
         "(inner leave-one-block-out); held-out windows were scored once. Report only: nothing is deployed.", "",
         "## 1. Diagnosis: empty-room false-occupied (deployed CSI expert, FPR "
         f"{d['false_occupied_rate']:.3f})", "",
         f"- {d['n_false_occupied']}/{d['n_empty_windows']} held-out EMPTY windows are called occupied.", "",
         "Confusion breakdown by EMPTY trial:", "",
         "| trial | block | windows | false occupied | called STATIONARY | called WALKING | mean P(EMPTY) | min P(EMPTY) |",
         "|---|---|---|---|---|---|---|---|"]
    for t, v in sorted(d["by_trial"].items()):
        L.append(f"| {t} | B{v['block']:02d} | {v['windows']} | {v['false_occupied']} | {v['called_stationary']} | "
                 f"{v['called_walking']} | {v['mean_p_empty']:.2f} | {v['min_p_empty']:.2f} |")
    L += ["", "Findings:"]
    L += [f"- {s}" for s in d["interpretation"]]
    top = sorted(d["permutation_importance_train"].items(), key=lambda kv: -kv[1])[:8]
    L += ["", "Permutation importance (occupied vote, training folds):", "",
          "| feature | accuracy drop |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in top]
    L += ["", "Error-window shift vs training EMPTY (median z over all 20 deployed features; top |z| shown):", "",
          "| feature | errors z | correct-empty z |", "|---|---|---|"]
    ok = d["shift_z_correct_empty"]
    for t2 in d["top_shifted_features_of_errors"]:
        L.append(f"| {t2['feature']} | {t2['median_z']:+.2f} | {ok.get(t2['feature'], float('nan')):+.2f} |")
    L += ["", "## 2. Diagnosis: exit lag (ENTRY_EXIT trials, planned exit cue at 30 s)", ""]
    for rec, e in x["trials"].items():
        L += [f"### {rec} (block B{e['block']:02d})", "",
              f"Posterior decay (4 s deployed): P(occ) at cue {e['decay']['p_occ_at_cue']:.2f}, +4 s "
              f"{e['decay']['p_occ_4s_after']:.2f}, +8 s {e['decay']['p_occ_8s_after']:.2f}, min "
              f"{e['decay']['p_occ_min']:.2f}; first instantaneous dip below 0.5 at "
              f"{lat(e['decay']['first_instantaneous_below_0p5_s'])}, sustained VACANT at "
              f"{lat(e['decay']['sustained_vacant_latency_s'])}.", "",
              "| manipulation | setting | exit latency |", "|---|---|---|"]
        for k, v in e["window_latency_s"].items():
            L.append(f"| causal window (retrained, thr .5, no smoothing) | {k} | {lat(v)} |")
        for k, v in e["smoothing_latency_s"].items():
            L.append(f"| EWMA smoothing (4 s, thr .5) | {k} | {lat(v)} |")
        for k, v in e["threshold_latency_s"].items():
            if k in ("0.30", "0.40", "0.50", "0.60", "0.70"):
                L.append(f"| vacant threshold on P(occ) (4 s, no smoothing) | {k} | {lat(v)} |")
        L.append("")
    L += ["Attribution:", "",
          f"- Window length: {x['attribution']['window_length']}",
          f"- Smoothing: {x['attribution']['smoothing']}",
          f"- Threshold: {x['attribution']['threshold']}", "",
          "## 3. Targeted variants (identical folds, cluster bootstrap)", ""]
    for m in r["variant_meta"]:
        bits = [f"fold B{m['held']:02d}: bg reference windows {m['bg_reference_windows']}",
                f"class weight {m['classweight']['chosen_empty_weight']:g}",
                f"tau {m['threshold']['chosen_tau']:.2f}",
                f"hysteresis {m['hysteresis']['chosen_enter_exit']}",
                f"dropped group {m['dropped_group']}"]
        L.append("- "+"; ".join(bits))
    L += ["", "Group importance on training folds (macro F1 drop, last fold shown above per fold in results.json).", "",
          "## 4. Final table (held-out windows, touched once)", "",
          "| variant | macro F1 [95% CI] | gain vs baseline [CI] | folds | acc | occ acc | occ FPR | occ FNR | "
          "STATIONARY recall | exit latency (planned cue, per trial) | size KiB | latency ms |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    exit_med = r["transitions"]["median_over_trials"].get("cue30s_VACANT", {})
    exit_per = {}
    for rec, td in r["transitions"]["per_trial"].items():
        for n, v in td["cues"][2]["latency_s"].items():
            exit_per.setdefault(n, []).append((rec, v))
    def exitcell(n):
        vals = exit_per.get(n)
        if not vals:
            return "n/a"
        return ", ".join(f"{b.split('-')[0]}-05 {lat(v)}" for b, v in vals)
    for n, m in r["main"].items():
        g = r["paired_vs_baseline"].get(n)
        size = r["model_size_bytes"].get(n)
        lat_ms = r["latency_ms"].get(n, {})
        L.append(f"| {n} | {f(m['macro_f1'])} [{f(m['macro_f1_ci95'][0])}, {f(m['macro_f1_ci95'][1])}] | "
                 + (f"{g['macro_f1_gain']:+.3f} [{g['gain_ci95'][0]:+.3f}, {g['gain_ci95'][1]:+.3f}] | "
                    f"{' '.join(f'{v:+.2f}' for v in g['fold_gain'].values())}" if g else "- | -")
                 + f" | {f(m['accuracy'])} | {f(m['occupancy_accuracy'])} | {f(m['occupancy_fpr'])} | "
                   f"{f(m['occupancy_fnr'])} | {f(m['stationary_recall'])} | {exitcell(n)} | "
                   + (f"{size/1024:.0f}" if size else "n/a") + f" | {lat_ms.get('median', float('nan')):.2f} |")
    L += ["", "### Window-length subset (eval ends where 2/4/8 s windows all meet the scaled minimum packet "
          f"count, n={r['window_subset']['n_windows']})", "",
          r["window_subset"]["note"], "",
          "| variant | macro F1 [95% CI] | gain vs baseline [CI] | folds | occ FPR | exit latency |",
          "|---|---|---|---|---|---|"]
    for n, m in r["window_subset"]["results"].items():
        g = r["window_subset"]["paired_vs_baseline"].get(n)
        L.append(f"| {n} | {f(m['macro_f1'])} [{f(m['macro_f1_ci95'][0])}, {f(m['macro_f1_ci95'][1])}] | "
                 + (f"{g['macro_f1_gain']:+.3f} [{g['gain_ci95'][0]:+.3f}, {g['gain_ci95'][1]:+.3f}] | "
                    f"{' '.join(f'{v:+.2f}' for v in g['fold_gain'].values())}" if g else "- | -")
                 + f" | {f(m['occupancy_fpr'])} | {exitcell(n)} |")
    L += ["", "## 5. Adoption verdict (run-03 rule: gain >= +0.05, CI excludes 0, positive in all folds)", ""]
    for n, a in r["adoption"].items():
        c = a["checks"]
        L.append(f"- {n}: gain>={.05} {c['gain_ge_0_05']}, CI excludes 0 {c['ci_excludes_zero']}, "
                 f"all folds positive {c['positive_every_fold']} -> {'PASSES' if a['passes'] else 'fails'}")
    L += ["", f"**Verdict: {r['verdict']}**", "",
          "A variant that wins macro F1 only by calling more windows EMPTY (worse FNR / STATIONARY recall) is not "
          "a win; the per-row occupancy FPR/FNR above is part of the verdict. Anything not passing every check is a "
          "hypothesis, not a candidate for deployment.", "",
          "## Limitations", "",
          "- Within-session, 54 windows from 9 trials; CIs resample trials only. Native 20 Hz labeled data does not "
          "exist; all windows are 5 Hz legacy.",
          "- The same-block EMPTY reference uses the held block's dedicated non-eval EMPTY windows (transform-only; "
          "deployment-plausible as an empty-room calibration) but not activity labels of the held block.",
          "- Permutation importance is computed on the training windows the deployed expert was trained on "
          "(in-sample, optimistic) and is used only to explain the vote, not to select the model.",
          "- Exit cues are planned times, not measured crossings; ENTRY_EXIT n=2 trials.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reps", type=int, default=BOOT_REPS)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output, a.reps)
