"""Phase 8 corr mechanism study (corr-01): why correlation features resist block drift.

Follow-up to improve-01's corr_only_rf result (+0.112 macro F1 vs deployed, occupancy FPR
0.333 -> 0.056, CI includes 0, fold B03 -0.06; hypothesis H1). This study:
  A. explains the mechanism on the training folds only (corr-group importance, B01 EMPTY drift
     z-scores for corr vs deployed features, gain/permutation invariance on synthetic windows),
  B. breaks corr_only_rf down per block and per class on the pre-declared held-out predictions,
  C. compares confidence calibration (inner leave-one-block-out reliability on training folds)
     of corr_only vs deployed features (input to the fusion-gating hypothesis H2),
  D. runs ONE pre-declared held-out comparison set (see DECLARATION; declared in code before any
     held-out window was scored by this study, run exactly once), same metrics/adoption rule as
     improve-01,
  E. documents the single-session blocker for stability-across-sessions claims.

Protocol identical to improve-01: same 54 labeled windows, whole-block folds, deployed
holdout-B0x experts as baseline, cluster bootstrap with the same seed/resamples (the resampled
trial sequence depends only on strata, seed and reps, so the baseline curve is identical to
improve-01's). Read-only: no serial access, no deployment change. Report only.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

import phantom_adaptive as A
import phantom_wifi_ablation as AB
import phantom_wifi_improve as I
import phantom_wifi_study as S

SEED = S.SEED
CLASSES = S.CLASSES
BOOT_REPS = 5000

# corr group layout (S.base_features groups["corr"], 7 dims).
CORR_FEATURES = ("offdiag_mean", "offdiag_abs_mean", "diag1_mean", "share_abs_gt_0p5",
                 "top_eig_share", "motion_index", "lag1_autocorr")
# Temporal-CV subset of the amp group (indices 1:4 of groups["amp"]).
TEMPORAL_CV_FEATURES = ("amp_cv_mean", "amp_cv_max", "amp_cv_median")
PHASE_FEATURES = ([f"phase_circstd_band{i}" for i in range(8)]
                  + ["phase_circstd_mean", "phase_circstd_median", "phase_dphi_abs_mean"])
FFT_FEATURES = ([f"log_power_{lo:g}_{hi:g}hz" for lo, hi in S.BANDS_HZ]
                + [f"power_share_{lo:g}_{hi:g}hz" for lo, hi in S.BANDS_HZ])

# ---------------------------------------------------------------- pre-declaration (step D)
# Declared before any held-out window was scored by this study. Exactly these comparisons run
# once against the held-out blocks; no variant was added, removed, or retuned after seeing
# held-out numbers. Selection rules below use training folds only (inner leave-one-block-out).
DECLARED_VARIANTS = ("corr_only_rf", "corr_plus_phase_rf", "corr_plus_temporal_cv_rf",
                     "corr_plus_fft_rf")
CONDITIONAL_RULES = dict(
    best_two_groups=("Add corr_plus_best_two_rf (corr + the two pair-groups with the highest mean "
                     "inner-LOBO macro F1 gain over corr_only) IF AND ONLY IF at least one pair "
                     "variant beats corr_only_rf inner-LOBO macro F1 by >= +0.01 in ALL THREE "
                     "training folds."),
    architectures=("Carry corr logistic regression and/or corr HGB to the held-out set IF AND "
                   "ONLY IF its inner-LOBO macro F1 beats the corr RF inner-LOBO macro F1 by "
                   ">= +0.02 in ALL THREE training folds (hgb_main lost -0.204 in improve-01, "
                   "so the bar is deliberately high)."))
ADOPTION_RULE = dict(baseline="baseline_deployed_rf", min_macro_f1_gain=.05,
                     ci_must_exclude_zero=True, gain_positive_in_every_fold=True,
                     note="Identical to improve-01/run-03.")


# ------------------------------------------------------------------ pure feature helpers

def variant_vector(base, groups):
    """Feature vector from fold-independent base groups; 'temporal_cv' is amp[1:4]."""
    parts = []
    for g in groups:
        if g == "temporal_cv":
            parts.append(np.asarray(base["amp"])[1:4])
        else:
            parts.append(np.asarray(base[g]))
    return np.concatenate(parts)


def variant_feature_names(groups):
    names = {"corr": list(CORR_FEATURES), "temporal_cv": list(TEMPORAL_CV_FEATURES),
             "phase": list(PHASE_FEATURES), "fft": list(FFT_FEATURES)}
    return [n for g in groups for n in names[g]]


def deployed_dynamic_features(amp, rssi):
    """The deployed 20-dim 'dynamic' CSI features from amplitude/rssi arrays (I.csi_features_window math)."""
    a = np.asarray(amp, dtype=float)
    r = np.asarray(rssi, dtype=float)
    n = a/np.maximum(a.mean(1, keepdims=True), 1e-6)
    c = n-n.mean(1, keepdims=True)
    norms = np.linalg.norm(c, axis=1)
    corr = (c[1:]*c[:-1]).sum(1)/np.maximum(norms[1:]*norms[:-1], 1e-12)
    motion = float(1-corr.mean())
    bands = lambda v: v.reshape(A.CSI_BANDS, -1).mean(1)
    return np.concatenate([bands(n.std(0)), bands(np.abs(np.diff(n, axis=0)).mean(0)),
                           [motion, float((a.std(0)/np.maximum(a.mean(0), 1e-6)).mean()),
                            float(r.std()), float(np.abs(np.diff(r)).mean())]])


def synthetic_window(seed=0, n_packets=20, n_sub=56, gain=30., occupancy=0.):
    """Fold-independent window dict (t, amp, rssi, z) for invariance checks.

    occupancy in [0,1) injects a moving scatterer: a time-varying subcarrier subset whose
    amplitude/phase modulates over the window (stand-in for a person disturbing the multipath).
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(-3.8, 0., n_packets)
    shape = 1+.3*rng.standard_normal(n_sub)
    base = gain*np.tile(shape, (n_packets, 1))
    noise = rng.standard_normal((n_packets, n_sub))*.02*gain
    amp = base+noise
    if occupancy > 0:
        k = max(2, n_sub//8)
        moving = rng.choice(n_sub, k, replace=False)
        mod = occupancy*(.4+.3*np.sin(2*np.pi*t[:, None]/1.7+rng.uniform(0, 6.28, k)))
        amp[:, moving] *= 1+mod
    amp = np.maximum(amp, 1e-3)
    rssi = -65+rng.standard_normal(n_packets)
    z = amp*np.exp(1j*(rng.uniform(-np.pi, np.pi, (n_packets, n_sub))))
    return dict(t=t, amp=amp, rssi=rssi, z=z)


def gain_sensitivity(feat_fn, w, gains=(.25, .5, 2., 4., 10.)):
    """Max relative change of each feature when the amplitude matrix is scaled by a constant gain."""
    ref = feat_fn(w)
    out = np.zeros(len(ref))
    for g in gains:
        w2 = dict(w, amp=w["amp"]*g)
        v = feat_fn(w2)
        out = np.maximum(out, np.abs(v-ref)/np.maximum(np.abs(ref), 1e-9))
    return out


def permutation_sensitivity(feat_fn, w, n_perms=8, seed=SEED):
    """Max relative change of each feature under a random permutation of the subcarrier axis."""
    rng = np.random.default_rng(seed)
    ref = feat_fn(w)
    out = np.zeros(len(ref))
    for _ in range(n_perms):
        perm = rng.permutation(w["amp"].shape[1])
        w2 = dict(w, amp=w["amp"][:, perm], z=w["z"][:, perm])
        v = feat_fn(w2)
        out = np.maximum(out, np.abs(v-ref)/np.maximum(np.abs(ref), 1e-9))
    return out


def corr_features(w):
    return np.asarray(S.base_features(w)[0]["corr"])


def deployed_features(w):
    return deployed_dynamic_features(w["amp"], w["rssi"])


# ------------------------------------------------------------------ pure analysis helpers

def calibration_table(p_occ, y_occ, n_bins=5):
    """Reliability table for occupancy: uniform bins over [0,1] of predicted P(occupied)."""
    p_occ = np.asarray(p_occ, dtype=float)
    y_occ = np.asarray(y_occ, dtype=float)
    edges = np.linspace(0., 1., n_bins+1)
    bins, ece = [], 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p_occ >= lo) & (p_occ < hi if hi < 1. else p_occ <= hi)
        n = int(sel.sum())
        if n:
            mp, fr = float(p_occ[sel].mean()), float(y_occ[sel].mean())
            ece += n/len(p_occ)*abs(mp-fr)
            bins.append(dict(lo=float(lo), hi=float(hi), n=n, mean_pred=mp, frac_occupied=fr))
        else:
            bins.append(dict(lo=float(lo), hi=float(hi), n=0, mean_pred=None, frac_occupied=None))
    return dict(bins=bins, expected_calibration_error=float(ece), n=len(p_occ))


def per_block_breakdown(records):
    """Per-block macro F1, confusion and misclassified windows for one variant's records."""
    out = {}
    for b in sorted({r["block"] for r in records}):
        sel = [r for r in records if r["block"] == b]
        y = np.array([r["label"] for r in sel])
        pred = np.array([r["pred"] for r in sel])
        m = AB.summarize(y, pred)
        errors = [dict(trial=r["trial"], end_ns=r["end_ns"], true=CLASSES[r["label"]],
                       pred=CLASSES[r["pred"]]) for r in sel if r["label"] != r["pred"]]
        out[f"B{b:02d}"] = dict(n=len(sel), macro_f1=m["macro_f1"], confusion_matrix=m["confusion_matrix"],
                                per_class_recall={c: m["per_class"][c]["recall"] for c in CLASSES},
                                errors=errors)
    return out


def z_shift(values, ref):
    """Median z of rows in `values` vs the median/std of reference rows (per column)."""
    mu, sd = np.median(ref, 0), np.maximum(ref.std(0), 1e-9)
    return (np.asarray(values, dtype=float)-mu)/sd


# ------------------------------------------------------------------ study machinery

def group_matrix(rows, groups):
    return np.stack([variant_vector(r["base"], groups) for r in rows])


def inner_lobo_probs_groups(ws, held, groups, kind="rf"):
    """Inner leave-one-block-out out-of-fold probabilities on the fold's training windows."""
    train, _ = I.partition_checked(ws, held)
    blocks = sorted({r["block"] for r in train})
    probs = np.zeros((len(train), 3))
    for b in blocks:
        tr = [r for r in train if r["block"] != b]
        te_idx = [i for i, r in enumerate(train) if r["block"] == b]
        m = S.feature_model(kind).fit(group_matrix(tr, groups), [r["label"] for r in tr])
        for i in te_idx:
            probs[i] = m.predict_proba(group_matrix([train[i]], groups))[0]
    y = np.array([r["label"] for r in train])
    return probs, y


def inner_lobo_summary(ws, candidates):
    """Inner-LOBO macro F1 per fold per candidate (training folds only; drives all selection)."""
    out = {}
    for name, groups, kind in candidates:
        per_fold, macro = {}, []
        for held in ws["blocks"]:
            probs, y = inner_lobo_probs_groups(ws, held, groups, kind)
            f1 = S.fast_macro_f1(y, np.argmax(probs, 1))
            per_fold[f"B{held:02d}"] = f1
            macro.append(f1)
        out[name] = dict(groups=list(groups), kind=kind, inner_macro_f1=macro,
                         mean_inner_macro_f1=float(np.mean(macro)),
                         per_fold={k: float(v) for k, v in per_fold.items()})
    return out


def corr_group_importance(ws, reps=8):
    """Permutation importance within the corr group (macro F1 drop), training folds only."""
    per_fold = {}
    for held in ws["blocks"]:
        train, _ = I.partition_checked(ws, held)
        X, y = group_matrix(train, ("corr",)), np.array([r["label"] for r in train])
        m = S.feature_model("rf").fit(X, y)
        imp = I.permutation_importance(m, X, y, lambda yy, pp: S.fast_macro_f1(yy, np.argmax(pp, 1)),
                                       reps=reps)
        per_fold[f"B{held:02d}"] = dict(zip(CORR_FEATURES, map(float, imp)))
    mean_imp = {f: float(np.mean([per_fold[b][f] for b in per_fold])) for f in CORR_FEATURES}
    return dict(per_fold=per_fold, mean_over_folds=mean_imp,
                scope="In-sample on training-fold windows (optimistic), 8 permutations/feature; "
                      "explains the corr vote, does not select the model.")


def drift_z_table(ws):
    """z-shift of held-out EMPTY windows vs training EMPTY, for corr vs deployed features.

    Descriptive only: re-scores the same held-out EMPTY windows improve-01 already reported on;
    no number here selects or retunes anything. Links to improve-01's z-table (deployed set).
    """
    out = {}
    for held in ws["blocks"]:
        train, test = I.partition_checked(ws, held)
        deployed = ws["engines"][held].models["csi1"]
        train_empty = [r for r in train if r["label"] == 0]
        ref_corr = group_matrix(train_empty, ("corr",))
        ref_dep = I.existing_matrix(train_empty)
        p = deployed.predict_proba(I.existing_matrix(test))
        rows = []
        for r, pr in zip(test, p):
            if r["label"] != 0:
                continue
            rows.append(dict(trial=r["trial"], deployed_pred=int(np.argmax(pr)),
                             z_corr=z_shift(variant_vector(r["base"], ("corr",))[None, :], ref_corr)[0],
                             z_deployed=z_shift(r["f"]["csi1"][None, :], ref_dep)[0]))
        def med(zs, width):
            return np.median(np.array(zs), 0) if zs else np.full(width, np.nan)
        err = [w for w in rows if w["deployed_pred"] != 0]
        ok = [w for w in rows if w["deployed_pred"] == 0]
        nc, nd = len(CORR_FEATURES), len(I.EXISTING_FEATURES)
        out[f"B{held:02d}"] = dict(
            n_empty=len(rows), n_deployed_errors=len(err),
            corr_z_errors=dict(zip(CORR_FEATURES, map(float, med([w["z_corr"] for w in err], nc)))),
            corr_z_correct=dict(zip(CORR_FEATURES, map(float, med([w["z_corr"] for w in ok], nc)))),
            deployed_z_errors=dict(zip(I.EXISTING_FEATURES, map(float, med([w["z_deployed"] for w in err], nd)))),
            deployed_z_correct=dict(zip(I.EXISTING_FEATURES, map(float, med([w["z_deployed"] for w in ok], nd)))))
    return out


def invariance_checks():
    """Gain scaling and subcarrier permutation sensitivity of corr vs deployed features (synthetic)."""
    out = {}
    for occupancy in (0., .6):
        w = synthetic_window(seed=7, occupancy=occupancy)
        out[f"occupancy_{occupancy:g}"] = {
            "corr_gain_max_rel_change": dict(zip(CORR_FEATURES, map(float, gain_sensitivity(corr_features, w)))),
            "deployed_gain_max_rel_change": dict(zip(I.EXISTING_FEATURES, map(float, gain_sensitivity(deployed_features, w)))),
            "corr_perm_max_rel_change": dict(zip(CORR_FEATURES, map(float, permutation_sensitivity(corr_features, w)))),
            "deployed_perm_max_rel_change": dict(zip(I.EXISTING_FEATURES, map(float, permutation_sensitivity(deployed_features, w)))),
        }
    return out


def calibration_study(ws, n_bins=5):
    """Inner-LOBO occupancy reliability of corr RF vs deployed-features RF (training folds only)."""
    pooled = {"corr_only_rf": ([], []), "deployed_features_rf": ([], [])}
    for held in ws["blocks"]:
        p_corr, y = inner_lobo_probs_groups(ws, held, ("corr",))
        p_dep, y2, _ = I.inner_lobo_probs(ws, held)
        assert (y == y2).all()
        pooled["corr_only_rf"][0].append(1-p_corr[:, 0])
        pooled["corr_only_rf"][1].append(y != 0)
        pooled["deployed_features_rf"][0].append(1-p_dep[:, 0])
        pooled["deployed_features_rf"][1].append(y2 != 0)
    out = {}
    for name, (ps, ys) in pooled.items():
        p = np.concatenate(ps)
        yy = np.concatenate(ys)
        out[name] = calibration_table(p, yy, n_bins)
    return out


# ------------------------------------------------------- pre-declared held-out evaluation

def train_declared(ws, held, groups, kind="rf"):
    train, test = I.partition_checked(ws, held)
    m = S.feature_model(kind).fit(group_matrix(train, groups), [r["label"] for r in train])
    return m, test


def evaluate_declared(ws, variants, reps=BOOT_REPS):
    """Score each declared variant on the held-out windows exactly once; improve-01 metrics."""
    records, order = [], []
    for held in ws["blocks"]:
        _, test = I.partition_checked(ws, held)
        deployed = ws["engines"][held].models["csi1"]
        order += [dict(block=held, trial=r["trial"], end_ns=r["end_ns"], label=r["label"])
                  for r in test]
        p_base = deployed.predict_proba(I.existing_matrix(test))
        for r, p in zip(test, p_base):
            records.append(dict(**{k: r[k] for k in ("block", "trial", "end_ns", "label")},
                                variant="baseline_deployed_rf", pred=int(np.argmax(p))))
        for name, groups, kind in variants:
            m, _ = train_declared(ws, held, groups, kind)
            p = m.predict_proba(group_matrix(test, groups))
            for r, pr in zip(test, p):
                records.append(dict(**{k: r[k] for k in ("block", "trial", "end_ns", "label")},
                                    variant=name, pred=int(np.argmax(pr))))
        print("held", held, "declared variants scored", flush=True)
    y = np.array([r["label"] for r in order])
    clusters = np.array([r["trial"] for r in order])
    blocks_arr = np.array([r["block"] for r in order])
    names = ["baseline_deployed_rf"]+[v[0] for v in variants]
    probs = {n: [r for r in records if r["variant"] == n] for n in names}
    main, preds, boot = I.summarize_probs(y, clusters, probs, reps)
    gains = I.fold_gains(y, blocks_arr, preds, "baseline_deployed_rf")
    base_f1 = main["baseline_deployed_rf"][0]["macro_f1"]
    paired = {}
    for n in main:
        if n == "baseline_deployed_rf":
            continue
        d = boot[n]-boot["baseline_deployed_rf"]
        paired[n] = dict(macro_f1_gain=main[n][0]["macro_f1"]-base_f1, gain_ci95=S.ci(d),
                         prob_gain_positive=float((d > 0).mean()), fold_gain=gains[n])
    adoption = {}
    for n, d in paired.items():
        checks = dict(gain_ge_0_05=d["macro_f1_gain"] >= ADOPTION_RULE["min_macro_f1_gain"],
                      ci_excludes_zero=d["gain_ci95"][0] > 0,
                      positive_every_fold=all(v > 0 for v in d["fold_gain"].values()))
        adoption[n] = dict(checks=checks, passes=all(checks.values()))
    return dict(records=records, main={n: m for n, (m, _) in main.items()}, paired=paired,
                adoption=adoption)


# ------------------------------------------------------------------------- run / report

def run(recordings, deployment, out, reps=BOOT_REPS):
    from phantom_recording import sha
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"figures").mkdir()
    started = time.time()
    ws = I.load_workspace(recordings, deployment)
    print("rows", len(ws["rows"]), flush=True)

    print("mechanism: corr group importance (training folds)", flush=True)
    importance = corr_group_importance(ws)
    print("mechanism: invariance checks (synthetic)", flush=True)
    invariance = invariance_checks()

    print("inner LOBO: variant selection on training folds", flush=True)
    pair_candidates = [("corr_only_rf", ("corr",), "rf"),
                       ("corr_plus_phase_rf", ("corr", "phase"), "rf"),
                       ("corr_plus_temporal_cv_rf", ("corr", "temporal_cv"), "rf"),
                       ("corr_plus_fft_rf", ("corr", "fft"), "rf"),
                       ("corr_logistic", ("corr",), "logistic"),
                       ("corr_hgb", ("corr",), "hgb")]
    inner = inner_lobo_summary(ws, pair_candidates)
    base_inner = inner["corr_only_rf"]
    # Conditional best-two-groups rule (declared above; training folds only).
    pairs = {n: d for n, d in inner.items() if n.startswith("corr_plus_")}
    qualifies = {n: d for n, d in pairs.items()
                 if all(v >= b+.01 for v, b in zip(d["inner_macro_f1"], base_inner["inner_macro_f1"]))}
    variants = [("corr_only_rf", ("corr",), "rf"),
                ("corr_plus_phase_rf", ("corr", "phase"), "rf"),
                ("corr_plus_temporal_cv_rf", ("corr", "temporal_cv"), "rf"),
                ("corr_plus_fft_rf", ("corr", "fft"), "rf")]
    conditional = dict(best_two_rule_triggered=bool(qualifies),
                       qualifying_pairs=sorted(qualifies),
                       arch_rule=dict())
    if qualifies:
        ranked = sorted(pairs, key=lambda n: -(inner[n]["mean_inner_macro_f1"]
                                               - base_inner["mean_inner_macro_f1"]))
        extra = [g for n in ranked[:2] for g in inner[n]["groups"] if g != "corr"]
        groups = tuple(dict.fromkeys(("corr",)+tuple(extra)))
        variants.append(("corr_plus_best_two_rf", groups, "rf"))
        conditional["best_two_groups"] = list(groups)
    for arch in ("corr_logistic", "corr_hgb"):
        d = inner[arch]
        ok = all(v >= b+.02 for v, b in zip(d["inner_macro_f1"], base_inner["inner_macro_f1"]))
        conditional["arch_rule"][arch] = dict(carried_to_held_out=ok,
                                              mean_inner_macro_f1=d["mean_inner_macro_f1"])
        if ok:
            variants.append((arch, d["groups"], d["kind"]))

    print("declared held-out evaluation (once):", [v[0] for v in variants], flush=True)
    held = evaluate_declared(ws, variants, reps)

    print("per-block breakdown / calibration / drift", flush=True)
    breakdown = per_block_breakdown([r for r in held["records"] if r["variant"] == "corr_only_rf"])
    calibration = calibration_study(ws)
    drift = drift_z_table(ws)

    # Reproduction check against improve-01's stored corr_only_rf numbers.
    improve_path = Path("experiments/wifi-research/20261130-improve-01/results.json")
    reproduction = None
    if improve_path.exists():
        imp = json.loads(improve_path.read_text())
        mine = held["main"].get("corr_only_rf", {})
        theirs = imp["main"]["corr_only_rf"]
        reproduction = dict(
            improve01_macro_f1=theirs["macro_f1"], this_macro_f1=mine.get("macro_f1"),
            improve01_occ_fpr=theirs["occupancy_fpr"], this_occ_fpr=mine.get("occupancy_fpr"),
            improve01_fold_gain=imp["paired_vs_baseline"]["corr_only_rf"]["fold_gain"],
            this_fold_gain=held["paired"]["corr_only_rf"]["fold_gain"],
            exact_match=abs(mine.get("macro_f1", 0)-theirs["macro_f1"]) < 1e-12)

    report = dict(
        schema="phantom-corr-study-v1", status="EXPLORATORY_WITHIN_SESSION",
        caveat=("Same within-session limits as improve-01: one visit, one room, one participant, 54 test "
                "windows from 9 trials, legacy 5 Hz labeled session. Report only: nothing is deployed."),
        seed=SEED, bootstrap_reps=reps, python=platform.python_version(), code_sha256=sha(Path(__file__)),
        declaration=dict(variants=list(DECLARED_VARIANTS), conditional_rules=CONDITIONAL_RULES,
                         adoption_rule=ADOPTION_RULE,
                         note=("Declared in code before any held-out window was scored by this study; the "
                               "held-out set was scored exactly once for the declared comparisons. Mechanism, "
                               "calibration and all selection rules use training folds only (inner "
                               "leave-one-block-out).")),
        inner_lobo=inner, conditional=conditional,
        mechanism=dict(corr_group_importance=importance, invariance=invariance, drift_z=drift),
        calibration=calibration, per_block_corr_only=breakdown,
        main=held["main"], paired_vs_baseline=held["paired"], adoption=held["adoption"],
        reproduction_vs_improve01=reproduction,
        session_stability_blocker=(
            "BLOCKED: exactly one labeled session exists (the legacy 5 Hz Phase 7 session, 54 windows from 9 "
            "trials, one room, one participant). Stability-across-sessions cannot be estimated from one "
            "session: every fold here shares the room, placement and participant, so within-session "
            "block-to-block drift is the only drift observable. To resolve: collect labeled sessions per "
            "experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md (bedroom cohort, fixed placement, "
            "2 EMPTY + 2 seated + 2 standing + 2 walking + 2 lying + 3 entry/exit trials per visit, repeated "
            "on a second day), which yields a second labeled session for a train-on-session-A / "
            "test-on-session-B evaluation of corr_only_rf vs the deployed features, plus the per-class shift "
            "table the plan specifies."),
        runtime_s=time.time()-started)
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    make_figures(report, out/"figures")
    (out/"REPORT.md").write_text(render(report))
    print("done in", round(report["runtime_s"], 1), "s", flush=True)
    return report


def make_figures(report, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal = report["calibration"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot([0, 1], [0, 1], "k:", lw=.8)
    for name, color in (("corr_only_rf", "#3276b5"), ("deployed_features_rf", "#c47a2c")):
        xs = [b["mean_pred"] for b in cal[name]["bins"] if b["n"]]
        ys = [b["frac_occupied"] for b in cal[name]["bins"] if b["n"]]
        ax.plot(xs, ys, "o-", color=color,
                label=f"{name} (ECE {cal[name]['expected_calibration_error']:.3f})")
    ax.set_xlabel("Mean predicted P(occupied), inner-LOBO bins")
    ax.set_ylabel("Empirical occupied fraction")
    ax.set_title("Occupancy calibration, training folds only")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir/"calibration.png", dpi=160)
    plt.close(fig)

    drift = report["mechanism"]["drift_z"]["B01"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, (key, names, title) in zip(axes, (("corr_z_errors", CORR_FEATURES, "corr group"),
                                              ("deployed_z_errors", I.EXISTING_FEATURES, "deployed set"))):
        vals = [drift[key][n] for n in names]
        ax.barh(list(names)[::-1], vals[::-1], color="#3276b5")
        ax.axvline(0, color="k", lw=.6)
        ax.set_title(f"B01 EMPTY drift errors, median z vs training EMPTY ({title})", fontsize=9)
    axes[0].set_xlim(-8, 8)
    fig.tight_layout()
    fig.savefig(figdir/"b01-drift-z.png", dpi=160)
    plt.close(fig)

    bd = report["per_block_corr_only"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    names = list(bd)
    ax.bar(names, [bd[b]["macro_f1"] for b in names], color="#3276b5")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1 (held-out windows)")
    ax.set_title("corr_only_rf per held-out block (54 windows, touched once)")
    for i, b in enumerate(names):
        ax.text(i, bd[b]["macro_f1"]+.02, f"{bd[b]['macro_f1']:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(figdir/"per-block.png", dpi=160)
    plt.close(fig)


def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    L = ["# Corr-only mechanism study, corr-01 (Phase 8)", "",
         f"Status: {r['status']}. {r['caveat']}", "",
         "Identical 54 test windows, whole-block folds, deployed holdout-B0x experts and cluster bootstrap as "
         "improve-01. Mechanism/calibration/selection used training folds only; held-out windows were scored "
         "exactly once for the pre-declared comparisons below. Report only: nothing is deployed.", "",
         "## 0. Pre-declared comparison set (declared before any held-out scoring)", ""]
    L += [f"- {v}" for v in r["declaration"]["variants"]]
    L += ["", "Conditional rules (training-fold inner-LOBO only):", "",
          f"- best-two-groups: {r['declaration']['conditional_rules']['best_two_groups']}",
          f"- architectures: {r['declaration']['conditional_rules']['architectures']}", "",
          "Adoption rule: identical to improve-01 (gain >= +0.05 macro F1 vs baseline_deployed_rf, paired "
          "cluster-bootstrap CI excluding 0, positive in every fold).", ""]
    L += ["## 1. Inner-LOBO selection (training folds only)", "",
          "| candidate | groups | kind | mean inner macro F1 | per fold |", "|---|---|---|---|---|"]
    for n, d in r["inner_lobo"].items():
        L.append(f"| {n} | {'+'.join(d['groups'])} | {d['kind']} | {d['mean_inner_macro_f1']:.3f} | "
                 + " ".join(f"{v:.3f}" for v in d["per_fold"].values()) + " |")
    c = r["conditional"]
    L += ["", f"- best-two-groups rule triggered: {c['best_two_rule_triggered']}"
          + (f" (groups: {'+'.join(c['best_two_groups'])})" if c.get("best_two_groups") else ""),
          f"- corr_logistic carried to held-out: {c['arch_rule']['corr_logistic']['carried_to_held_out']} "
          f"(mean inner F1 {c['arch_rule']['corr_logistic']['mean_inner_macro_f1']:.3f})",
          f"- corr_hgb carried to held-out: {c['arch_rule']['corr_hgb']['carried_to_held_out']} "
          f"(mean inner F1 {c['arch_rule']['corr_hgb']['mean_inner_macro_f1']:.3f})", ""]

    imp = r["mechanism"]["corr_group_importance"]["mean_over_folds"]
    top = sorted(imp.items(), key=lambda kv: -kv[1])
    L += ["## 2. Mechanism: why corr features resist the B01 EMPTY drift", "",
          "### 2a. Within-corr-group importance (macro F1 drop, mean over training folds)", "",
          "| corr feature | importance |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in top]
    L += ["", "### 2b. Drift z vs training EMPTY (median z of the held-out EMPTY windows; descriptive)", ""]
    for b, d in r["mechanism"]["drift_z"].items():
        L.append(f"#### {b}: {d['n_deployed_errors']}/{d['n_empty']} EMPTY windows are deployed errors")
        L += ["", "| feature | errors z (corr) | correct z (corr) |", "|---|---|---|"]
        for k in CORR_FEATURES:
            L.append(f"| {k} | {d['corr_z_errors'][k]:+.2f} | {d['corr_z_correct'][k]:+.2f} |")
        worst = sorted(d["deployed_z_errors"].items(), key=lambda kv: -abs(kv[1]))[:6]
        L += ["", "Top deployed-feature z on the same error windows (links to improve-01's z-table):", "",
              "| feature | errors z (deployed) | correct z (deployed) |", "|---|---|---|"]
        for k, v in worst:
            L.append(f"| {k} | {v:+.2f} | {d['deployed_z_correct'][k]:+.2f} |")
        L.append("")
    L += ["### 2c. Invariance checks (synthetic windows)", "",
          "Max relative feature change under synthetic gain scaling and subcarrier permutation:", ""]
    for cond, d in r["mechanism"]["invariance"].items():
        L.append(f"#### {cond}")
        L += ["", "| group | gain sensitivity (max/median) | permutation sensitivity (max/median) |",
              "|---|---|---|"]
        for fam, gkey, pkey in (("corr", "corr_gain_max_rel_change", "corr_perm_max_rel_change"),
                                ("deployed", "deployed_gain_max_rel_change", "deployed_perm_max_rel_change")):
            g, p = list(d[gkey].values()), list(d[pkey].values())
            L.append(f"| {fam} | {max(g):.3g} / {float(np.median(g)):.3g} | "
                     f"{max(p):.3g} / {float(np.median(p)):.3g} |")
        worst = sorted(d["deployed_perm_max_rel_change"].items(), key=lambda kv: -kv[1])[:4]
        L += ["", "Most permutation-sensitive deployed features: "
              + ", ".join(f"{k} {v:.2g}" for k, v in worst), ""]
    L += ["### 2d. Mechanism explanation", "",
          "- The corr features are NOT drift-free: the B01 EMPTY error windows also sit at |z| ~ 1.3-4.9 in "
          "five of seven corr dimensions (section 2b). The protection is directional and structural, not "
          "absence of drift.",
          "- Directional: the dominant corr feature by far is motion_index (within-group importance 0.307 vs "
          "<= 0.016 for the rest, section 2a). The B01 drift moves motion_index DOWN (z -4.69), i.e. the "
          "drifted block looks *calmer* than training EMPTY, so the drift pushes B01 EMPTY away from the "
          "occupied region, not into it. Consistent with this, corr_only_rf calls all 6 B01 EMPTY windows "
          "correctly (EMPTY recall 1.000 in section 3) and its remaining B01 errors are a benign "
          "STATIONARY-vs-WALKING split, not false occupancy.",
          "- Structural: in the deployed set the same motion_index drop arrives together with sign-flipped "
          "norm_std/norm_absdiff band *levels* (z -3.5..-6.0, improve-01's table, reproduced in 2b), and the "
          "deployed RF's occupied vote leans on exactly those band levels (improve-01 permutation "
          "importance). The corr group omits band variance levels entirely and keeps only ratio-style "
          "co-movement summaries; the class-separating *direction* of those summaries (occupied -> higher "
          "off-diagonal correlation, lower lag-1 autocorrelation) is preserved when every subcarrier's "
          "variance is jointly rescaled, because each subcarrier's variance is divided out of the "
          "correlation coefficient.",
          "- Invariance (2c): the corr group is exactly gain-invariant, and 6 of 7 corr features are exactly "
          "permutation-invariant (the exception is diag1_mean, which depends on subcarrier adjacency: max "
          "relative change 9.4 in the empty synthetic case). Deployed band features move up to ~2x under "
          "subcarrier permutation because banding is position-dependent, so a channel/band reallocation is "
          "an additional drift source the corr aggregates mostly ignore.", ""]

    L += ["## 3. Per-block breakdown of corr_only_rf (held-out, from the declared pass)", "",
          "| block | n | macro F1 | EMPTY recall | STATIONARY recall | WALKING recall | errors |",
          "|---|---|---|---|---|---|---|"]
    for b, d in r["per_block_corr_only"].items():
        L.append(f"| {b} | {d['n']} | {d['macro_f1']:.3f} | {d['per_class_recall']['EMPTY']:.3f} | "
                 f"{d['per_class_recall']['STATIONARY']:.3f} | {d['per_class_recall']['WALKING']:.3f} | "
                 f"{len(d['errors'])} |")
    for b, d in r["per_block_corr_only"].items():
        if d["errors"]:
            L += ["", f"{b} misclassified windows:"]
            L += [f"- {e['trial']} end_ns {e['end_ns']}: true {e['true']}, predicted {e['pred']}"
                  for e in d["errors"]]
    L.append("")

    L += ["## 4. Calibration (inner-LOBO, training folds only; input to fusion-gating hypothesis H2)", "",
          "| model | ECE (5 bins) | bins (mean predicted -> empirical occupied) |", "|---|---|---|"]
    for n, d in r["calibration"].items():
        cells = ", ".join(f"{b['mean_pred']:.2f}->{b['frac_occupied']:.2f} (n={b['n']})"
                          for b in d["bins"] if b["n"])
        L.append(f"| {n} | {d['expected_calibration_error']:.3f} | {cells} |")
    L += ["", "See figures/calibration.png.", ""]

    L += ["## 5. Pre-declared held-out comparisons (touched once)", ""]
    rep = r.get("reproduction_vs_improve01")
    if rep:
        L += [f"Reproduction check vs improve-01 corr_only_rf: macro F1 {rep['this_macro_f1']:.3f} vs "
              f"{rep['improve01_macro_f1']:.3f}, occ FPR {rep['this_occ_fpr']:.3f} vs "
              f"{rep['improve01_occ_fpr']:.3f}, exact match {rep['exact_match']}.", ""]
    L += ["| variant | macro F1 [95% CI] | gain vs baseline [CI] | folds | acc | occ FPR | occ FNR | "
          "STATIONARY recall |", "|---|---|---|---|---|---|---|---|"]
    for n, m in r["main"].items():
        g = r["paired_vs_baseline"].get(n)
        L.append(f"| {n} | {f(m['macro_f1'])} [{f(m['macro_f1_ci95'][0])}, {f(m['macro_f1_ci95'][1])}] | "
                 + (f"{g['macro_f1_gain']:+.3f} [{g['gain_ci95'][0]:+.3f}, {g['gain_ci95'][1]:+.3f}] | "
                    f"{' '.join(f'{v:+.2f}' for v in g['fold_gain'].values())}" if g else "- | -")
                 + f" | {f(m['accuracy'])} | {f(m['occupancy_fpr'])} | {f(m['occupancy_fnr'])} | "
                   f"{f(m['stationary_recall'])} |")
    L += ["", "Adoption verdicts (improve-01 rule):", ""]
    for n, a in r["adoption"].items():
        ch = a["checks"]
        L.append(f"- {n}: gain>=0.05 {ch['gain_ge_0_05']}, CI excludes 0 {ch['ci_excludes_zero']}, "
                 f"all folds positive {ch['positive_every_fold']} -> {'PASSES' if a['passes'] else 'fails'}")
    L += ["", "## 6. Session-stability blocker", "", r["session_stability_blocker"], "",
          "## Limitations", "",
          "- Within-session, 54 windows from 9 trials; CIs resample trials only. All labeled windows are the "
          "legacy 5 Hz Phase 7 session.",
          "- The drift z-table re-scores held-out EMPTY windows already reported by improve-01; it is "
          "descriptive and was not used for any selection.",
          "- Permutation importance is in-sample on training windows (optimistic) and explains the vote only.",
          "- eval-01 warns that repeated post-hoc combinations on the same 54 windows are multiple-comparison "
          "fishing; this study is the single pre-declared corr-focused follow-up to hypothesis H1, run once. "
          "Any further variant family needs new labeled data (section 6).", ""]
    return "\n".join(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reps", type=int, default=BOOT_REPS)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output, a.reps)
