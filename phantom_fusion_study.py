"""Phase 7 (offline) fusion variants study (fusion-01): when should Wi-Fi evidence influence the decision?

Evaluates five fusion variants on the identical 54 labeled test windows as run-02/run-03/ablation-01
(same whole-block folds, same deployed holdout-B0x engines, same evidence builders from
phantom_wifi_ablation), plus five SYNTHETIC degradation scenarios constructed from the same evidence
(no new hardware data): radar1 dropped, radar2 dropped, both radars dropped, CSI dropped, and CSI
probabilities noised toward the false-occupied failure mode observed in run-03/ablation-01.

Variants:
- deployed_adaptive: the deployed adaptive fusion (baseline; occupancy = any radar, CSI votes on
  activity only, single-radar CSI blindspot compensation).
- confidence_weighted: weighted average of available expert probabilities, weights = each expert's
  own self-confidence (max class probability). CSI votes on occupancy here, by design.
- learned_late_fusion: multinomial logistic regression on the concatenated expert probabilities
  (plus missing flags), trained per fold on that fold's training windows only (cluster-safe by
  construction: a held-out trial is never in its fold's training set). NOTE: the deployed experts
  were themselves trained on these training windows, so their training probabilities are in-sample
  and the learned fusion's nominal training fit is optimistic; test windows remain untouched.
- reliability_gated: deployed adaptive fusion, but the CSI expert is rejected (treated as
  unavailable) when its own occupancy confidence max(P_occ, 1-P_occ) is below a threshold tau
  tuned per fold on training windows only.
- env_shift_gated: deployed adaptive fusion, but CSI is rejected when its feature vector is far
  from the fold's training reference: standardized Euclidean distance vs the 95th percentile of
  training-window distances (center/scale/threshold all defined on training folds only).

Leakage control: identical partition/engine guards as phantom_wifi_ablation (an engine never saw a
held-out trial; checked in code). All tuning (tau, LR weights, distance reference/threshold) uses
training folds only. Read-only: nothing is deployed and no existing file is modified.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import copy
import json
from pathlib import Path
import platform
import time

import numpy as np

import phantom_adaptive as A
import phantom_wifi_ablation as W
from phantom_wifi_study import ci, cluster_bootstrap, fast_macro_f1

SEED = 1729
BOOT_REPS = 5000
CLASSES = A.CLASSES
UNKNOWN = -1

# Synthetic CSI degradation noise model (deterministic, documented; not measured data):
# p' = (1-alpha)*p + alpha*q_bad. q_bad is majority-occupied, matching the false-occupied failure
# mode observed for the CSI expert in run-03/ablation-01 (CSI called 33% of EMPTY windows occupied;
# its errors leaned STATIONARY). alpha=0.6 makes the injected mode dominant but not absolute.
CSI_NOISE_ALPHA = 0.6
CSI_NOISE_Q_BAD = (0.45, 0.40, 0.15)

TAU_GRID = tuple(np.round(np.arange(.50, .951, .05), 2))
ENV_SHIFT_QUANTILE = .95

VARIANTS = ("deployed_adaptive", "confidence_weighted", "learned_late_fusion",
            "reliability_gated", "env_shift_gated")
SCENARIOS = dict(
    nominal=dict(dropped=(), degrade_csi=False,
                 note="Unmodified evidence, identical windows as ablation-01."),
    radar1_dropped=dict(dropped=("radar1",), degrade_csi=False,
                        note="Synthetic: radar1 expert treated as unavailable (single-radar + CSI blindspot case)."),
    radar2_dropped=dict(dropped=("radar2",), degrade_csi=False,
                        note="Synthetic: radar2 expert treated as unavailable."),
    both_radar_dropped=dict(dropped=("radar1", "radar2"), degrade_csi=False,
                            note="Synthetic: CSI-only fallback (no radar available)."),
    csi_dropped=dict(dropped=("csi1",), degrade_csi=False,
                     note="Synthetic: radar-only (dual radar, no CSI)."),
    csi_degraded=dict(dropped=(), degrade_csi=True,
                      note=f"Synthetic: CSI probabilities mixed toward the false-occupied mode: "
                           f"p' = {1-CSI_NOISE_ALPHA:.1f}*p + {CSI_NOISE_ALPHA:.1f}*{CSI_NOISE_Q_BAD}."),
)
DEGRADATION = tuple(s for s in SCENARIOS if s != "nominal")
VARIANT_DESCRIPTIONS = (
    ("deployed_adaptive", "Deployed adaptive fusion: occupancy = any radar; CSI votes on activity only; "
                          "single-radar CSI blindspot compensation."),
    ("confidence_weighted", "Weighted average of available expert probabilities, weights = each expert's "
                            "self-confidence (max class probability); CSI votes on occupancy."),
    ("learned_late_fusion", "Multinomial logistic regression on concatenated expert probabilities plus missing "
                            "flags, trained per fold on training windows only."),
    ("reliability_gated", "Deployed adaptive fusion, but CSI rejected when its own occupancy confidence "
                          "max(P_occ, 1-P_occ) < tau (tau tuned per fold on training windows only)."),
    ("env_shift_gated", "Deployed adaptive fusion, but CSI rejected when its feature vector's standardized "
                        "distance to the training median exceeds the training-distance quantile threshold."),)


# ------------------------------------------------------------------ evidence transforms

def drop_experts(evidence, dropped):
    """Copy evidence with the given experts nulled, exactly like an ablation mask."""
    out = copy.deepcopy(evidence)
    for sid in dropped:
        out["experts"][sid] = dict(p=None, info={}, reason="Synthetically dropped (fusion-01)")
    return out


def degrade_csi(evidence, alpha=CSI_NOISE_ALPHA, q_bad=CSI_NOISE_Q_BAD):
    """Copy evidence with CSI probabilities mixed toward the documented false-occupied mode."""
    out = copy.deepcopy(evidence)
    p = out["experts"]["csi1"]["p"]
    if p is not None:
        q = (1-alpha)*np.asarray(p, dtype=float)+alpha*np.asarray(q_bad, dtype=float)
        out["experts"]["csi1"]["p"] = q/q.sum()
        out["experts"]["csi1"]["reason"] = None
    return out


def apply_scenario(evidence, spec):
    out = drop_experts(evidence, spec["dropped"]) if spec["dropped"] else copy.deepcopy(evidence)
    return degrade_csi(out) if spec["degrade_csi"] else out


def available(evidence, sid):
    return evidence["experts"][sid]["p"] is not None


# ------------------------------------------------------------------ gating rules

def csi_occupancy_confidence(p):
    occ = float(1-np.asarray(p)[0])
    return max(occ, 1-occ), occ


def gate_reliability(evidence, tau):
    """Drop CSI when its own occupancy confidence is below tau (tuned on training folds only)."""
    out = copy.deepcopy(evidence)
    e = out["experts"]["csi1"]
    if e["p"] is not None:
        conf, _ = csi_occupancy_confidence(e["p"])
        if conf < tau:
            out["experts"]["csi1"] = dict(p=None, info={}, reason=f"Reliability gate: CSI occupancy confidence {conf:.2f} < {tau:.2f}")
    return out


def csi_distance(feat, center, scale):
    return float(np.linalg.norm((np.asarray(feat, dtype=float)-center)/scale))


def gate_env_shift(evidence, feats, fold):
    """Drop CSI when its feature vector is farther from the training reference than the fold threshold."""
    out = copy.deepcopy(evidence)
    e = out["experts"]["csi1"]
    if e["p"] is not None and feats.get("csi1") is not None:
        d = csi_distance(feats["csi1"], fold["csi_center"], fold["csi_scale"])
        if d > fold["csi_dist_threshold"]:
            out["experts"]["csi1"] = dict(p=None, info={}, reason=f"Environment-shift gate: CSI distance {d:.2f} > {fold['csi_dist_threshold']:.2f}")
    return out


# ------------------------------------------------------------------ variant decisions

def stack_features(probs):
    """Late-fusion feature vector: concatenated expert probabilities plus missing flags."""
    x, missing = [], []
    for sid in A.EXPERTS:
        p = probs.get(sid)
        x.extend(np.zeros(3) if p is None else np.asarray(p, dtype=float))
        missing.append(float(p is None))
    return np.array(x+missing+[1.0])


def stack_evidence(evidence):
    return stack_features({sid: evidence["experts"][sid]["p"] for sid in A.EXPERTS})


def label_index(label):
    return UNKNOWN if label == "UNKNOWN" else CLASSES.index(label)


def decide_confidence_weighted(evidence):
    """Self-confidence-weighted average of available experts; CSI votes on occupancy by design."""
    ps = [e["p"] for e in evidence["experts"].values() if e["p"] is not None]
    if not ps:
        return UNKNOWN
    w = np.array([float(np.max(p)) for p in ps])
    fused = (np.asarray(ps)*w[:, None]).sum(0)/w.sum()
    return int(np.argmax(fused))


def predict(variant, evidence, feats, engine, fold):
    """Fused label index (or UNKNOWN) for one window. Missing evidence must never become EMPTY."""
    if variant == "deployed_adaptive":
        return label_index(engine.decide(evidence, "adaptive")["label"])
    if variant == "confidence_weighted":
        return decide_confidence_weighted(evidence)
    if variant == "learned_late_fusion":
        if not any(available(evidence, sid) for sid in A.EXPERTS):
            return UNKNOWN  # no evidence: UNKNOWN, never a guess
        return int(fold["lr"].predict(stack_evidence(evidence)[None, :])[0])
    if variant == "reliability_gated":
        return label_index(engine.decide(gate_reliability(evidence, fold["tau"]), "adaptive")["label"])
    if variant == "env_shift_gated":
        return label_index(engine.decide(gate_env_shift(evidence, feats, fold), "adaptive")["label"])
    raise ValueError("Unknown variant "+variant)


# ------------------------------------------------------------------ per-fold fitting (training folds only)

def _train_probs(engine, train):
    return {sid: np.array([engine.models[sid].predict_proba(r["f"][sid][None, :])[0] for r in train])
            for sid in A.EXPERTS}


def _probs_evidence(row):
    ex = {sid: (dict(p=np.asarray(row[sid]), info={}, reason=None) if row[sid] is not None
                else dict(p=None, info={}, reason="dropped")) for sid in A.EXPERTS}
    return dict(experts=ex, context=dict(W.EMPTY_CONTEXT))


def tune_tau(engine, probs, y, grid=TAU_GRID):
    """Smallest tau maximizing training-fold macro F1 of the reliability-gated adaptive fusion."""
    best_tau, best_f1 = grid[0], -1.
    for tau in grid:
        pred = []
        for i in range(len(y)):
            row = {sid: probs[sid][i] for sid in A.EXPERTS}
            conf, _ = csi_occupancy_confidence(row["csi1"])
            if conf < tau:
                row["csi1"] = None
            p, _ = A.fuse(_probs_evidence(row), "adaptive", engine.cfg)  # same label path as Engine.decide
            pred.append(UNKNOWN if p is None else int(np.argmax(p)))
        f1 = fast_macro_f1(y, pred)
        if f1 > best_f1+1e-12:
            best_tau, best_f1 = float(tau), f1
    return best_tau, best_f1


def fit_fold(engine, train):
    """All fold-specific parameters, derived from training windows only."""
    from sklearn.linear_model import LogisticRegression
    y = np.array([r["label"] for r in train])
    probs = _train_probs(engine, train)
    x = np.array([stack_features({sid: probs[sid][i] for sid in A.EXPERTS}) for i in range(len(y))])
    lr = LogisticRegression(C=1., max_iter=2000, random_state=SEED)
    lr.fit(x, y)
    tau, tau_train_f1 = tune_tau(engine, probs, y)
    F = np.array([r["f"]["csi1"] for r in train])
    center = np.median(F, axis=0)
    scale = F.std(axis=0)+1e-9
    d = [csi_distance(F[i], center, scale) for i in range(len(F))]
    thr = float(np.quantile(d, ENV_SHIFT_QUANTILE))
    return dict(lr=lr, tau=tau, tau_train_f1=tau_train_f1, csi_center=center, csi_scale=scale,
                csi_dist_threshold=thr, train_windows=len(y),
                train_csi_dist_median=float(np.median(d)), train_csi_dist_max=float(np.max(d)))


# ------------------------------------------------------------------ disagreement analysis

def disagreement_rows(records, folds):
    """Windows where CSI occupancy disagrees with the any-radar occupancy (nominal evidence only)."""
    out = []
    for rec in records:
        ex = rec["ev"]["experts"]
        if ex["csi1"]["p"] is None or any(ex[r]["p"] is None for r in A.RADARS):
            continue
        conf, csi_occ = csi_occupancy_confidence(ex["csi1"]["p"])
        csi_says = csi_occ >= .5
        radar_says = any(float(1-ex[r]["p"][0]) >= .5 for r in A.RADARS)
        if csi_says == radar_says:
            continue
        fold = folds[rec["block"]]
        truth = rec["label"] != 0
        d = rec["csi_dist"]
        out.append(dict(trial=rec["trial"], block=rec["block"], end_ns=rec["end_ns"],
                        label=CLASSES[rec["label"]], csi_p_occupied=csi_occ, csi_confidence=conf,
                        csi_says_occupied=csi_says, truth_occupied=truth, csi_correct=csi_says == truth,
                        csi_dist=d,
                        reliability_gate_would_reject=conf < fold["tau"],
                        env_shift_gate_would_reject=d > fold["csi_dist_threshold"]))
    return out


# ------------------------------------------------------------------ study

def run(recordings, deployment, out, reps=BOOT_REPS):
    import phantom_five_prelim as P7
    import phantom_wifi_benchmark as B
    from phantom_recording import sha
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    trials, excluded = P7.catalog(recordings)
    by_id = {t["recording_id"]: t for t in trials}
    rows = B.dataset(trials)
    blocks = sorted({r["block"] for r in rows})
    keys = [f"{v}@{s}" for v in VARIANTS for s in SCENARIOS]
    records, folds, splits = [], {}, []
    for held in blocks:
        train, test = B.partition(rows, held)
        engine, _ = A.load_engine(deployment, f"holdout-B{held:02d}")
        if engine.csi_variant != "dynamic":
            raise ValueError("Training-row features assume the dynamic CSI variant")
        if {r["trial"] for r in test} & set(engine.info.get("training_trials", [])):
            raise ValueError("Engine saw a held-out trial")
        fold = fit_fold(engine, train)
        folds[held] = fold
        splits.append(dict(held=held, train_trials=sorted({r["trial"] for r in train}),
                           test_trials=sorted({r["trial"] for r in test}), test_windows=len(test),
                           train_windows=len(train), tau=fold["tau"],
                           csi_dist_threshold=fold["csi_dist_threshold"]))
        for i, r in enumerate(test):
            ev, feats = W.window_evidence(engine, by_id[r["trial"]]["points"], r["end_ns"])
            if i == 0:  # prove window_evidence mirrors Engine.evidence for this fold
                check = engine.evidence(by_id[r["trial"]]["points"], r["end_ns"], mask=())
                for sid in A.EXPERTS:
                    p1, p2 = ev["experts"][sid]["p"], check["experts"][sid]["p"]
                    assert (p1 is None) == (p2 is None) and (p1 is None or np.allclose(p1, p2))
            rec = dict(block=held, trial=r["trial"], end_ns=r["end_ns"], label=r["label"],
                       ev=ev, feats=feats, pred={},
                       csi_dist=None if feats["csi1"] is None else
                       csi_distance(feats["csi1"], fold["csi_center"], fold["csi_scale"]))
            for sname, spec in SCENARIOS.items():
                sev = apply_scenario(ev, spec)
                for vname in VARIANTS:
                    rec["pred"][f"{vname}@{sname}"] = predict(vname, sev, feats, engine, fold)
            records.append(rec)
        print("held", held, "done", flush=True)

    y = np.array([r["label"] for r in records])
    clusters = np.array([r["trial"] for r in records])
    unknown = {k: sum(r["pred"][k] == UNKNOWN for r in records) for k in keys}
    # Missing evidence must map to UNKNOWN/degraded, never to EMPTY: feed every variant an
    # evidence bundle with no occupancy sensor at all and require UNKNOWN.
    template = next(r["ev"] for r in records)
    all_missing = drop_experts(template, A.EXPERTS)
    missing_decisions = {v: predict(v, all_missing, {}, engine, folds[blocks[0]]) for v in VARIANTS}
    unknown_check = dict(all_missing_decisions={v: ("UNKNOWN" if d == UNKNOWN else CLASSES[d])
                                                  for v, d in missing_decisions.items()},
                         unknown_on_labeled_windows={k: v for k, v in unknown.items() if v},
                         passed=all(d == UNKNOWN for d in missing_decisions.values()))
    if not unknown_check["passed"]:
        raise RuntimeError(f"Missing evidence mapped to a class instead of UNKNOWN: {unknown_check}")

    # UNKNOWN is a degraded outcome, never a class: count each UNKNOWN as an error in the metrics
    # (mapped to a wrong class) and report the counts separately.
    raw = {k: np.array([r["pred"][k] for r in records]) for k in keys}
    preds = {k: np.where(raw[k] == UNKNOWN, (y+1) % len(CLASSES), raw[k]) for k in keys}
    boot = cluster_bootstrap(y, clusters, preds, reps, SEED)
    fold_f1 = {k: {b: fast_macro_f1(y[[r["block"] == b for r in records]],
                                      preds[k][[r["block"] == b for r in records]])
                   for b in blocks} for k in keys}

    results = {}
    for k in keys:
        m = W.summarize(y, preds[k])
        m.update(macro_f1_ci95=ci(boot[k]), fold_macro_f1={f"B{b:02d}": v for b, v in fold_f1[k].items()},
                 unknown_windows=int((raw[k] == UNKNOWN).sum()))
        results[k] = m

    paired = {}
    for v in VARIANTS:
        if v == "deployed_adaptive":
            continue
        for s in SCENARIOS:
            k, base = f"{v}@{s}", f"deployed_adaptive@{s}"
            d = boot[k]-boot[base]
            paired[k] = dict(macro_f1_gain=float(fast_macro_f1(y, preds[k])-fast_macro_f1(y, preds[base])),
                             gain_ci95=ci(d),
                             fold_gain={f"B{b:02d}": fold_f1[k][b]-fold_f1[base][b] for b in blocks})

    disagreement = disagreement_rows(records, folds)
    dis_summary = dict(
        windows=len(disagreement), of=len(records),
        csi_correct=sum(r["csi_correct"] for r in disagreement),
        radar_correct=sum(not r["csi_correct"] for r in disagreement),
        csi_false_occupied=sum((not r["truth_occupied"]) and r["csi_says_occupied"] for r in disagreement),
        csi_false_vacant=sum(r["truth_occupied"] and not r["csi_says_occupied"] for r in disagreement),
        reliability_gate_rejects=sum(r["reliability_gate_would_reject"] for r in disagreement),
        reliability_gate_rejects_false_occupied=sum(
            r["reliability_gate_would_reject"] for r in disagreement
            if (not r["truth_occupied"]) and r["csi_says_occupied"]),
        env_shift_gate_rejects=sum(r["env_shift_gate_would_reject"] for r in disagreement),
        env_shift_gate_rejects_false_occupied=sum(
            r["env_shift_gate_would_reject"] for r in disagreement
            if (not r["truth_occupied"]) and r["csi_says_occupied"]),
    )
    for v in ("reliability_gated", "env_shift_gated"):
        dis_summary[f"{v}_rejects_on_all_windows"] = sum(
            r["pred"][f"{v}@nominal"] != r["pred"][f"deployed_adaptive@nominal"] for r in records)

    # Fidelity cross-check against ablation-01 stored results (same evidence/folds by construction).
    fidelity = {}
    abl = Path(__file__).resolve().parent/"experiments/wifi-research/20261129-ablation-01/results.json"
    if abl.exists():
        stored = json.loads(abl.read_text())["conditions_results"]
        expect = {"deployed_adaptive@nominal": "csi_dual_radar", "deployed_adaptive@radar1_dropped": "csi_radar2",
                  "deployed_adaptive@radar2_dropped": "csi_radar1", "deployed_adaptive@csi_dropped": "dual_radar",
                  "deployed_adaptive@both_radar_dropped": "csi_only"}
        for k, cond in expect.items():
            fidelity[k] = dict(ablation_condition=cond, ours=results[k]["macro_f1"],
                               ablation=stored[cond]["macro_f1"],
                               match=abs(results[k]["macro_f1"]-stored[cond]["macro_f1"]) < 1e-9)

    verdict = make_verdict(results, paired, fold_f1, dis_summary)

    # Post-hoc observations (NOT pre-registered, NOT adopted): patterns visible only after the fact.
    confs = [w["csi_confidence"] for w in disagreement]
    dists = [w["csi_dist"] for w in disagreement]
    post_hoc = dict(
        disagreement_confidence=dict(
            confidences=confs, max_confidence=max(confs) if confs else None,
            all_disagreement_windows_csi_wrong=bool(disagreement) and dis_summary["csi_correct"] == 0,
            hypothetical_gate_tau_0p75_would_reject=sum(c < .75 for c in confs), of=len(confs),
            note=("Every CSI/radar disagreement window had CSI occupancy confidence <= "
                  f"{max(confs):.2f} and CSI was wrong on all of them; a reliability gate at tau=0.75 "
                  "would have rejected exactly those votes. However, training-fold tuning selected "
                  "tau=0.50 (the grid floor: gating did not improve in-sample training-fold F1), so this "
                  "threshold is a post-hoc observation on 10 windows, not a validated rule.")),
        disagreement_distance=dict(
            distances=dists, max_distance=max(dists) if dists else None,
            thresholds={f"B{b:02d}": folds[b]["csi_dist_threshold"] for b in blocks},
            note=("Disagreement-window CSI feature distances (max "
                  f"{max(dists):.1f}) sit far inside the environment-shift thresholds (~10), so the "
                  "env-shift gate cannot see the false-occupied failure mode on this session.")),
        single_radar_point_gains=dict(
            note=("confidence_weighted and learned_late_fusion raise the single-radar failure scenarios "
                  "from 0.868/0.886 to 0.981/1.000 (occupancy FPR 0.333 -> 0.000) with nominal performance "
                  "unchanged, but the paired CI includes 0 and only fold B01 differs, so this does not meet "
                  "the adoption rule; it is a follow-up hypothesis for multi-session data.")))

    report = dict(
        schema="phantom-fusion-study-v1", status="EXPLORATORY_WITHIN_SESSION_OFFLINE",
        caveat=("Single session/room/person/placement; same 54 test windows (9 trials, 3 per class) and whole-block "
                "folds as run-02/run-03/ablation-01; deployed holdout-B0x engines. Degradation scenarios are "
                "synthetic transforms of the same evidence, not new hardware data. Learned-fusion and gate tuning "
                "used training folds only, but expert probabilities on training windows are in-sample (the experts "
                "were trained on them), so training-fit quality is optimistic; test windows were never used for tuning."),
        seed=SEED, bootstrap_reps=reps,
        bootstrap="Stratified cluster bootstrap: resample whole test trials with replacement within each class",
        python=platform.python_version(), code_sha256=sha(Path(__file__)),
        splits=splits, excluded_trials=excluded,
        variants=dict(VARIANT_DESCRIPTIONS),
        scenarios={s: dict(dropped=list(spec["dropped"]), degrade_csi=spec["degrade_csi"], note=spec["note"])
                   for s, spec in SCENARIOS.items()},
        csi_noise_model=dict(alpha=CSI_NOISE_ALPHA, q_bad=list(CSI_NOISE_Q_BAD),
                             basis=("Deterministic mixture toward a majority-occupied distribution, reproducing the "
                                    "false-occupied failure mode of the CSI expert seen in run-03 and ablation-01 "
                                    "(33% of EMPTY windows called occupied, errors leaning STATIONARY).")),
        gates=dict(reliability=dict(rule="reject CSI when max(P_occ, 1-P_occ) < tau", grid=list(TAU_GRID),
                                    tau_per_fold={f"B{b:02d}": folds[b]["tau"] for b in blocks},
                                    train_f1_at_tau={f"B{b:02d}": folds[b]["tau_train_f1"] for b in blocks}),
                   env_shift=dict(rule="reject CSI when standardized Euclidean distance of the CSI feature vector "
                                       "to the training median exceeds the training-distance quantile",
                                  quantile=ENV_SHIFT_QUANTILE,
                                  threshold_per_fold={f"B{b:02d}": folds[b]["csi_dist_threshold"] for b in blocks},
                                  train_dist_median={f"B{b:02d}": folds[b]["train_csi_dist_median"] for b in blocks})),
        results=results, paired_vs_deployed=paired,
        disagreement=dict(summary=dis_summary, windows=disagreement),
        unknown_check=unknown_check, fidelity_vs_ablation01=fidelity, verdict=verdict,
        post_hoc=post_hoc, runtime_s=time.time()-started)
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    plots(report, out)
    (out/"REPORT.md").write_text(render(report))
    print("runtime", round(report["runtime_s"], 1), "s", flush=True)
    return report


def make_verdict(results, paired, fold_f1, dis_summary):
    """Run-03 adoption rule on nominal PLUS no regression under the synthetic failure scenarios."""
    base_nominal = results["deployed_adaptive@nominal"]["macro_f1"]
    base_worst = min(results[f"deployed_adaptive@{s}"]["macro_f1"] for s in DEGRADATION)
    out = dict(deployed_nominal_f1=base_nominal, deployed_worst_degradation_f1=base_worst, variants={})
    for v in VARIANTS:
        if v == "deployed_adaptive":
            continue
        p = paired[f"{v}@nominal"]
        adoption = dict(gain_ge_0p05=p["macro_f1_gain"] >= .05,
                        ci_excludes_0=p["gain_ci95"][0] > 0 or p["gain_ci95"][1] < 0,
                        positive_all_folds=all(g > 0 for g in p["fold_gain"].values()))
        nominal_ok = results[f"{v}@nominal"]["macro_f1"] >= base_nominal-1e-9
        worst = min(results[f"{v}@{s}"]["macro_f1"] for s in DEGRADATION)
        per_scenario_gain = {s: paired[f"{v}@{s}"]["macro_f1_gain"] for s in DEGRADATION}
        improvements = {s: g for s, g in per_scenario_gain.items()
                        if paired[f"{v}@{s}"]["gain_ci95"][0] > 0}
        regressions = {s: g for s, g in per_scenario_gain.items()
                       if paired[f"{v}@{s}"]["gain_ci95"][1] < 0}
        out["variants"][v] = dict(
            nominal_gain=p["macro_f1_gain"], nominal_gain_ci95=p["gain_ci95"],
            nominal_rule=adoption, nominal_passes_run03_rule=all(adoption.values()),
            nominal_not_worse=nominal_ok, worst_degradation_f1=worst,
            degradation_gain_vs_deployed=per_scenario_gain,
            failure_improvements_ci_excluding_0=improvements, failure_regressions_ci_excluding_0=regressions,
            recommendation=("CANDIDATE_FOLLOW_UP" if nominal_ok and improvements and not regressions
                            else "NO_CHANGE"))
    adopted = [v for v, d in out["variants"].items() if d["nominal_passes_run03_rule"] and d["nominal_not_worse"]]
    out["deployed_adaptive_stays_default"] = not adopted
    out["note"] = ("No variant is adopted directly; the deployed adaptive fusion stays the default. "
                   "Variants that keep nominal performance and improve the worst failure scenario are follow-up "
                   "candidates only, pending validation on new (multi-session, cross-room) data.")
    return out


# ------------------------------------------------------------------------- plots

def plots(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = report["results"]
    data = np.array([[res[f"{v}@{s}"]["macro_f1"] for s in SCENARIOS] for v in VARIANTS])
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    im = ax.imshow(data, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(SCENARIOS)), list(SCENARIOS), rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(VARIANTS)), VARIANTS, fontsize=8)
    for i in range(len(VARIANTS)):
        for j in range(len(SCENARIOS)):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Macro F1 by fusion variant x scenario (54 test windows; degradations are synthetic)")
    fig.colorbar(im, ax=ax, label="macro F1")
    fig.tight_layout()
    fig.savefig(out/"variant-scenario-heatmap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    xs = np.arange(len(VARIANTS))
    width = .8/len(DEGRADATION)
    for k, s in enumerate(DEGRADATION):
        fpr = [res[f"{v}@{s}"]["occupancy_fpr"] for v in VARIANTS]
        fnr = [res[f"{v}@{s}"]["occupancy_fnr"] for v in VARIANTS]
        axes[0].bar(xs+(k-2)*width, fpr, width*.9, label=s, color=plt.cm.tab10(k))
        axes[1].bar(xs+(k-2)*width, fnr, width*.9, label=s, color=plt.cm.tab10(k))
    for ax, t in zip(axes, ("Occupancy FPR (EMPTY called occupied)", "Occupancy FNR (occupied called vacant)")):
        ax.set_xticks(xs, VARIANTS, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_title(t+" · synthetic failure scenarios", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out/"failure-scenario-occupancy-errors.png", dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------ report

def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    res = r["results"]
    lines = ["# Phase 7 (offline) fusion variants study, run fusion-01", "",
             f"Status: {r['status']}. {r['caveat']}", "",
             "Research question: when should Wi-Fi CSI evidence influence the final prediction, and when should it "
             "be rejected? Baseline is the deployed adaptive fusion (occupancy = any radar; CSI votes on activity "
             "only; single-radar CSI blindspot compensation). All degradations are SYNTHETIC transforms of the same "
             "54 labeled windows, not new hardware data.", "",
             "## Fidelity check vs ablation-01 (same evidence and folds, stored results)", ""]
    for k, v in r["fidelity_vs_ablation01"].items():
        lines.append(f"- {k}: ours {v['ours']:.3f} vs ablation-01 {v['ablation_condition']} {v['ablation']:.3f} "
                     f"-> {'MATCH' if v['match'] else 'MISMATCH'}")
    lines += ["", "## Variant x scenario (macro F1 [95% cluster-bootstrap CI])", "",
              "| variant | " + " | ".join(SCENARIOS) + " |", "|---|" + "---|"*len(SCENARIOS)]
    for v in VARIANTS:
        cells = [f"{res[f'{v}@{s}']['macro_f1']:.3f} [{f(res[f'{v}@{s}']['macro_f1_ci95'][0])}, "
                 f"{f(res[f'{v}@{s}']['macro_f1_ci95'][1])}]" for s in SCENARIOS]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines += ["", "Perfect scores are on 54 windows from 9 trials; CIs reflect trial resampling only (ceiling).", ""]
    for s in SCENARIOS:
        lines += [f"### {s} — {r['scenarios'][s]['note']}", "",
                  "| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            m = res[f"{v}@{s}"]
            if v == "deployed_adaptive":
                gain, fl = "-", "-"
            else:
                p = r["paired_vs_deployed"][f"{v}@{s}"]
                gain = f"{p['macro_f1_gain']:+.3f} [{p['gain_ci95'][0]:+.3f}, {p['gain_ci95'][1]:+.3f}]"
                fl = " ".join(f"{g:+.2f}" for g in p["fold_gain"].values())
            lines.append(f"| {v} | {f(m['accuracy'])} | {f(m['occupancy_accuracy'])} | {f(m['occupancy_fpr'])} | "
                         f"{f(m['occupancy_fnr'])} | {f(m['stationary_recall'])} | {m['unknown_windows']} | {gain} | {fl} |")
        lines.append("")
    lines += ["## Missing evidence must never become EMPTY", "",
              f"Every variant was fed an evidence bundle with ALL occupancy sensors missing: "
              + ", ".join(f"{v} -> {d}" for v, d in r["unknown_check"]["all_missing_decisions"].items()) + ".",
              f"UNKNOWN decisions on labeled windows: {r['unknown_check']['unknown_on_labeled_windows'] or 'none'} "
              "(each UNKNOWN is counted as an error in every metric above). "
              f"Check passed: {r['unknown_check']['passed']}.", ""]
    ds = r["disagreement"]["summary"]
    lines += ["## CSI vs radar disagreement analysis (nominal evidence)", "",
              f"CSI occupancy disagreed with the any-radar occupancy on {ds['windows']}/{ds['of']} test windows.",
              f"On those windows: CSI right {ds['csi_correct']}, radar right {ds['radar_correct']}.",
              f"CSI false-occupied (truth EMPTY, CSI said occupied): {ds['csi_false_occupied']}; "
              f"CSI false-vacant: {ds['csi_false_vacant']}.",
              f"Reliability gate (tau per fold {r['gates']['reliability']['tau_per_fold']}) would have rejected CSI on "
              f"{ds['reliability_gate_rejects']} of the disagreement windows, including "
              f"{ds['reliability_gate_rejects_false_occupied']} of the false-occupied ones.",
              f"Environment-shift gate (threshold per fold {r['gates']['env_shift']['threshold_per_fold']}) would have "
              f"rejected CSI on {ds['env_shift_gate_rejects']} disagreement windows, including "
              f"{ds['env_shift_gate_rejects_false_occupied']} of the false-occupied ones.",
              f"Windows where each gated variant's nominal decision differs from deployed (rejection cost): "
              f"reliability {ds['reliability_gated_rejects_on_all_windows']}, env-shift "
              f"{ds['env_shift_gated_rejects_on_all_windows']} of {ds['of']}.", "",
              "| trial | block | label | CSI P(occ) | CSI conf | CSI correct | reliability rejects | env-shift rejects |",
              "|---|---|---|---|---|---|---|---|"]
    for w in r["disagreement"]["windows"]:
        lines.append(f"| {w['trial']} | B{w['block']:02d} | {w['label']} | {w['csi_p_occupied']:.2f} | "
                     f"{w['csi_confidence']:.2f} | {w['csi_correct']} | {w['reliability_gate_would_reject']} | "
                     f"{w['env_shift_gate_would_reject']} |")
    lines += ["", "## CSI degradation noise model (synthetic)", "",
              f"{r['scenarios']['csi_degraded']['note']} {r['csi_noise_model']['basis']}", "",
              "## Verdict", "",
              f"Deployed adaptive: nominal macro F1 {r['verdict']['deployed_nominal_f1']:.3f}; worst synthetic "
              f"degradation {r['verdict']['deployed_worst_degradation_f1']:.3f}.", "",
              "| variant | nominal gain [95% CI] | passes run-03 rule | nominal not worse | worst degradation | "
              "failure improvements (CI excl. 0) | failure regressions | recommendation |", "|---|---|---|---|---|---|---|---|"]
    for v, d in r["verdict"]["variants"].items():
        lines.append(f"| {v} | {d['nominal_gain']:+.3f} [{d['nominal_gain_ci95'][0]:+.3f}, {d['nominal_gain_ci95'][1]:+.3f}] | "
                     f"{d['nominal_passes_run03_rule']} | {d['nominal_not_worse']} | {d['worst_degradation_f1']:.3f} | "
                     f"{d['failure_improvements_ci_excluding_0'] or 'none'} | "
                     f"{d['failure_regressions_ci_excluding_0'] or 'none'} | {d['recommendation']} |")
    ph = r["post_hoc"]
    lines += ["", f"Deployed adaptive fusion stays the default: {r['verdict']['deployed_adaptive_stays_default']}. "
                  f"{r['verdict']['note']}", "",
              "## Post-hoc observations (not pre-registered; NOT adopted)", "",
              f"- {ph['disagreement_confidence']['note']}",
              f"- {ph['disagreement_distance']['note']}",
              f"- {ph['single_radar_point_gains']['note']}", "",
              "## Limitations", "",
              "- Within-session: experts were trained on other blocks of this same visit/room/person/placement; "
              "results are optimistic relative to a new room, person or visit.",
              "- Degradation scenarios are synthetic transforms of clean evidence: a dropped radar here removes its "
              "probabilities but keeps everything else nominal, and the CSI noise model is an assumed mixture, not "
              "recorded interference.",
              "- Learned late fusion and gate thresholds were tuned on training folds only, but the experts' "
              "probabilities on those windows are in-sample, so the tuned parameters are optimistic.",
              "- 9 test trials (3 per class); cluster-bootstrap CIs cannot represent between-session variance.",
              "- Cross-room/bedroom: NOT MEASURED (bedroom recordings are unlabeled).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reps", type=int, default=BOOT_REPS)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output, a.reps)
