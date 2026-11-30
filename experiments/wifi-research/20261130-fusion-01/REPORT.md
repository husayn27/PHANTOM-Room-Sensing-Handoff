# Phase 7 (offline) fusion variants study, run fusion-01

Status: EXPLORATORY_WITHIN_SESSION_OFFLINE. Single session/room/person/placement; same 54 test windows (9 trials, 3 per class) and whole-block folds as run-02/run-03/ablation-01; deployed holdout-B0x engines. Degradation scenarios are synthetic transforms of the same evidence, not new hardware data. Learned-fusion and gate tuning used training folds only, but expert probabilities on training windows are in-sample (the experts were trained on them), so training-fit quality is optimistic; test windows were never used for tuning.

Research question: when should Wi-Fi CSI evidence influence the final prediction, and when should it be rejected? Baseline is the deployed adaptive fusion (occupancy = any radar; CSI votes on activity only; single-radar CSI blindspot compensation). All degradations are SYNTHETIC transforms of the same 54 labeled windows, not new hardware data.

## Fidelity check vs ablation-01 (same evidence and folds, stored results)

- deployed_adaptive@nominal: ours 1.000 vs ablation-01 csi_dual_radar 1.000 -> MATCH
- deployed_adaptive@radar1_dropped: ours 0.868 vs ablation-01 csi_radar2 0.868 -> MATCH
- deployed_adaptive@radar2_dropped: ours 0.886 vs ablation-01 csi_radar1 0.886 -> MATCH
- deployed_adaptive@csi_dropped: ours 1.000 vs ablation-01 dual_radar 1.000 -> MATCH
- deployed_adaptive@both_radar_dropped: ours 0.773 vs ablation-01 csi_only 0.773 -> MATCH

## Variant x scenario (macro F1 [95% cluster-bootstrap CI])

| variant | nominal | radar1_dropped | radar2_dropped | both_radar_dropped | csi_dropped | csi_degraded |
|---|---|---|---|---|---|---|
| deployed_adaptive | 1.000 [1.000, 1.000] | 0.868 [0.547, 1.000] | 0.886 [0.556, 1.000] | 0.773 [0.489, 0.923] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| confidence_weighted | 1.000 [1.000, 1.000] | 0.981 [0.944, 1.000] | 1.000 [1.000, 1.000] | 0.773 [0.489, 0.923] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| learned_late_fusion | 1.000 [1.000, 1.000] | 0.981 [0.944, 1.000] | 1.000 [1.000, 1.000] | 0.773 [0.489, 0.923] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| reliability_gated | 1.000 [1.000, 1.000] | 0.868 [0.547, 1.000] | 0.886 [0.556, 1.000] | 0.773 [0.489, 0.923] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| env_shift_gated | 1.000 [1.000, 1.000] | 0.868 [0.547, 1.000] | 0.886 [0.556, 1.000] | 0.690 [0.424, 0.904] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

Perfect scores are on 54 windows from 9 trials; CIs reflect trial resampling only (ceiling).

### nominal — Unmodified evidence, identical windows as ablation-01.

| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |
|---|---|---|---|---|---|---|---|---|
| deployed_adaptive | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | - | - |
| confidence_weighted | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| learned_late_fusion | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| reliability_gated | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| env_shift_gated | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |

### radar1_dropped — Synthetic: radar1 expert treated as unavailable (single-radar + CSI blindspot case).

| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |
|---|---|---|---|---|---|---|---|---|
| deployed_adaptive | 0.870 | 0.870 | 0.333 | 0.028 | 0.944 | 0 | - | - |
| confidence_weighted | 0.981 | 0.981 | 0.000 | 0.028 | 0.944 | 0 | +0.114 [+0.000, +0.434] | +0.44 +0.00 +0.00 |
| learned_late_fusion | 0.981 | 0.981 | 0.000 | 0.028 | 0.944 | 0 | +0.114 [+0.000, +0.434] | +0.44 +0.00 +0.00 |
| reliability_gated | 0.870 | 0.870 | 0.333 | 0.028 | 0.944 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| env_shift_gated | 0.870 | 0.870 | 0.333 | 0.028 | 0.944 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |

### radar2_dropped — Synthetic: radar2 expert treated as unavailable.

| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |
|---|---|---|---|---|---|---|---|---|
| deployed_adaptive | 0.889 | 0.889 | 0.333 | 0.000 | 1.000 | 0 | - | - |
| confidence_weighted | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.114 [+0.000, +0.444] | +0.44 +0.00 +0.00 |
| learned_late_fusion | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.114 [+0.000, +0.444] | +0.44 +0.00 +0.00 |
| reliability_gated | 0.889 | 0.889 | 0.333 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| env_shift_gated | 0.889 | 0.889 | 0.333 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |

### both_radar_dropped — Synthetic: CSI-only fallback (no radar available).

| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |
|---|---|---|---|---|---|---|---|---|
| deployed_adaptive | 0.778 | 0.815 | 0.333 | 0.111 | 0.667 | 0 | - | - |
| confidence_weighted | 0.778 | 0.815 | 0.333 | 0.111 | 0.667 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| learned_late_fusion | 0.778 | 0.815 | 0.333 | 0.111 | 0.667 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| reliability_gated | 0.778 | 0.815 | 0.333 | 0.111 | 0.667 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| env_shift_gated | 0.685 | 0.722 | 0.333 | 0.250 | 0.667 | 5 | -0.083 [-0.295, +0.000] | -0.21 +0.00 +0.00 |

### csi_dropped — Synthetic: radar-only (dual radar, no CSI).

| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |
|---|---|---|---|---|---|---|---|---|
| deployed_adaptive | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | - | - |
| confidence_weighted | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| learned_late_fusion | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| reliability_gated | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| env_shift_gated | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |

### csi_degraded — Synthetic: CSI probabilities mixed toward the false-occupied mode: p' = 0.4*p + 0.6*(0.45, 0.4, 0.15).

| variant | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | UNKNOWNs | gain vs deployed [95% CI] | folds |
|---|---|---|---|---|---|---|---|---|
| deployed_adaptive | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | - | - |
| confidence_weighted | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| learned_late_fusion | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| reliability_gated | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| env_shift_gated | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |

## Missing evidence must never become EMPTY

Every variant was fed an evidence bundle with ALL occupancy sensors missing: deployed_adaptive -> UNKNOWN, confidence_weighted -> UNKNOWN, learned_late_fusion -> UNKNOWN, reliability_gated -> UNKNOWN, env_shift_gated -> UNKNOWN.
UNKNOWN decisions on labeled windows: {'env_shift_gated@both_radar_dropped': 5} (each UNKNOWN is counted as an error in every metric above). Check passed: True.

## CSI vs radar disagreement analysis (nominal evidence)

CSI occupancy disagreed with the any-radar occupancy on 10/54 test windows.
On those windows: CSI right 0, radar right 10.
CSI false-occupied (truth EMPTY, CSI said occupied): 6; CSI false-vacant: 4.
Reliability gate (tau per fold {'B01': 0.5, 'B02': 0.5, 'B03': 0.5}) would have rejected CSI on 0 of the disagreement windows, including 0 of the false-occupied ones.
Environment-shift gate (threshold per fold {'B01': 9.942742536751814, 'B02': 10.785816097921014, 'B03': 10.587242042823124}) would have rejected CSI on 0 disagreement windows, including 0 of the false-occupied ones.
Windows where each gated variant's nominal decision differs from deployed (rejection cost): reliability 0, env-shift 0 of 54.

| trial | block | label | CSI P(occ) | CSI conf | CSI correct | reliability rejects | env-shift rejects |
|---|---|---|---|---|---|---|---|
| B01-01-EMPTY-A01 | B01 | EMPTY | 0.63 | 0.63 | False | False | False |
| B01-01-EMPTY-A01 | B01 | EMPTY | 0.59 | 0.59 | False | False | False |
| B01-01-EMPTY-A01 | B01 | EMPTY | 0.64 | 0.64 | False | False | False |
| B01-01-EMPTY-A01 | B01 | EMPTY | 0.60 | 0.60 | False | False | False |
| B01-01-EMPTY-A01 | B01 | EMPTY | 0.61 | 0.61 | False | False | False |
| B01-01-EMPTY-A01 | B01 | EMPTY | 0.71 | 0.71 | False | False | False |
| B02-02-STATIONARY-A01 | B02 | STATIONARY | 0.45 | 0.55 | False | False | False |
| B02-02-STATIONARY-A01 | B02 | STATIONARY | 0.43 | 0.57 | False | False | False |
| B02-02-STATIONARY-A01 | B02 | STATIONARY | 0.40 | 0.60 | False | False | False |
| B03-02-STATIONARY-A02 | B03 | STATIONARY | 0.36 | 0.64 | False | False | False |

## CSI degradation noise model (synthetic)

Synthetic: CSI probabilities mixed toward the false-occupied mode: p' = 0.4*p + 0.6*(0.45, 0.4, 0.15). Deterministic mixture toward a majority-occupied distribution, reproducing the false-occupied failure mode of the CSI expert seen in run-03 and ablation-01 (33% of EMPTY windows called occupied, errors leaning STATIONARY).

## Verdict

Deployed adaptive: nominal macro F1 1.000; worst synthetic degradation 0.773.

| variant | nominal gain [95% CI] | passes run-03 rule | nominal not worse | worst degradation | failure improvements (CI excl. 0) | failure regressions | recommendation |
|---|---|---|---|---|---|---|---|
| confidence_weighted | +0.000 [+0.000, +0.000] | False | True | 0.773 | none | none | NO_CHANGE |
| learned_late_fusion | +0.000 [+0.000, +0.000] | False | True | 0.773 | none | none | NO_CHANGE |
| reliability_gated | +0.000 [+0.000, +0.000] | False | True | 0.773 | none | none | NO_CHANGE |
| env_shift_gated | +0.000 [+0.000, +0.000] | False | True | 0.690 | none | none | NO_CHANGE |

Deployed adaptive fusion stays the default: True. No variant is adopted directly; the deployed adaptive fusion stays the default. Variants that keep nominal performance and improve the worst failure scenario are follow-up candidates only, pending validation on new (multi-session, cross-room) data.

## Post-hoc observations (not pre-registered; NOT adopted)

- Every CSI/radar disagreement window had CSI occupancy confidence <= 0.71 and CSI was wrong on all of them; a reliability gate at tau=0.75 would have rejected exactly those votes. However, training-fold tuning selected tau=0.50 (the grid floor: gating did not improve in-sample training-fold F1), so this threshold is a post-hoc observation on 10 windows, not a validated rule.
- Disagreement-window CSI feature distances (max 1.6) sit far inside the environment-shift thresholds (~10), so the env-shift gate cannot see the false-occupied failure mode on this session.
- confidence_weighted and learned_late_fusion raise the single-radar failure scenarios from 0.868/0.886 to 0.981/1.000 (occupancy FPR 0.333 -> 0.000) with nominal performance unchanged, but the paired CI includes 0 and only fold B01 differs, so this does not meet the adoption rule; it is a follow-up hypothesis for multi-session data.

## Limitations

- Within-session: experts were trained on other blocks of this same visit/room/person/placement; results are optimistic relative to a new room, person or visit.
- Degradation scenarios are synthetic transforms of clean evidence: a dropped radar here removes its probabilities but keeps everything else nominal, and the CSI noise model is an assumed mixture, not recorded interference.
- Learned late fusion and gate thresholds were tuned on training folds only, but the experts' probabilities on those windows are in-sample, so the tuned parameters are optimistic.
- 9 test trials (3 per class); cluster-bootstrap CIs cannot represent between-session variance.
- Cross-room/bedroom: NOT MEASURED (bedroom recordings are unlabeled).
