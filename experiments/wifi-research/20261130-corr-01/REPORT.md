# Corr-only mechanism study, corr-01 (Phase 8)

Status: EXPLORATORY_WITHIN_SESSION. Same within-session limits as improve-01: one visit, one room, one participant, 54 test windows from 9 trials, legacy 5 Hz labeled session. Report only: nothing is deployed.

Identical 54 test windows, whole-block folds, deployed holdout-B0x experts and cluster bootstrap as improve-01. Mechanism/calibration/selection used training folds only; held-out windows were scored exactly once for the pre-declared comparisons below. Report only: nothing is deployed.

## 0. Pre-declared comparison set (declared before any held-out scoring)

- corr_only_rf
- corr_plus_phase_rf
- corr_plus_temporal_cv_rf
- corr_plus_fft_rf

Conditional rules (training-fold inner-LOBO only):

- best-two-groups: Add corr_plus_best_two_rf (corr + the two pair-groups with the highest mean inner-LOBO macro F1 gain over corr_only) IF AND ONLY IF at least one pair variant beats corr_only_rf inner-LOBO macro F1 by >= +0.01 in ALL THREE training folds.
- architectures: Carry corr logistic regression and/or corr HGB to the held-out set IF AND ONLY IF its inner-LOBO macro F1 beats the corr RF inner-LOBO macro F1 by >= +0.02 in ALL THREE training folds (hgb_main lost -0.204 in improve-01, so the bar is deliberately high).

Adoption rule: identical to improve-01 (gain >= +0.05 macro F1 vs baseline_deployed_rf, paired cluster-bootstrap CI excluding 0, positive in every fold).

## 1. Inner-LOBO selection (training folds only)

| candidate | groups | kind | mean inner macro F1 | per fold |
|---|---|---|---|---|
| corr_only_rf | corr | rf | 0.783 | 0.934 0.755 0.660 |
| corr_plus_phase_rf | corr+phase | rf | 0.586 | 0.904 0.515 0.339 |
| corr_plus_temporal_cv_rf | corr+temporal_cv | rf | 0.774 | 0.910 0.751 0.661 |
| corr_plus_fft_rf | corr+fft | rf | 0.836 | 0.904 0.906 0.698 |
| corr_logistic | corr | logistic | 0.710 | 0.847 0.800 0.485 |
| corr_hgb | corr | hgb | 0.748 | 0.912 0.723 0.608 |

- best-two-groups rule triggered: False
- corr_logistic carried to held-out: False (mean inner F1 0.710)
- corr_hgb carried to held-out: False (mean inner F1 0.748)

## 2. Mechanism: why corr features resist the B01 EMPTY drift

### 2a. Within-corr-group importance (macro F1 drop, mean over training folds)

| corr feature | importance |
|---|---|
| motion_index | 0.307 |
| diag1_mean | 0.016 |
| lag1_autocorr | 0.010 |
| offdiag_mean | 0.009 |
| share_abs_gt_0p5 | 0.003 |
| offdiag_abs_mean | 0.002 |
| top_eig_share | 0.001 |

### 2b. Drift z vs training EMPTY (median z of the held-out EMPTY windows; descriptive)

#### B01: 6/6 EMPTY windows are deployed errors

| feature | errors z (corr) | correct z (corr) |
|---|---|---|
| offdiag_mean | -1.34 | +nan |
| offdiag_abs_mean | -3.42 | +nan |
| diag1_mean | -4.89 | +nan |
| share_abs_gt_0p5 | -3.12 | +nan |
| top_eig_share | -3.96 | +nan |
| motion_index | -4.69 | +nan |
| lag1_autocorr | +0.08 | +nan |

Top deployed-feature z on the same error windows (links to improve-01's z-table):

| feature | errors z (deployed) | correct z (deployed) |
|---|---|---|
| norm_std_band5 | -5.97 | +nan |
| norm_std_band6 | -5.33 | +nan |
| motion_index | -4.69 | +nan |
| norm_std_band7 | -3.89 | +nan |
| norm_absdiff_band7 | -3.57 | +nan |
| norm_std_band1 | -3.48 | +nan |

#### B02: 0/6 EMPTY windows are deployed errors

| feature | errors z (corr) | correct z (corr) |
|---|---|---|
| offdiag_mean | +nan | +1.80 |
| offdiag_abs_mean | +nan | +0.91 |
| diag1_mean | +nan | +0.91 |
| share_abs_gt_0p5 | +nan | +0.98 |
| top_eig_share | +nan | +0.99 |
| motion_index | +nan | +0.92 |
| lag1_autocorr | +nan | -0.57 |

Top deployed-feature z on the same error windows (links to improve-01's z-table):

| feature | errors z (deployed) | correct z (deployed) |
|---|---|---|
| norm_std_band0 | +nan | +1.69 |
| norm_std_band1 | +nan | +0.42 |
| norm_std_band2 | +nan | +0.53 |
| norm_std_band3 | +nan | -0.40 |
| norm_std_band4 | +nan | +0.08 |
| norm_std_band5 | +nan | +1.26 |

#### B03: 0/6 EMPTY windows are deployed errors

| feature | errors z (corr) | correct z (corr) |
|---|---|---|
| offdiag_mean | +nan | +0.71 |
| offdiag_abs_mean | +nan | +0.72 |
| diag1_mean | +nan | +0.97 |
| share_abs_gt_0p5 | +nan | +0.76 |
| top_eig_share | +nan | +0.52 |
| motion_index | +nan | +1.32 |
| lag1_autocorr | +nan | -0.03 |

Top deployed-feature z on the same error windows (links to improve-01's z-table):

| feature | errors z (deployed) | correct z (deployed) |
|---|---|---|
| norm_std_band0 | +nan | +1.00 |
| norm_std_band1 | +nan | +0.68 |
| norm_std_band2 | +nan | +0.98 |
| norm_std_band3 | +nan | +0.38 |
| norm_std_band4 | +nan | +1.67 |
| norm_std_band5 | +nan | +1.12 |

### 2c. Invariance checks (synthetic windows)

Max relative feature change under synthetic gain scaling and subcarrier permutation:

#### occupancy_0

| group | gain sensitivity (max/median) | permutation sensitivity (max/median) |
|---|---|---|
| corr | 4.39e-14 / 2.87e-15 | 9.4 / 5.36e-15 |
| deployed | 4.39e-14 / 3.24e-16 | 0.214 / 0.122 |

Most permutation-sensitive deployed features: norm_absdiff_band3 0.21, norm_absdiff_band0 0.17, norm_absdiff_band7 0.16, norm_absdiff_band2 0.15

#### occupancy_0.6

| group | gain sensitivity (max/median) | permutation sensitivity (max/median) |
|---|---|---|
| corr | 2.15e-14 / 4.4e-16 | 1.65 / 2.15e-14 |
| deployed | 2.15e-14 / 2.63e-16 | 2.05 / 0.571 |

Most permutation-sensitive deployed features: norm_std_band4 2, norm_std_band3 1.8, norm_absdiff_band4 1.1, norm_std_band2 1.1

### 2d. Mechanism explanation

- The corr features are NOT drift-free: the B01 EMPTY error windows also sit at |z| ~ 1.3-4.9 in five of seven corr dimensions (section 2b). The protection is directional and structural, not absence of drift.
- Directional: the dominant corr feature by far is motion_index (within-group importance 0.307 vs <= 0.016 for the rest, section 2a). The B01 drift moves motion_index DOWN (z -4.69), i.e. the drifted block looks *calmer* than training EMPTY, so the drift pushes B01 EMPTY away from the occupied region, not into it. Consistent with this, corr_only_rf calls all 6 B01 EMPTY windows correctly (EMPTY recall 1.000 in section 3) and its remaining B01 errors are a benign STATIONARY-vs-WALKING split, not false occupancy.
- Structural: in the deployed set the same motion_index drop arrives together with sign-flipped norm_std/norm_absdiff band *levels* (z -3.5..-6.0, improve-01's table, reproduced in 2b), and the deployed RF's occupied vote leans on exactly those band levels (improve-01 permutation importance). The corr group omits band variance levels entirely and keeps only ratio-style co-movement summaries; the class-separating *direction* of those summaries (occupied -> higher off-diagonal correlation, lower lag-1 autocorrelation) is preserved when every subcarrier's variance is jointly rescaled, because each subcarrier's variance is divided out of the correlation coefficient.
- Invariance (2c): the corr group is exactly gain-invariant, and 6 of 7 corr features are exactly permutation-invariant (the exception is diag1_mean, which depends on subcarrier adjacency: max relative change 9.4 in the empty synthetic case). Deployed band features move up to ~2x under subcarrier permutation because banding is position-dependent, so a channel/band reallocation is an additional drift source the corr aggregates mostly ignore.

## 3. Per-block breakdown of corr_only_rf (held-out, from the declared pass)

| block | n | macro F1 | EMPTY recall | STATIONARY recall | WALKING recall | errors |
|---|---|---|---|---|---|---|
| B01 | 18 | 0.750 | 1.000 | 0.333 | 1.000 | 4 |
| B02 | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| B03 | 18 | 0.889 | 0.833 | 0.833 | 1.000 | 2 |

B01 misclassified windows:
- B01-02-STATIONARY-A01 end_ns 1115399876696916: true STATIONARY, predicted WALKING
- B01-02-STATIONARY-A01 end_ns 1115407876696916: true STATIONARY, predicted WALKING
- B01-02-STATIONARY-A01 end_ns 1115411876696916: true STATIONARY, predicted WALKING
- B01-02-STATIONARY-A01 end_ns 1115415876696916: true STATIONARY, predicted WALKING

B03 misclassified windows:
- B03-01-EMPTY-A01 end_ns 1118854370284833: true EMPTY, predicted STATIONARY
- B03-02-STATIONARY-A02 end_ns 1118987857502458: true STATIONARY, predicted EMPTY

## 4. Calibration (inner-LOBO, training folds only; input to fusion-gating hypothesis H2)

| model | ECE (5 bins) | bins (mean predicted -> empirical occupied) |
|---|---|---|
| corr_only_rf | 0.053 | 0.10->0.09 (n=47), 0.31->0.13 (n=76), 0.50->0.50 (n=26), 0.73->0.83 (n=54), 0.98->0.97 (n=211) |
| deployed_features_rf | 0.103 | 0.08->0.10 (n=42), 0.29->0.64 (n=39), 0.52->0.60 (n=85), 0.67->0.40 (n=80), 0.98->0.98 (n=168) |

See figures/calibration.png.

## 5. Pre-declared held-out comparisons (touched once)

Reproduction check vs improve-01 corr_only_rf: macro F1 0.886 vs 0.886, occ FPR 0.056 vs 0.056, exact match True.

| variant | macro F1 [95% CI] | gain vs baseline [CI] | folds | acc | occ FPR | occ FNR | STATIONARY recall |
|---|---|---|---|---|---|---|---|
| baseline_deployed_rf | 0.773 [0.489, 0.923] | - | - | 0.778 | 0.333 | 0.111 | 0.667 |
| corr_only_rf | 0.886 [0.734, 0.981] | +0.112 [-0.102, +0.392] | +0.30 +0.18 -0.06 | 0.889 | 0.056 | 0.028 | 0.722 |
| corr_plus_phase_rf | 0.733 [0.449, 0.926] | -0.040 [-0.204, +0.085] | -0.17 +0.12 -0.06 | 0.741 | 0.389 | 0.056 | 0.611 |
| corr_plus_temporal_cv_rf | 0.864 [0.734, 0.944] | +0.091 [-0.102, +0.380] | +0.30 +0.12 -0.06 | 0.870 | 0.056 | 0.056 | 0.667 |
| corr_plus_fft_rf | 0.926 [0.868, 0.981] | +0.152 [-0.017, +0.460] | +0.55 +0.06 -0.06 | 0.926 | 0.056 | 0.083 | 0.833 |

Adoption verdicts (improve-01 rule):

- corr_only_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails
- corr_plus_phase_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- corr_plus_temporal_cv_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails
- corr_plus_fft_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails

## 6. Session-stability blocker

BLOCKED: exactly one labeled session exists (the legacy 5 Hz Phase 7 session, 54 windows from 9 trials, one room, one participant). Stability-across-sessions cannot be estimated from one session: every fold here shares the room, placement and participant, so within-session block-to-block drift is the only drift observable. To resolve: collect labeled sessions per experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md (bedroom cohort, fixed placement, 2 EMPTY + 2 seated + 2 standing + 2 walking + 2 lying + 3 entry/exit trials per visit, repeated on a second day), which yields a second labeled session for a train-on-session-A / test-on-session-B evaluation of corr_only_rf vs the deployed features, plus the per-class shift table the plan specifies.

## Limitations

- Within-session, 54 windows from 9 trials; CIs resample trials only. All labeled windows are the legacy 5 Hz Phase 7 session.
- The drift z-table re-scores held-out EMPTY windows already reported by improve-01; it is descriptive and was not used for any selection.
- Permutation importance is in-sample on training windows (optimistic) and explains the vote only.
- eval-01 warns that repeated post-hoc combinations on the same 54 windows are multiple-comparison fishing; this study is the single pre-declared corr-focused follow-up to hypothesis H1, run once. Any further variant family needs new labeled data (section 6).
