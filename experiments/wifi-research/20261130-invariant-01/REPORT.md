# Phase 5 (invariant-01): environment-invariant CSI representations

Status: UNSUPERVISED_FEATURE_SHIFT_ONLY. Bedroom data is unlabeled; labeled cross-room accuracy is NOT MEASURED and not attempted. All numbers are feature-distribution shift or radar weak-label correlations, never classification.

## 1. Headline: shift reduction vs motion-signal retention

Shift = median |standardized mean shift| of original-room EMPTY vs bedroom windows (adapt-01 machinery). Dispersion = median per-feature std ratio on source EMPTY (<<1 means the transform fakes stability by collapsing spread). Retention = Spearman of the transformed bedroom motion index vs radar2 moving energy (weak label).

| transform | family | fit | median |shift| | max |shift| | median KS | dispersion | retention radar2 | retention radar1 |
|---|---|---|---|---|---|---|---|---|---|
| identity | feature | none | 3.41 | 28.32 | 0.67 | 1.00 | 0.65 | 0.44 |
| rank_source | feature | source_only | 1.19 | 1.69 | 0.65 | 2.73 | 0.44 | 0.24 |
| rank_perroom | feature | source+target_stats | 0.02 | 1.00 | 0.02 | 2.73 | 0.65 | 0.44 |
| robust_source | feature | source_only | 3.41 | 28.32 | 0.67 | 6.14 | 0.65 | 0.44 |
| robust_perroom | feature | source+target_stats | 0.45 | 1.48 | 0.34 | 6.14 | 0.65 | 0.44 |
| coral_source | feature | source_only | 18.47 | 115.22 | 0.71 | 6.48 | 0.66 | 0.49 |
| coral_perroom | feature | source+target_stats | 0.00 | 0.00 | 0.17 | 3.06 | 0.65 | 0.44 |
| corr_only | subset | none | 1.44 | 28.07 | 0.53 | 1.00 | 0.65 | 0.44 |
| temporal_diff | raw | source_only_refit | 1.51 | 13.40 | 0.36 | 1.57 | -0.52 | -0.33 |
| subcarrier_norm | raw | source_only_refit | 6.07 | 27.54 | 0.59 | 0.96 | -0.54 | -0.26 |
| ratio | raw | source_only_refit | 3.72 | 28.32 | 0.67 | 1.00 | 0.65 | 0.44 |
| pca_residual | raw | source_only_refit | 3.72 | 21.70 | 0.47 | 0.96 | -0.51 | -0.27 |

See figures/shift-vs-retention.png and figures/group-shift-by-transform.png.

## 2. Per-group shift under each transform (the room-absolute groups)

| transform | amp | bg | corr | fft | norm | pca | phase | var |
|---|---|---|---|---|---|---|---|---|
| identity | 6.10 | 1.34 | 1.44 | 2.41 | 0.87 | 3.30 | 13.29 | 14.61 |
| rank_source | 1.10 | 0.96 | 0.88 | 0.98 | 0.76 | 1.05 | 1.26 | 1.41 |
| rank_perroom | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| robust_source | 6.10 | 1.34 | 1.44 | 2.41 | 0.87 | 3.30 | 13.29 | 14.61 |
| robust_perroom | 0.28 | 0.27 | 0.18 | 0.08 | 0.64 | 0.06 | 1.06 | 0.88 |
| coral_source | 2.91 | 37.17 | 2.77 | 2.11 | 31.72 | 3.28 | 29.16 | 49.20 |
| coral_perroom | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| corr_only | NA | NA | 1.44 | NA | NA | NA | NA | NA |
| temporal_diff | 1.03 | 2.42 | 2.82 | 0.50 | 0.70 | 0.52 | 9.43 | 2.76 |
| subcarrier_norm | 6.10 | 10.81 | 1.97 | 2.70 | 1.45 | 1.99 | 13.29 | 14.50 |
| ratio | 8.98 | 1.34 | 1.44 | 2.41 | 0.87 | 3.30 | 13.29 | 14.61 |
| pca_residual | 1.68 | 3.84 | 1.38 | 1.50 | NA | 1.45 | 13.29 | 7.22 |

## 3. Perturbation battery (shift between clean and perturbed SOURCE EMPTY)

Analytical expectations: per-packet gain removal makes every raw transform's normalized amplitude invariant to gain step/drift by construction except where the transform re-injects level (temporal_diff differencs raw gain); pca_residual removes a rank-1 common mode by construction; feature-space transforms see whatever the perturbed features do (no invariance claim).

| transform | perturbation | median |shift| | max |shift| | median KS |
|---|---|---|---|---|
| identity_raw | gain_step | 0.00 | 0.00 | 0.01 |
| identity_raw | gain_drift | 0.00 | 1.69 | 0.01 |
| identity_raw | common_mode | 0.13 | 3.28 | 0.30 |
| temporal_diff | gain_step | 0.18 | 3.44 | 0.01 |
| temporal_diff | gain_drift | 0.08 | 1.19 | 0.09 |
| temporal_diff | common_mode | 0.02 | 0.18 | 0.06 |
| subcarrier_norm | gain_step | 0.00 | 0.00 | 0.01 |
| subcarrier_norm | gain_drift | 0.00 | 1.69 | 0.03 |
| subcarrier_norm | common_mode | 0.44 | 3.76 | 0.28 |
| ratio | gain_step | 0.00 | 0.00 | 0.01 |
| ratio | gain_drift | 0.00 | 0.00 | 0.01 |
| ratio | common_mode | 0.13 | 3.28 | 0.28 |
| pca_residual | gain_step | 0.00 | 0.00 | 0.01 |
| pca_residual | gain_drift | 0.00 | 1.61 | 0.01 |
| pca_residual | common_mode | 0.13 | 1.01 | 0.12 |

## 4. Per-transform verdicts

- **ratio is analytically identical to the deployed gain normalization.** After the per-packet mean division inside base_features, (a/a_ref)/mean(a/a_ref) == a/mean(a) exactly (verified to 1e-16): the reference-carrier factor is constant across subcarriers within a packet and cancels. Its var/corr/fft/pca/bg/phase shifts equal identity's to machine precision; only the amp group moves (6.10 -> 8.98, worse). Ratio features add nothing on top of gain normalization.
- **rank_source is the strongest SOURCE-ONLY shift reducer (median 3.41 -> 1.19, max 28.3 -> 1.7; var 14.6 -> 1.4, phase 13.3 -> 1.3) but it DESTROYS motion sensitivity on the shifted features: bedroom motion-index values sit almost entirely above the source-room ECDF range (bedroom median 0.030 vs source EMPTY p95 0.013), so they map to ~1.0 with massive ties and the radar2 Spearman collapses 0.654 -> 0.436 (ties, not sign flip). Bounded shift, bought with saturation: rejected as a motion-preserving representation; acceptable only for diagnostics.
- **temporal_diff is the best source-only motion-preserving reducer**: median 3.41 -> 1.51, KS 0.67 -> 0.36, var 14.6 -> 2.8, amp 6.1 -> 1.0, fft/pca collapse; phase only 13.3 -> 9.4. Motion rank vs radar2 is RETAINED in magnitude but INVERTED (-0.52): differencing turns level into change, so the index anti-correlates with radar moving energy. Usable if the sign convention is fixed per representation; dispersion 1.57 (mild spread amplification, not collapse).
- **pca_residual halves the var shift (14.6 -> 7.2) and cuts amp/corr/fft/pca, but leaves phase untouched (13.29) and median shift roughly unchanged (3.72) while inverting the motion index (-0.51). It is the best perturbation citizen (all three battery rows <= 0.13) but not a room-shift cure on this pair.
- **subcarrier_norm fails**: median shift worsens (6.07), bg worsens 1.3 -> 10.8 (re-referencing per window re-injects window-level shape spread), var/phase untouched, motion inverted. Rejected.
- **robust_source is a per-feature affine map: shift and KS are exactly identity's** (standardized shift is scale-invariant). Only the per-room variant moves numbers. No source-only value.
- **coral_source EXPLODES the shift (median 18.5, max 115; var 49, phase 29, bg 37)**: whitening with source covariance amplifies directions where the source EMPTY variance is near zero, and the bedroom differs most exactly there. Honest negative: source-only second-moment alignment is worse than nothing on small reference samples (69 windows, 70 features).
- **Per-room target-statistics variants (rank_perroom 0.02, robust_perroom 0.45, coral_perroom 0.00 by construction) collapse the shift but are UNSUPERVISED RECALIBRATION, not invariance: they consume bedroom statistics, are exactly as vulnerable as adapt-01's per-room normalization to a contaminated 'empty' capture, and coral_perroom's zero is definitional (first two moments matched; KS 0.17 shows non-Gaussian shape differences survive). Monotone per-room variants keep within-bedroom motion rank (0.654) by construction.
- **corr_only (median 1.44, KS 0.54) keeps the full motion correlation (0.654) at the lowest source-only shift among representation subsets, but its max shift is still 28 (corr:motion_index itself is the shifted feature). Consistent with improve-01/corr-01 block-drift evidence; a robustness anchor, not an invariant.

## 5. Are the var/phase shifts reducible without labels?

var: yes, partially, at a price. rank_source (1.4) and temporal_diff (2.8) reduce it by an order of magnitude source-only, and pca_residual halves it (7.2). But every source-only reducer either saturates the motion ordering (rank) or inverts/retains it only in magnitude (temporal_diff, pca_residual). phase: NO tested source-only transform reduces it below 9.4 (temporal_diff); pca_residual/subcarrier_norm/ratio leave it at 13.29 because sanitized-phase statistics are already level-free and their cross-room difference is genuine multipath geometry, not gain. The phase shift is a physical difference between the rooms' channels; removing it requires either per-room phase references (calibration) or labels to verify the removal did not discard motion. On this evidence the phase-group shift is IRREDUCIBLE without labels.

## 6. Heavy-learning methods: not justified here

Domain-adversarial (DANN), contrastive and self-supervised representation learning all require either (a) labeled source + enough unlabeled target data to fit a deep encoder without the domain classifier memorizing ~500 windows, or (b) augmentation invariances we cannot verify on unlabeled data. With 437 overlapping (1 s hop, 4 s window => ~50 independent) bedroom windows, a learned encoder's capacity dwarfs the effective sample size; the domain head would fit room idiosyncrasies, and there is no label-free way to detect that it also discarded motion. The simple transforms above are parameterized by construction (rank, covariance, ratios), so their failure modes are auditable. Rejected, not implemented.

## 7. Assumptions and limits

- Bedroom baseline is operator-reported empty/sealed, unlabeled; not independently verified.
- Radar moving energy is a weak label (motion, not stationary presence), not ground truth.
- Per-room variants (rank_perroom, robust_perroom, coral_perroom) use unlabeled bedroom target statistics; that is unsupervised adaptation, reported separately from source-only fits.
- Raw-space transforms refit the FoldTransform on transformed source windows (same protocol as adapt-01's before condition, in the new representation).
- Windows overlap (1 s hop); shift statistics are over overlapping windows.
- Same recordings as adapt-01/crossroom-01; the live acquisition (live20) was NOT read.
- CORAL per-room matches first two moments by construction; its shift collapse is partly definitional and is reported alongside the dispersion and KS columns.

## 8. What remains blocked

- Labeled bedroom evaluation (TRIAL_PLAN.md in 20261130-crossroom-01): every number here is distribution shift, not accuracy.
- Whether ANY representation preserves the RF decision boundary cross-room requires labels; distribution alignment cannot detect a room where occupied looks like the original room's empty (adapt-01 explicit limit, unchanged).
- Protocol E1/E6 hardware experiments remain outstanding.
