# Phase 3 (stationary-01): stationary presence vs empty room, CSI-only

Status: EXPLORATORY_WITHIN_SESSION. One visit, one room, one participant, 54 test windows from 9 trials, legacy 5 Hz Phase 7 session. Report only: nothing is deployed. CSI-only evidence throughout.

Identical 54 test windows, whole-block folds, deployed holdout-B0x experts and cluster bootstrap as improve-01/corr-01. All tuning (filter transitions/thresholds, adaptive quantile) used training folds only (inner leave-one-block-out); the held-out windows were scored exactly once for the pre-declared candidate list.

## 0. Pre-declared candidate list

- `subtle_channels_rf`
- `subtle_plus_corr_rf`
- `bayes_presence_filter`
- `hmm_2state`
- `adaptive_threshold_presence`

Presence-evidence channels (all gain-immune; long = trailing 30 s of the same trial, causal): `fv_0p5s`, `fv_1s`, `fv_4s`, `stft_slow_ratio`, `spec_entropy`, `pca_resid_energy`, `bg_dev`, `ac_strength`, `long_pca_resid`, `long_fv_1s`, `long_stft_slow_ratio`.
UNKNOWN degradation: per-window |llr| < log(3) (1.099) defers to corr_only_rf and never guesses EMPTY. Adoption rule: Identical to improve-01; evaluated vs baseline_deployed_rf and, in the same form, vs corr_only_rf.

## 1. Inner-LOBO tuning (training folds only)

| fold | bayes (p_stay, tau) | hmm p_stay | adaptive quantile |
|---|---|---|---|
| B01 | (0.95, 0.7) | 0.95 | 0.9 |
| B02 | (0.95, 0.9) | 0.95 | 0.9 |
| B03 | (0.95, 0.9) | 0.95 | 0.9 |

## 2. Held-out table (touched once)

| variant | macro F1 [95% CI] | gain vs deployed [CI] | gain vs corr_only [CI] | folds vs deployed | occ FPR | occ FNR | STATIONARY recall |
|---|---|---|---|---|---|---|---|
| baseline_deployed_rf | 0.773 [0.489, 0.923] | - | -0.112 [-0.392, +0.102] | - | 0.333 | 0.111 | 0.667 |
| corr_only_rf | 0.886 [0.734, 0.981] | +0.112 [-0.102, +0.392] | - | +0.30 +0.18 -0.06 | 0.056 | 0.028 | 0.722 |
| subtle_channels_rf | 0.716 [0.482, 0.889] | -0.057 [-0.168, +0.037] | -0.170 [-0.415, -0.018] | -0.07 +0.06 -0.11 | 0.444 | 0.139 | 0.611 |
| subtle_plus_corr_rf | 0.793 [0.512, 0.925] | +0.020 [-0.021, +0.059] | -0.093 [-0.362, +0.123] | +0.05 +0.06 -0.06 | 0.389 | 0.083 | 0.778 |
| bayes_presence_filter | 0.644 [0.400, 0.838] | -0.129 [-0.223, -0.054] | -0.242 [-0.508, +0.009] | -0.11 -0.27 -0.06 | 0.333 | 0.222 | 0.333 |
| hmm_2state | 0.644 [0.400, 0.838] | -0.129 [-0.223, -0.054] | -0.242 [-0.508, +0.009] | -0.11 -0.27 -0.06 | 0.333 | 0.222 | 0.333 |
| adaptive_threshold_presence | 0.617 [0.556, 0.750] | -0.157 [-0.350, +0.114] | -0.269 [-0.426, +0.016] | +0.30 -0.27 -0.39 | 0.000 | 0.333 | 0.111 |

## 3. The decisive table: per-block EMPTY recall / occupied fraction

| variant | B01 EMPTY recall | B02 | B03 | B01 occ. frac | B02 | B03 |
|---|---|---|---|---|---|---|
| adaptive_threshold_presence | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| baseline_deployed_rf | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| bayes_presence_filter | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| corr_only_rf | 1.000 | 1.000 | 0.833 | 0.000 | 0.000 | 0.167 |
| hmm_2state | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| subtle_channels_rf | 0.000 | 1.000 | 0.667 | 1.000 | 0.000 | 0.333 |
| subtle_plus_corr_rf | 0.000 | 1.000 | 0.833 | 1.000 | 0.000 | 0.167 |

## 4. Adoption verdicts (improve-01 rule, vs baseline_deployed_rf)

- corr_only_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails
- subtle_channels_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- subtle_plus_corr_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- bayes_presence_filter: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- hmm_2state: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- adaptive_threshold_presence: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails

Same rule form vs corr_only_rf:

- baseline_deployed_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- subtle_channels_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- subtle_plus_corr_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- bayes_presence_filter: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- hmm_2state: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- adaptive_threshold_presence: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails

## 5. B01 error-window disagreement (descriptive)

n deployed B01 EMPTY errors: 6. Median robust-z of the subtle channels vs training EMPTY (log1p):

| channel | z |
|---|---|
| fv_0p5s | -3.43 |
| fv_1s | -4.34 |
| fv_4s | -2.89 |
| stft_slow_ratio | +0.54 |
| spec_entropy | +0.00 |
| pca_resid_energy | -2.38 |
| bg_dev | -3.43 |
| ac_strength | -0.24 |
| long_pca_resid | -3.02 |
| long_fv_1s | -6.82 |
| long_stft_slow_ratio | -0.70 |

Reproduction check vs improve-01 corr_only_rf: macro F1 0.8856481481481482 vs 0.8856481481481482, occ FPR 0.05555555555555555 vs 0.05555555555555555, exact match True.

## 6. Analysis: does anything fix B01 without hurting occupied recall?

- **adaptive_threshold_presence is the only candidate that fixes the B01 empty-block failure** (B01 EMPTY recall 1.000, occupancy FPR 0.000) - the per-block self-referencing threshold absorbs the block drift exactly as designed. But it pays with occupied recall: STATIONARY recall 0.111, occupancy FNR 0.333. Against the block's own empty reference, a stationary person's subtle-motion score sits inside the empty reference distribution on almost every window. This is the temporal-01 coexistence finding reproduced on a new family: the one method that is stable on empty is blind to stationary presence.

- **The Bayesian filter and HMM inherit the B01 drift** (B01 EMPTY recall 0.000, occ FPR 0.333, identical to the deployed set): their emissions are fit on training-fold EMPTY, so the drifted block's EMPTY windows score closer to PRESENT and no temporal stickiness can undo a systematically shifted observation model. Temporal filtering over drifted observations does not fix drift; it only smooths it.

- **Where the subtle channels disagree with the deployed features on the B01 error windows** (section 5): the variance/residual channels (fv_1s z -4.3, bg_dev z -3.4, pca_resid z -2.4, long_fv_1s z -6.8) all move DOWN - the drifted block is *calmer* than training EMPTY, the same direction corr-01 measured for motion_index (z -4.69). The deployed RF confuses these windows with STATIONARY because stationary persons are themselves near-quiet at 5 Hz; the subtle channels land in exactly the same ambiguity (subtle_channels_rf B01 EMPTY recall 0.000), so they corroborate the mechanism rather than repair it.

- **Null-result assessment.** No candidate passes the adoption rule against either baseline, and the pattern of failures is informative: (i) self-referenced empty calibration CAN reject the drifted block perfectly, so the B01 failure is not irreducible - but the same reference absorbs stationary persons too; (ii) every candidate that preserves occupied recall keeps the B01 empty errors. The reading supported by this data is that a stationary person's CSI signature at the legacy 5 Hz rate (4 s windows, 20 packets, Nyquist 2.5 Hz, sub-0.5 Hz structure resolved only by the 30 s accumulation channels) is at or below this link's noise floor for EMPTY-vs-STATIONARY separation - distinguishing 'calmer-than-empty drift' from 'quiet person' needs the micro-motion bandwidth the legacy rate aliases away. The native 20 Hz E1 validation protocol (PHANTOM_HARDWARE_VALIDATION_PROTOCOL.md) is what resolves this: 4x packets per window, clean 0.05-2 Hz band structure in the window itself, and a labeled stationary-presence condition at the native rate, which is exactly the dimension this study could not score.


## Limitations

- Within-session, 54 windows from 9 trials; CIs resample trials only. All labeled windows are the legacy 5 Hz Phase 7 session (Nyquist 2.5 Hz); the 0.05-0.5 Hz slow channels are resolution-limited in a 4 s window, which is exactly what the 30 s accumulation channels test.
- The temporal estimators' corr fallback means their occupancy decisions are not independent of corr_only_rf; that is declared, and the per-block EMPTY table scores the delta directly.
- The adaptive threshold's per-block EMPTY reference mirrors improve-01's deployment-plausible empty calibration (transform-only, non-eval windows).
- Emissions are diagonal Gaussians on standardized log1p channels (11 channels, ~36 training windows per fold); correlation between channels is ignored by construction.
