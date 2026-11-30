# CSI-only root-cause and targeted variants, improve-01

Status: EXPLORATORY_WITHIN_SESSION. Same within-session limits as run-03/ablation-01: one visit, one room, one participant, 54 test windows from 9 trials. The labeled data is the legacy 5 Hz Phase 7 session; native 20 Hz labeled data does not exist. Report only: no deployed model is replaced.

Identical 54 test windows and whole-block folds as run-02/run-03; deployed holdout-B0x experts; cluster bootstrap identical to run-03. Tuning (threshold, class weight, hysteresis) used training folds only (inner leave-one-block-out); held-out windows were scored once. Report only: nothing is deployed.

## 1. Diagnosis: empty-room false-occupied (deployed CSI expert, FPR 0.333)

- 6/18 held-out EMPTY windows are called occupied.

Confusion breakdown by EMPTY trial:

| trial | block | windows | false occupied | called STATIONARY | called WALKING | mean P(EMPTY) | min P(EMPTY) |
|---|---|---|---|---|---|---|---|
| B01-01-EMPTY-A01 | B01 | 6 | 6 | 6 | 0 | 0.37 | 0.29 |
| B02-01-EMPTY-A01 | B02 | 6 | 0 | 0 | 0 | 0.91 | 0.83 |
| B03-01-EMPTY-A01 | B03 | 6 | 0 | 0 | 0 | 0.78 | 0.56 |

Findings:
- 6/6 false-occupied errors are called STATIONARY and 0/6 WALKING, so the failure is primarily EMPTY-vs-STATIONARY confusion, not motion leakage from the WALKING class.
- Only 17% of error windows have P(EMPTY) within 0.1 of the 0.5 threshold (median 0.38): these are confident misclassifications of a whole block, not borderline votes, so threshold retuning alone cannot fix the errors without sacrificing occupied recall.
- Error windows sit far from the training EMPTY distribution (top |median z|: norm_std_band5 -6.0, norm_std_band6 -5.3, motion_index -4.7), i.e. within-room block-to-block EMPTY drift, not a normalization bug: the deployed features are already gain-normalized, and the shift is in the correlation/variance structure.
- The occupied vote is driven by motion_index (drop 0.032), norm_std_band3 (drop 0.005), norm_absdiff_band4 (drop 0.002).

Permutation importance (occupied vote, training folds):

| feature | accuracy drop |
|---|---|
| motion_index | 0.032 |
| norm_std_band3 | 0.005 |
| norm_absdiff_band4 | 0.002 |
| norm_absdiff_band3 | 0.001 |
| amplitude_temporal_cv_mean | 0.001 |
| norm_std_band0 | 0.000 |
| norm_std_band1 | 0.000 |
| norm_std_band2 | 0.000 |

Error-window shift vs training EMPTY (median z over all 20 deployed features; top |z| shown):

| feature | errors z | correct-empty z |
|---|---|---|
| norm_std_band5 | -5.97 | +1.18 |
| norm_std_band6 | -5.33 | +1.14 |
| motion_index | -4.69 | +1.07 |
| norm_std_band7 | -3.89 | +1.28 |
| norm_absdiff_band7 | -3.57 | +1.01 |
| norm_std_band1 | -3.48 | +0.61 |

## 2. Diagnosis: exit lag (ENTRY_EXIT trials, planned exit cue at 30 s)

### B02-05-ENTRY_EXIT-A01 (block B02)

Posterior decay (4 s deployed): P(occ) at cue 0.35, +4 s 0.98, +8 s 1.00, min 0.04; first instantaneous dip below 0.5 at 0.0 s, sustained VACANT at 12.8 s.

| manipulation | setting | exit latency |
|---|---|---|
| causal window (retrained, thr .5, no smoothing) | 2s | 14.4 s |
| causal window (retrained, thr .5, no smoothing) | 4s | 12.8 s |
| causal window (retrained, thr .5, no smoothing) | 8s | 16.8 s |
| EWMA smoothing (4 s, thr .5) | halflife_0s | 12.8 s |
| EWMA smoothing (4 s, thr .5) | halflife_0.8s | 14.0 s |
| EWMA smoothing (4 s, thr .5) | halflife_1.6s | 15.2 s |
| EWMA smoothing (4 s, thr .5) | halflife_3.2s | 16.8 s |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.30 | 15.2 s |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.40 | 14.8 s |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.50 | 12.8 s |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.60 | 12.8 s |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.70 | 12.8 s |

### B03-05-ENTRY_EXIT-A01 (block B03)

Posterior decay (4 s deployed): P(occ) at cue 0.79, +4 s 0.98, +8 s 0.77, min 0.34; first instantaneous dip below 0.5 at 16.8 s, sustained VACANT at not detected.

| manipulation | setting | exit latency |
|---|---|---|
| causal window (retrained, thr .5, no smoothing) | 2s | 14.0 s |
| causal window (retrained, thr .5, no smoothing) | 4s | not detected |
| causal window (retrained, thr .5, no smoothing) | 8s | not detected |
| EWMA smoothing (4 s, thr .5) | halflife_0s | not detected |
| EWMA smoothing (4 s, thr .5) | halflife_0.8s | not detected |
| EWMA smoothing (4 s, thr .5) | halflife_1.6s | not detected |
| EWMA smoothing (4 s, thr .5) | halflife_3.2s | not detected |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.30 | not detected |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.40 | not detected |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.50 | not detected |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.60 | 17.6 s |
| vacant threshold on P(occ) (4 s, no smoothing) | 0.70 | 16.4 s |

Attribution:

- Window length: Comparing 2/4/8 s retrained models at threshold 0.5 with no smoothing isolates the causal window: every post-exit window still contains up to (window length) of pre-exit person data, so P(occupied) cannot fall until the person has mostly left the window.
- Smoothing: The deployed decision path applies no temporal smoothing (ablation-01 transitions are independent per window); the smoothing sweep shows smoothing would add lag, so it contributes 0 s to the baseline lag.
- Threshold: The 0.5 occupied threshold on a slowly decaying posterior: exit is declared only when P(occupied) < 0.5 sustained for 2 s; a higher vacant threshold would detect exits sooner at the cost of false VACANT on occupied windows (see threshold_tuned variant).

## 3. Targeted variants (identical folds, cluster bootstrap)

- fold B01: bg reference windows 17; class weight 4; tau 0.70; hysteresis [0.5, 0.7]; dropped group amp
- fold B02: bg reference windows 17; class weight 4; tau 0.30; hysteresis [0.3, 0.5]; dropped group amp
- fold B03: bg reference windows 17; class weight 1; tau 0.30; hysteresis [0.3, 0.7]; dropped group amp

Group importance on training folds (macro F1 drop, last fold shown above per fold in results.json).

## 4. Final table (held-out windows, touched once)

| variant | macro F1 [95% CI] | gain vs baseline [CI] | folds | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | exit latency (planned cue, per trial) | size KiB | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_deployed_rf | 0.773 [0.489, 0.923] | - | - | 0.778 | 0.815 | 0.333 | 0.111 | 0.667 | B02-05 12.8 s, B03-05 not detected | 46 | 8.96 |
| classweight_rf | 0.795 [0.529, 0.963] | +0.022 [-0.039, +0.083] | +0.10 +0.00 -0.06 | 0.796 | 0.796 | 0.389 | 0.111 | 0.778 | B02-05 12.8 s, B03-05 not detected | 43 | 8.90 |
| fft_only_rf | 0.833 [0.722, 0.944] | +0.060 [-0.072, +0.260] | +0.37 +0.00 -0.11 | 0.833 | 0.833 | 0.278 | 0.111 | 0.778 | B02-05 12.0 s, B03-05 14.8 s | 79 | 9.01 |
| cnn1d | 0.551 [0.240, 0.840] | -0.222 [-0.422, -0.059] | -0.24 -0.27 -0.25 | 0.574 | 0.722 | 0.333 | 0.250 | 0.278 | n/a | 16 | 0.09 |
| hgb_main | 0.569 [0.351, 0.746] | -0.204 [-0.389, +0.000] | -0.14 +0.00 -0.41 | 0.611 | 0.685 | 0.333 | 0.306 | 0.167 | B02-05 10.8 s, B03-05 10.0 s | 107 | 5.33 |
| bg_sameblock_rf | 0.693 [0.437, 0.925] | -0.080 [-0.298, +0.054] | -0.17 -0.07 +0.06 | 0.704 | 0.741 | 0.333 | 0.222 | 0.444 | B02-05 12.8 s, B03-05 not detected | 37 | 9.32 |
| hysteresis_tuned | 0.814 [0.555, 1.000] | +0.041 [-0.063, +0.111] | +0.10 -0.07 +0.06 | 0.815 | 0.815 | 0.333 | 0.111 | 0.778 | B02-05 12.8 s, B03-05 not detected | 46 | 9.22 |
| drop_least_rf | 0.731 [0.467, 0.906] | -0.042 [-0.125, +0.000] | -0.11 +0.00 +0.00 | 0.741 | 0.815 | 0.333 | 0.111 | 0.556 | B02-05 12.4 s, B03-05 12.0 s | 36 | 8.90 |
| threshold_tuned | 0.796 [0.529, 0.981] | +0.023 [-0.063, +0.111] | +0.10 -0.07 +0.00 | 0.796 | 0.796 | 0.333 | 0.139 | 0.722 | B02-05 12.8 s, B03-05 16.4 s | 46 | 8.97 |
| corr_only_rf | 0.886 [0.734, 0.981] | +0.112 [-0.102, +0.392] | +0.30 +0.18 -0.06 | 0.889 | 0.963 | 0.056 | 0.028 | 0.722 | B02-05 12.8 s, B03-05 17.6 s | 58 | 9.15 |

### Window-length subset (eval ends where 2/4/8 s windows all meet the scaled minimum packet count, n=54)

Eval ends where 2 s, 4 s and 8 s causal windows all meet the scaled minimum packet count (16 for 8 s); in this session that is all 54 canonical windows, so the earliest 8 s windows contain ~6 s of data. window_4s_rf is the deployed expert re-scored on the subset, identical to the paired baseline by construction.

| variant | macro F1 [95% CI] | gain vs baseline [CI] | folds | occ FPR | exit latency |
|---|---|---|---|---|---|
| window_2s_rf | 0.732 [0.461, 0.925] | -0.041 [-0.212, +0.095] | -0.13 +0.12 -0.06 | 0.333 | B02-05 14.4 s, B03-05 14.0 s |
| window_4s_rf | 0.773 [0.489, 0.923] | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 | 0.333 | n/a |
| window_8s_rf | 0.861 [0.750, 1.000] | +0.087 [-0.073, +0.370] | +0.37 -0.07 +0.06 | 0.000 | B02-05 16.8 s, B03-05 not detected |
| baseline_deployed_rf | 0.773 [0.489, 0.923] | - | - | 0.333 | B02-05 12.8 s, B03-05 not detected |

## 5. Adoption verdict (run-03 rule: gain >= +0.05, CI excludes 0, positive in all folds)

- classweight_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- fft_only_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails
- cnn1d: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- hgb_main: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- bg_sameblock_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- hysteresis_tuned: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- drop_least_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- threshold_tuned: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- corr_only_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails
- window_2s_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- window_4s_rf: gain>=0.05 False, CI excludes 0 False, all folds positive False -> fails
- window_8s_rf: gain>=0.05 True, CI excludes 0 False, all folds positive False -> fails

**Verdict: KEEP_DEPLOYED_RF**

A variant that wins macro F1 only by calling more windows EMPTY (worse FNR / STATIONARY recall) is not a win; the per-row occupancy FPR/FNR above is part of the verdict. Anything not passing every check is a hypothesis, not a candidate for deployment.

## Limitations

- Within-session, 54 windows from 9 trials; CIs resample trials only. Native 20 Hz labeled data does not exist; all windows are 5 Hz legacy.
- The same-block EMPTY reference uses the held block's dedicated non-eval EMPTY windows (transform-only; deployment-plausible as an empty-room calibration) but not activity labels of the held block.
- Permutation importance is computed on the training windows the deployed expert was trained on (in-sample, optimistic) and is used only to explain the vote, not to select the model.
- Exit cues are planned times, not measured crossings; ENTRY_EXIT n=2 trials.
