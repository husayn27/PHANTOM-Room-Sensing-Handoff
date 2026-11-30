# CSI-only capability and model study, run-03

Status: EXPLORATORY_WITHIN_SESSION_PLUS_EXTERNAL_SMALL_COHORT. P7: one visit, one room, one participant, fixed placement; 54 test windows from 9 trials. Nov-18: same room and participant, older auto-scale firmware, 15 segments. Cluster bootstrap with 3 (P7) or 5 (Nov-18) trials per class is coarse and understates between-session uncertainty. No deployment change.

## Pre-registered promotion rule (fixed in code before results)

A candidate (logistic_new, hgb_new, rf_new, cnn1d, cnn2d, tcn, gru) replaces the deployed RF only if: pooled block-held-out macro-F1 gain >= 0.05; the paired stratified cluster-bootstrap 95% CI of the gain excludes 0; the gain is positive in all 3 folds; and its unadapted external Nov-18 macro F1 is not below the deployed final RF's. Otherwise: keep the deployed RF. Report only; nothing is replaced.

## Data

- P7-S01: 54 test windows (4 s, eval hop 4 s), training hop 1 s, 3 whole-block folds; excluded: B03-02-STATIONARY-A01.
- Nov-18 S01 (external, older auto-scale firmware, never trained on): 90 windows from 15 segments {'EMPTY': 30, 'STATIONARY': 30, 'WALKING': 30}. Raw serial check ok: True.
- Phase from raw I/Q: available (|I+jQ| equals the decoded amplitude spectrum for every packet (max error <= 1e-9)).

## Reproduction of run-02

- rf_deployed: run-02 0.773, run-03 0.773, identical: True
- logistic_existing: run-02 0.714, run-03 0.714, identical: True
- cnn1d: run-02 0.551, run-03 0.551, identical: True
- cnn2d: run-02 0.762, run-03 0.762, identical: True
- tcn: run-02 0.577, run-03 0.577, identical: True
- gru: run-02 0.504, run-03 0.504, identical: True
- Deployed RF window probabilities vs run-02 stored Wi-Fi expert: 54/54 windows matched, max |diff| 0.0.

## Main results

Occupancy = P(EMPTY) <= 0.5. FPR = EMPTY windows called occupied. Latency = single-window model inference on precomputed input (median ms). New feature extraction median 0.81 ms/window.

| model | role | P7 macro F1 [95% CI] | acc | occ acc | occ FPR | gain vs RF [95% CI] | fold gains | Nov-18 F1 [95% CI] | Nov-18 occ acc | Nov-18 occ FPR | Nov-18 F1 session-robust | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rf_deployed | baseline | 0.773 [0.489, 0.923] | 0.778 | 0.815 | 0.333 | - | - | 0.187 [0.111, 0.260] | 0.567 | 0.567 | n/a (fixed model) | 9.03 |
| rf_existing_retrained | reference | 0.754 [0.489, 0.905] | 0.759 | 0.796 | 0.389 | -0.019 [-0.054, +0.000] | +0.00 +0.00 -0.06 | 0.196 [0.115, 0.277] | 0.589 | 0.567 | 0.536 | 9.03 |
| logistic_existing | reference | 0.714 [0.467, 0.882] | 0.722 | 0.759 | 0.333 | -0.059 [-0.135, +0.000] | +0.00 -0.16 -0.06 | 0.207 [0.167, 0.249] | 0.633 | 0.933 | 0.546 | 0.11 |
| logistic_new | candidate | 0.753 [0.485, 0.906] | 0.759 | 0.815 | 0.333 | -0.021 [-0.112, +0.112] | -0.05 +0.12 -0.12 | 0.167 [0.167, 0.167] | 0.667 | 1.000 | 0.754 | 0.10 |
| hgb_new | candidate | 0.569 [0.351, 0.746] | 0.611 | 0.704 | 0.333 | -0.204 [-0.389, +0.000] | -0.14 +0.00 -0.41 | 0.493 [0.381, 0.601] | 0.689 | 0.567 | 0.469 | 4.29 |
| rf_new | candidate | 0.753 [0.485, 0.906] | 0.759 | 0.815 | 0.333 | -0.021 [-0.059, +0.000] | -0.05 +0.00 +0.00 | 0.262 [0.172, 0.349] | 0.689 | 0.667 | 0.631 | 9.02 |
| cnn1d | candidate | 0.551 [0.240, 0.840] | 0.574 | 0.722 | 0.333 | -0.222 [-0.422, -0.059] | -0.24 -0.27 -0.25 | 0.155 [0.137, 0.168] | 0.667 | 1.000 | 0.428 | 0.08 |
| cnn2d | candidate | 0.762 [0.480, 1.000] | 0.759 | 0.667 | 0.667 | -0.011 [-0.332, +0.152] | +0.06 +0.18 -0.39 | 0.167 [0.167, 0.167] | 0.344 | 0.000 | 0.584 | 0.14 |
| tcn | candidate | 0.577 [0.302, 0.813] | 0.593 | 0.704 | 0.333 | -0.196 [-0.369, -0.054] | -0.26 -0.16 -0.18 | 0.166 [0.094, 0.231] | 0.667 | 1.000 | 0.451 | 0.14 |
| gru | candidate | 0.504 [0.265, 0.681] | 0.574 | 0.778 | 0.333 | -0.269 [-0.343, -0.202] | -0.24 -0.27 -0.25 | 0.167 [0.167, 0.167] | 0.667 | 1.000 | 0.577 | 0.18 |

rf_deployed: CV uses the deployed holdout-B0x experts (as run-02); external uses the deployed `final` expert. Session-robust variant needs retraining, so the deployed RF has no session-robust entry; compare with rf_existing_retrained. A macro F1 of 0.167 means every window was assigned to one class.

Session-robust normalization: feature median/IQR (tensor per-subcarrier mean/std for neural nets) from every valid 1 s-hop window of the whole session; labels unused ({'p7': 391, 'nov18': 1171}).

### External cohort shift (per-class medians; P7 static training windows vs Nov-18 test windows)

| scalar | P7 E / S / W | Nov-18 E / S / W | whole-session median P7 / Nov-18 |
|---|---|---|---|
| motion_index | 0.01004 / 0.01671 / 0.2061 | 0.01599 / 0.01232 / 0.05039 | 0.0201 / 0.02398 |
| gain_normalized_std_mean | 0.02838 / 0.03814 / 0.1424 | 0.01121 / 0.01231 / 0.03073 | 0.0363 / 0.01741 |
| doppler_log_0p5_2p5hz | -1.599 / -1.428 / -0.0765 | -2.239 / -2.205 / -1.422 | -1.342 / -1.99 |
| phase_circular_std_mean | 0.03617 / 0.04349 / 0.1126 | 0.02251 / 0.02258 / 0.02877 | 0.04625 / 0.02482 |
| gain_temporal_cv | 0.08323 / 0.08993 / 0.08763 | 0.109 / 0.1714 / 0.1704 | 0.09023 / 0.1511 |
| log10_mean_amplitude | 1.322 / 1.33 / 1.318 | 1.665 / 1.648 / 1.649 | 1.324 / 1.653 |
| rssi_mean_dbm | -68 / -66.1 / -67.6 | -56 / -56 / -55.95 | -67.85 / -56 |

## Promotion verdict

**KEEP_DEPLOYED_RF** (7 candidates tested without multiplicity correction).

| candidate | gain>=0.05 | CI excludes 0 | all folds + | external not worse | passes |
|---|---|---|---|---|---|
| logistic_new | False | False | False | False | False |
| hgb_new | False | False | False | True | False |
| rf_new | False | False | False | True | False |
| cnn1d | False | False | False | False | False |
| cnn2d | False | False | False | False | False |
| tcn | False | False | False | False | False |
| gru | False | False | False | False | False |

## Per-class P7 results (precision/recall/F1)

| model | EMPTY | STATIONARY | WALKING |
|---|---|---|---|
| rf_deployed | 0.75/0.67/0.71 | 0.67/0.67/0.67 | 0.90/1.00/0.95 |
| rf_existing_retrained | 0.73/0.61/0.67 | 0.63/0.67/0.65 | 0.90/1.00/0.95 |
| logistic_existing | 0.63/0.67/0.65 | 0.60/0.50/0.55 | 0.90/1.00/0.95 |
| logistic_new | 0.75/0.67/0.71 | 0.65/0.61/0.63 | 0.86/1.00/0.92 |
| hgb_new | 0.52/0.67/0.59 | 0.33/0.17/0.22 | 0.82/1.00/0.90 |
| rf_new | 0.75/0.67/0.71 | 0.65/0.61/0.63 | 0.86/1.00/0.92 |
| cnn1d | 0.57/0.67/0.62 | 0.83/0.28/0.42 | 0.52/0.78/0.62 |
| cnn2d | 0.67/0.67/0.67 | 0.63/0.67/0.65 | 1.00/0.94/0.97 |
| tcn | 0.55/0.67/0.60 | 0.86/0.33/0.48 | 0.56/0.78/0.65 |
| gru | 0.60/0.67/0.63 | 1.00/0.11/0.20 | 0.53/0.94/0.68 |

## Feature-group ablation (RF, exploratory, not eligible for promotion)

| model | P7 macro F1 [95% CI] | gain vs RF | Nov-18 F1 unadapted | Nov-18 F1 session-robust |
|---|---|---|---|---|
| rf_only_amp | 0.637 [0.429, 0.844] | -0.137 | 0.626 | 0.406 |
| rf_only_norm | 0.403 [0.189, 0.543] | -0.370 | 0.167 | 0.311 |
| rf_only_var | 0.714 [0.467, 0.885] | -0.059 | 0.204 | 0.481 |
| rf_only_corr | 0.886 [0.734, 0.981] | +0.112 | 0.534 | 0.583 |
| rf_only_fft | 0.833 [0.722, 0.944] | +0.060 | 0.299 | 0.691 |
| rf_only_pca | 0.771 [0.652, 0.889] | -0.003 | 0.323 | 0.501 |
| rf_only_bg | 0.615 [0.374, 0.808] | -0.158 | 0.167 | 0.335 |
| rf_only_phase | 0.657 [0.432, 0.810] | -0.116 | 0.254 | 0.417 |
| rf_only_levels | 0.868 [0.556, 1.000] | +0.095 | 0.167 | 0.483 |
| rf_main_plus_levels | 0.731 [0.467, 0.906] | -0.042 | 0.167 | 0.589 |
| rf_main_without_phase | 0.753 [0.485, 0.906] | -0.021 | 0.284 | 0.584 |

## Capabilities beyond EMPTY/STATIONARY/WALKING

Thresholds: 95th percentile over all P7 static EMPTY windows (same session; qualitative): motion index 0.0134, background change (pooled EMPTY reference) 3.796 dB; same-block reference thresholds {'B01': 0.066, 'B02': 0.077, 'B03': 0.163} dB (95th percentile of the same block's static EMPTY windows against their own median (in-sample, optimistic)). The same-block reference was added after a debug run showed the pooled-reference change score is dominated by between-block EMPTY drift. n=2 trials per event type; no accuracy claim. Fractions are of overlapping 1 s-hop windows.

Static-trial drift (median background change, dB):

| trial | label | pooled EMPTY ref | same-block EMPTY ref | motion index |
|---|---|---|---|---|
| B01-01-EMPTY-A01 | EMPTY | 3.77 | 0.05 | 0.0035 |
| B01-02-STATIONARY-A01 | STATIONARY | 2.26 | 3.79 | 0.0053 |
| B01-03-WALKING-A01 | WALKING | 3.52 | 1.30 | 0.1686 |
| B02-01-EMPTY-A01 | EMPTY | 0.16 | 0.06 | 0.0109 |
| B02-02-STATIONARY-A01 | STATIONARY | 1.47 | 1.58 | 0.0278 |
| B02-03-WALKING-A01 | WALKING | 1.74 | 1.88 | 0.2839 |
| B03-01-EMPTY-A01 | EMPTY | 0.11 | 0.12 | 0.0116 |
| B03-02-STATIONARY-A02 | STATIONARY | 1.34 | 1.32 | 0.0167 |
| B03-03-WALKING-A01 | WALKING | 0.81 | 0.80 | 0.1904 |

| event trial | reference phase | windows | motion>p95 | change>p95 (pooled) | change>p95 (same block) | median change same block dB | deployed RF occupied | rf_new occupied |
|---|---|---|---|---|---|---|---|---|
| B02-05-ENTRY_EXIT-A01 | VACANT [2, 9] | 4 | 1.000 | 0.000 | 1.000 | 0.233 | 0.500 | 0.000 |
| B02-05-ENTRY_EXIT-A01 | OCCUPIED [13, 29] | 13 | 1.000 | 0.000 | 1.000 | 1.183 | 1.000 | 1.000 |
| B02-05-ENTRY_EXIT-A01 | VACANT [36, 48] | 9 | 0.222 | 0.000 | 1.000 | 0.244 | 0.333 | 0.333 |
| B02-06-ENVIRONMENT-A01 | OCCUPIED throughout (one eprson in room ligthing is held constant , music is playing in background) all | 27 | 1.000 | 0.000 | 1.000 | 1.226 | 0.889 | 1.000 |
| B03-05-ENTRY_EXIT-A01 | VACANT [2, 9] | 4 | 0.000 | 0.000 | 1.000 | 0.690 | 0.000 | 0.000 |
| B03-05-ENTRY_EXIT-A01 | OCCUPIED [13, 29] | 13 | 1.000 | 0.000 | 1.000 | 1.003 | 1.000 | 1.000 |
| B03-05-ENTRY_EXIT-A01 | VACANT [36, 48] | 9 | 0.444 | 0.000 | 1.000 | 0.557 | 0.667 | 0.667 |
| B03-06-ENVIRONMENT-A01 | OCCUPIED throughout (i one eprson in room ligthing is changing , music is playing in background) all | 27 | 0.963 | 0.000 | 1.000 | 0.657 | 1.000 | 1.000 |

Motion intensity vs radar moving energy (Radar moving energy is a weak reference from a different sensor, not ground truth. Windows overlap (1 s hop), so pooled correlations mix class effects with within-activity intensity.):

| pair | pooled Spearman [trial-bootstrap 95% CI] | within EMPTY / STATIONARY / WALKING | median within-trial |
|---|---|---|---|
| radar1:motion_index | 0.778 [0.434, 0.888] | n/a / 0.446 / 0.470 | 0.364 |
| radar1:doppler_0p5_2p5hz | 0.661 [0.210, 0.859] | n/a / 0.007 / 0.213 | 0.368 |
| radar1:phase_temporal_std | 0.637 [0.154, 0.851] | n/a / -0.167 / 0.125 | 0.325 |
| radar2:motion_index | 0.808 [0.407, 0.898] | n/a / 0.069 / 0.389 | 0.147 |
| radar2:doppler_0p5_2p5hz | 0.728 [0.281, 0.866] | n/a / 0.067 / -0.077 | 0.345 |
| radar2:phase_temporal_std | 0.700 [0.322, 0.826] | n/a / 0.206 / -0.391 | 0.293 |
- Entry/exit B02-05-ENTRY_EXIT-A01:radar1: Spearman motion vs moving energy 0.778 (47 overlapping windows)
- Entry/exit B02-05-ENTRY_EXIT-A01:radar2: Spearman motion vs moving energy 0.837 (47 overlapping windows)
- Entry/exit B03-05-ENTRY_EXIT-A01:radar1: Spearman motion vs moving energy 0.827 (47 overlapping windows)
- Entry/exit B03-05-ENTRY_EXIT-A01:radar2: Spearman motion vs moving energy 0.947 (47 overlapping windows)

Multi-person: NOT_MEASURED (No labeled multi-person CSI data (TWO_PEOPLE deferred)).

## Limitations

- One room, one participant, one placement. P7 test set is 9 trials (3 per class); the cluster bootstrap cannot represent between-session variance, so CIs are optimistic. Nov-18 shares room and participant, so it tests firmware/day shift, not new rooms.
- B03 static trial notes (including EMPTY) mention a person, changing lighting and music; the notes appear to be carried over from the environment trial form and were not used. Declared count for B03-01-EMPTY is 0.
- Phase sanitization removes per-packet linear slope and offset only; single-antenna boards have no shared phase reference.
- Entry/exit uses planned cue times, not measured crossings. Radar is not ground truth.
- Bedroom recordings are unlabeled and were not used.
