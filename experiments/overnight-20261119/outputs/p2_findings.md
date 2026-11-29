# Phase 2 findings — feature extraction (corrected, supersedes p2_findings.md)

Script: `p2_feature_benchmark.py`; data: `outputs/p2_feature_benchmark.json`.
Cohort: original S01 only (5 EMPTY / 5 STANDING / 5 WALKING, auto-scale firmware;
within-cohort ranking only, never pooled with fixed-scale data). Windows overlap
within captures, so absolute AUCs are optimistic and used only for ranking.

**Correction:** the first benchmark run used a tie-blind AUC; constant features
received spurious AUCs. All numbers below use tie-correct (Mann-Whitney) AUCs.

## Measured rankings (single-feature ROC AUC, 4 s windows)

- WALKING vs EMPTY and WALKING vs STANDING: separable (AUC ~1.0) by temporal
  variability: shape_tstd_mean_db, tdiff_median/p90, mad_tstd, shape_derivative_rms.
- STANDING vs EMPTY (the failed case), corrected:
  - profile_smoothness_db (new): 0.907 (0.94 at 12 s)
  - adj_diff_abs_mean_db (existing): 0.882 (0.92 at 8 s, 0.95 at 12 s)
  - ref_band0/1/3/4_db (existing): 0.86-0.89 (some in the inverted direction)
  - rssi_std_db (existing): 0.839 (0.96 at 12 s)
  - top5/max_abs_delta_db (new): 0.80-0.83
- Window size: 12 s slightly better for standing-vs-empty at the cost of delay.

## Cohort-scaling interaction (important)

- In the auto-scale cohort, per-second shape scores never exceed the 1.0 dB limit
  floor (walking peaks ~0.46 dB): auto-scale compression shrinks dB deltas ~2-3x.
  The exceed-fraction/persistence family is ALL-ZERO there — useless for training
  on that cohort, and the threshold monitor rule can never fire (see Phase 4).
- In fixed-scale data the same family is alive (standing seconds 0.41-1.10 dB vs
  the same 1.0 dB limit). Feature value ranges are cohort-dependent; the two
  cohorts must never be pooled (already enforced).

## Implemented (additive, nothing existing changed)

- `csi_features.SPATIAL_FEATURES` (11 features): top5/top10/max_abs_delta_db,
  profile_selectivity_db, profile_smoothness_db, tdiff_median/p90_db,
  mad_tstd_median_db, longest_exceed_run_s, score_autocorr1, score_iqr_db.
- New set `enhanced+spatial+reference`; `spatial=True` wired through
  window_features, csi_dataset.windows, presence_ml, presence_compare, csi_live_model.
- WINDOW_CHOICES now (2, 4, 8, 12) s. FEATURE_VERSION kept at 3 (existing outputs
  bit-identical; new features opt-in).
- `presence_compare.variants()` deliberately untouched (frozen paired benchmark).
- Tests: `test_csi_spatial.py` (7 tests); full suite 43 tests passing.
