# Phase 4 findings — model comparison (research grade, not deployment accuracy)

Script: `p4_models.py`; data: `outputs/p4_models.json`.
Leave-one-recording-out CV, 15 folds, original cohort S01 (ONE session, one room,
one person; recordings share the environment; overlapping windows within recordings).
RF hyperparameters fixed a priori. Frozen S05/S06 untouched (do not exist).

## LORO macro-F1 (4 s / 8 s windows)

| detector | 4 s | 8 s | notes |
|---|---|---|---|
| trial two-feature nearest-centroid | 0.167 | 0.167 | abstains 92-100% of windows; when forced, predicts only EMPTY |
| RF within+reference | 0.843 | 0.839 | original pipeline |
| RF enhanced+reference | 0.820 | 0.820 | |
| RF enhanced+spatial+reference (new) | 0.844 | 0.846 | best by a small, not-significant margin |
| threshold monitor (presence task) | F1 0.25 | 0.25 | never fires in auto-scale cohort |

Per-class (spatial RF, 4 s): EMPTY P 0.81 R 0.70; STANDING P 0.74 R 0.83;
WALKING P 1.00 R 1.00. Empty false-positive rate 0.30 (window level, research CV).
The residual errors are STANDING↔EMPTY confusion, exactly the hard case from Phase 1.

## Confirmed conclusions

1. The failed trial detector's design, transplanted to 3-class LORO, still abstains
   on ~everything (92-100%). The two-per-second-median representation destroys the
   discriminative information. Phase 1 root cause independently confirmed.
2. The RF pipeline on real per-subcarrier features reaches ~0.84 research-grade
   macro-F1 on this single session; WALKING is solved (R 1.00); STANDING vs EMPTY
   remains the error mass.
3. The new spatial set does not hurt and is the nominal choice going forward
   (top single standing feature, best LORO by a small margin), but +0.02 macro-F1
   over within+reference is within noise at this sample size. Not a claim of superiority.
4. The threshold monitor's fixed 1.0 dB limit floor is miscalibrated for auto-scale
   compression (scores max ~0.46 dB): another reason the cohorts are incompatible.
5. Latency: window_features(enhanced+spatial) + RF predict = 33 ms median, 39 ms p95
   (one window, laptop CPU). Fine for 5 Hz live use and a Raspberry Pi 5 budget.

## What is NOT established

- Any deployment accuracy. Needs >= 2 fixed-scale sessions for LOSO and the frozen
  S05/S06 holdout for a real number.
- Whether the spatial set's edge survives on independent sessions.
