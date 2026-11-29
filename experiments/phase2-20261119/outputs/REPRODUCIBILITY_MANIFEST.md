# Reproducibility manifest — overnight-20261119 results

Date of audit: 2026-11-19 (phase-2 session). Auditor: Droid (autonomous).
Originals preserved read-only in `experiments/overnight-20261119/outputs-preserved-original/`
(SHA-256 in `experiments/phase2-20261119/outputs/original_checksums.txt`).
Code checksums in `experiments/phase2-20261119/outputs/code_checksums.txt`.

## Environment

- macOS 26.6.2 arm64, Python 3.14.2
- numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0, torch 2.10.0
- RF config under test: `n_estimators=300, max_features='sqrt',
  class_weight='balanced_subsample', random_state=0` (fixed a priori)

## Re-run reproduction (same scripts, same data)

| Output | Reproduced |
|---|---|
| p1_forensic_standing.json | bit-identical |
| p1b_timeline.json | bit-identical |
| p1c_signature.json | bit-identical |
| p2_feature_benchmark.json | bit-identical |
| p3_baselines.json | bit-identical |
| p4_models.json | all metrics bit-identical; only wall-clock fields (loro_seconds, latency_ms) differ, as expected |
| p8_latency_memory.json | rerun in phase 2; laptop architecture timing only, not Pi evidence |

## Independent re-verification with fresh code (q1_verify.py)

| Claim | Overnight value | Re-verified | Verdict |
|---|---|---|---|
| R001 Bonferroni-significant subcarriers | 51/56 (Mann-Whitney, shape matrices) | 51/56 (MW); 52/56 Welch | Packet-level calculation reproduced, independence assumption not met |
| R001 standing shape median | 0.656 dB | 0.6508 dB in q1 with reference endpoint excluded | Endpoint convention differs; q9_preservation measures inclusive/exclusive sensitivity |
| profile_smoothness AUC (STANDING vs EMPTY) | "0.91" | 0.9069 at 4 s; **0.9406 at 12 s** (n=40/40, tie-correct) | CONFIRMED with precision correction (see C1) |
| Reference drift | 0.19–0.30 dB median, max 1.45 | 0.1878 (REF30→REF10), 0.3004 (REF10→CAL), max 1.449 | CONFIRMED exactly |
| RF LORO macro-F1 | ~0.84 | 0.84375 (re-run, hop 2) | CONFIRMED |
| Trial detector abstention | 92–100% | 0.9222 (4 s), 1.0 (8 s) | CONFIRMED |

## Corrections to the overnight report

- C1: "AUC 0.91 for profile_smoothness_db" was the 4 s value (0.9069). The 12 s
  value is 0.9406. At 12 s the pre-existing `adj_diff_abs_mean_db` scores 0.9456,
  marginally higher. Both are single-session exploratory ranks; neither is a
  validated result.
- C2: "Spatial features improve LORO" is not supported even within-session:
  within+reference 0.8425 vs enhanced+spatial+reference 0.84375 (4 s) —
  a +0.00125 difference on 180 windows. No significance threshold was established.
  The spatial set is experimental, not a proven improvement.

## Leakage and bias audit (q1_verify.py)

1. **Overlapping windows**: LORO with hop 2 (50% overlap, 180 windows) vs hop 4
   (disjoint, 90 windows) gives IDENTICAL macro-F1 0.84375. No measurable overlap
   inflation in this estimator on this data. (LORO groups are whole recordings;
   train/test windows never share a recording.)
2. **Reference interval overlap**: not found in the checked data. `interval_manifest`
   requires reference < capture ordering, `validate_intervals` rejects overlaps,
   `recording_reference` raises if a reference reaches into capture. Both
   datasets validate clean (30 spans and 2 spans). This does NOT prove a room was
   empty during reference collection. Shared references and same-session environment
   can make LORO optimistic even without interval overlap.
   In particular, the R001 reference-adjacent comparison 483.199-498.199 s overlaps
   operator preparation beginning 494.615 s by 3.584 s. It is NOT verified EMPTY.
   Original p1b calls 484-494 s empty while p1c calls the same time operator-in-room.
   These conflicting narrative assumptions cannot substitute for occupancy labels.
3. **Recording-specific artifact FOUND**: S01-R002 (EMPTY) is 100% misclassified
   (12/12 windows → person). Its empty capture shape median is 0.280 dB vs
   0.12–0.15 for all other empties, matching the measured "operator in room, off
   link line" signature (0.26 dB, p1 finding 7). Its reference is the YOUNGEST
   (86 s). Age alone does not explain the ordering, but occupancy, physical cause
   and label contamination are NOT established. It remains a model error against
   the recorded label, which is retained unchanged. Per-recording
   LORO accuracy spread is 0.0–1.0: single-session numbers are dominated by
   individual recordings.
4. **Multiple comparisons**: exact count is 62 feature keys × 3 contrasts ×
   4 window sizes = 744 AUC comparisons. AUCs are not p-values, so a retroactive
   Bonferroni alpha does not validate their ranking. Family-level patterns remain
   exploratory too. Use nested whole-session selection and untouched sessions.
5. **Feature-selection bias**: the spatial set was SELECTED on the same session
   used for the LORO comparison (p4). The +0.00125 difference cannot establish
   improvement. Treat the spatial set as unvalidated;
   nested or independent-session validation is required before any claim.

6. **Temporal pseudoreplication**: MW significance counts fall from 51/56 packets
   to 48/56, 38/56, and 0/56 using 1, 2, and 4-second block medians. At 4 s there
   are only 3 comparison and 6 standing blocks, so the test has very low power.
   This neither disproves the signal nor validates it. Blocks may still be dependent;
   there is only one pair of contiguous spans. Welch is not an independent replication.

## What is established

The computations reproduce on the saved data. No independent-session detection
accuracy or causal attribution is established. Hardware/TX causation of common-level
dips, posture sensitivity, room emptiness and R002 contamination remain unverified.
No records are relabeled, excluded, or pooled across firmware cohorts.
Zero observed stale-reference false alarms is not a guarantee of zero future alarms.
Pi latency and total process memory cannot be inferred from laptop tracemalloc.
