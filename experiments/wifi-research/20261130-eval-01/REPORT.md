# Cycle-2 scientific evaluation: Wi-Fi-centric assessment, eval-01

Date: 2026-11-30. Status: WITHIN_SESSION_SYNTHESIS. This report synthesizes four
same-cycle studies (csi20-01, improve-01, fusion-01, adapt-01) on top of the
cycle-1 evidence (run-03, ablation-01, crossroom-01). It introduces no new model
runs: after two pre-registered-style adoption attempts on the same 54 windows,
further post-hoc combinations would be multiple-comparison fishing. The two
surviving hypotheses are registered for multi-session data instead (section 6).

Scope limits that apply to every number below: labeled CSI evidence is one
session, one room, one participant, 54 windows from 9 trials at the legacy 5 Hz
rate; cluster-bootstrap CIs resample trials only; bedroom recordings are
unlabeled (cross-room accuracy NOT_MEASURED).

## 1. Model comparisons (CSI-only, improve-01, identical folds)

Deployed CSI-only RF: macro F1 0.773 [0.489, 0.923], occupancy FPR 0.333,
FNR 0.111, STATIONARY recall 0.667. Nine targeted variants were evaluated under
the run-03 adoption rule (gain >= +0.05, CI excluding 0, positive all folds);
**none passed** (KEEP_DEPLOYED_RF). Ordered by paired gain:

| variant | gain vs deployed [95% CI] | note |
|---|---|---|
| corr_only_rf | +0.112 [-0.102, +0.392] | occ FPR 0.333 -> 0.056; fold B03 -0.06; hypothesis H1 |
| window_8s_rf | +0.087 [-0.073, +0.370] | occ FPR 0.000 but exit detection lost entirely |
| fft_only_rf | +0.060 [-0.072, +0.260] | fold B03 -0.11 |
| hysteresis_tuned | +0.041 [-0.063, +0.111] | FPR unchanged |
| threshold_tuned | +0.023 [-0.063, +0.111] | trades FNR 0.111 -> 0.139 |
| classweight_rf | +0.022 [-0.039, +0.083] | FPR worse (0.389) |
| drop_least_rf | -0.042 [-0.125, +0.000] | - |
| bg_sameblock_rf | -0.080 [-0.298, +0.054] | same-block empty reference does not fix drift |
| hgb_main | -0.204 [-0.389, +0.000] | clearly worse |
| cnn1d | -0.222 [-0.422, -0.059] | clearly worse on 54 windows |

Root causes (improve-01): the empty-room FPR is a single drifted block (B01)
confidently misclassified as STATIONARY (median P(EMPTY) 0.38, z <= -4.7 in
motion_index/norm_std bands), i.e. block-to-block drift in correlation/variance
structure, not amplitude normalization; and the exit lag is dominated by the
causal window, with the B03-05 exit never detected at most settings.

## 2. Fusion and ablation (ablation-01, fusion-01)

Deployed adaptive fusion (occupancy = any radar, CSI votes on activity) and
dual-radar both reach 1.000 macro F1 on the 54 windows; deployed vs CSI-only is
+0.227 [+0.077, +0.511]. Radar1-only is perfect; radar2-only is not. fusion-01
reproduced ablation-01 exactly in all five overlapping conditions, then
evaluated four fusion variants under synthetic degradations:

- All four variants: NO_CHANGE under the adoption rule; deployed adaptive stays
  the default.
- In the single-radar failure scenarios the deployed blindspot compensation
  imports CSI's false-occupied mode (csi_radar1 0.886 < radar1_only 1.000;
  occupancy FPR 0.333). confidence_weighted and learned_late_fusion repair this
  (0.868 -> 0.981, 0.886 -> 1.000, FPR -> 0.000) with nominal performance
  unchanged, but the paired CI includes 0 and only fold B01 differs:
  hypothesis H2, not an adoption.
- Safety invariant verified for every variant: all-sensors-missing evidence maps
  to UNKNOWN, never EMPTY.

## 3. Wi-Fi independent contribution

- On labeled original-room data CSI-only is a real but weaker sensor: 0.773
  macro F1 vs 1.000 fused; the fused stack's advantage over CSI-only is
  +0.227 [+0.077, +0.511] (ablation-01).
- Where CSI and radar disagree (10/54 windows), CSI is wrong 10/10 times
  (6 false-occupied, 4 false-vacant), always at CSI occupancy confidence <= 0.71
  (fusion-01). A tau = 0.75 reliability gate would have rejected exactly those
  votes, but training-fold tuning selected 0.50; post-hoc observation, not a
  validated rule.
- CSI contributes least where it was expected to help: in single-radar
  degradation its blindspot compensation lowers F1 below the remaining radar
  alone (ablation-01).
- Native 20 Hz (csi20-01, unlabeled soak): the 2.5-10 Hz Doppler band carries
  less structured energy than the time-shuffled surrogate (excess -0.074), so
  the rate increase buys timing (50 ms quantum, unbiased sub-second variance),
  not spectrum. I/Q and therefore phase survive the compact format (sanitized
  phase coherence 0.999), keeping phase-based breathing work unblocked.
- Live disagreement instrumentation (this cycle, phantom_app decision routing):
  Wi-Fi-only and radar-only pipelines run per tick on identical inputs beside
  the fused engine; occupancy/activity disagreements are logged with timestamps
  for exactly the analysis above, now continuously in the bedroom.

## 4. Adaptation results (crossroom-01, adapt-01)

- Labeled cross-room accuracy: NOT_MEASURED (bedroom unlabeled; TRIAL_PLAN.md
  stands as the minimal protocol).
- Original-room EMPTY thresholds flag 80-100% of bedroom windows: absolute
  thresholds do not transfer (crossroom-01).
- Per-room normalization (the live EmptyReference hook's offline analog)
  collapses only the background-reference group (median |shift| 1.34 -> 0.56
  std); the var (14.6), phase (13.3) and amp (6.1) groups are fold-independent
  window statistics and stay room-absolute (adapt-01).
- Per-room p95 thresholds are the deployed answer, but their held-out tail
  fraction drifts +0.242 within a single session: periodic operator-confirmed
  empty re-captures are required, and a contaminated "empty" capture silently
  redefines empty.
- After re-referencing, the room-relative dB change decorrelates from radar
  motion energy (-0.14/-0.30 vs +0.44/+0.65 for the raw motion index): it is a
  stable-empty-room diagnostic, not an activity indicator.

## 5. Consolidated limitations

- Within-session labeled data (one visit/room/person; 9 test trials); CIs
  cannot represent between-session or between-room variance.
- All labeled CSI evidence is legacy 5 Hz; no labeled native 20 Hz data exists.
- Bedroom accuracy is unmeasured; live CSI behavior there is monitored
  (disagreement events, signal-quality timelines) but unscored without
  operator marks.
- Degradation scenarios in fusion-01 are synthetic transforms of clean
  evidence; the CSI noise model is an assumed mixture.
- Exit cues are planned times, not measured crossings (n = 2 ENTRY_EXIT trials).
- Learned-fusion and gate tuning used training folds only, but expert
  probabilities on those windows are in-sample (optimistic).

## 6. Registered follow-up hypotheses (for multi-session / labeled bedroom data)

- H1 (features): correlation-structure features (corr_only_rf family) may fix
  the empty-room false-occupied mode (observed +0.112, FPR 0.333 -> 0.056);
  needs positive all folds and CI excluding 0 on new sessions.
- H2 (fusion robustness): confidence-weighted or learned late fusion may remove
  the single-radar failure regression (observed 0.868/0.886 -> 0.981/1.000,
  FPR -> 0.000, nominal unchanged); needs multi-session validation.
- H3 (rate): native 20 Hz experts should use sub-second windows for latency
  (50 ms quantum is the real gain); fast-motion (falls/gestures) utility of the
  2.5-10 Hz band must be validated with labeled fast-motion trials before any
  claim.
- H4 (phase): I/Q survives at 20 Hz with 0.999 sanitized-phase coherence; a
  breathing-rate validation experiment (documented in
  docs/PHANTOM_WIFI_CAPABILITIES.md) is the next phase-domain step.
- Data gates: H1/H2 require labeled multi-session CSI (TRIAL_PLAN.md for the
  bedroom); H3/H4 require the labeled fast-motion and breathing protocols.
