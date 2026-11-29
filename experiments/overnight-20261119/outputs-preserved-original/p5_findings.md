# Phase 5 findings — standing vs walking, smoothing, protocol

## 1. Temporal features that separate stationary presence from motion

Measured in Phase 2 (tie-correct AUCs, original cohort): temporal-variability
families separate WALKING from both EMPTY and STANDING at AUC ~1.0 already at
2 s windows (shape_tstd_mean_db, tdiff_median/p90, mad_tstd, shape_derivative_rms).
Standing-vs-empty is carried by spatial-structure features (profile_smoothness,
adj_diff, ref bands) and RSSI variability. Motion classification is not the
bottleneck; static-presence reliability is.

## 2. Signal variability by class (genuinely labeled data)

- Original cohort S01 (auto-scale): per-class rankings in `p2_feature_benchmark.json`.
- Fixed-scale cohort: one standing capture (S01-R001): per-packet shape median 0.656
  (rising 0.41 -> 1.10 over 26 s) vs true-empty 0.10-0.15; per-second persistence
  partially above the 1.0 dB limit. The rise is consistent with H1 (settling /
  micro-sway contributing to the "static" response) — needs the protocol below.

## 3. Smoothing and hysteresis (implemented)

`csi_live_model.LiveClassifier` now applies hysteresis after the existing
uncertainty-aware smooth(): a confident class-to-class switch must repeat in two
consecutive evaluations before display; during a pending switch the display shows
UNCERTAIN, and the pending class is exposed as `transition_pending` with the raw
smoothed label as `smoothed_label_raw`. Uncertainty is shown IMMEDIATELY (never
delayed). Added delay: at most one update interval (~1 s), only for confident
switches. Flicker between two confident classes cannot reach the display
(tested: WW EE WW EE never displays EMPTY). `clear_reference` resets hysteresis.
Tests: `test_csi_live_hysteresis.py` (3 tests); existing smoothing tests unchanged
and passing. Explicit UNKNOWN state: `UNCERTAIN` (already the honest state,
distinct from `INSUFFICIENT_DATA` / `reference_needed` / `MODEL NOT TRAINED`).

End-to-end delay budget (confident display): window_s (4-8 s observation) +
up to 2 hop intervals (~4 s) + at most 1 hysteresis interval (~1 s) ≈ 9-13 s
worst case; UNCERTAIN appears as soon as confidence drops.

## 4. Targeted recording protocol (for tomorrow and beyond)

Goal: quantify static-response variability (Phase 1 finding 5) and H1.

A. Standing repeatability (same session):
   - 5x STANDING at the SAME on-line position (S1 midpoint), operator leaves and
     re-enters between repeats; measures attempt-to-attempt spread (0.2-0.66 dB
     seen anecdotally).
   - 3x STANDING at 1 m from RX on the line (S3) and 3x at 1 m from TX (S2):
     near-endpoint positions expected stronger.
   - 2x STANDING perfectly still vs 2x standing naturally (sway/breathing):
     separates static shadow from micro-motion.
B. Post-capture empty verification: after each standing capture, 20 s empty room
   (operator outside) to measure return-to-baseline (does shape revert to ~0.15?).
C. Transitions: marked empty->standing (enter and stop), standing->walking,
   walking->empty, for delay measurement of the live pipeline.
D. Walking coverage: existing W1/W2/W3 at slow/normal/brisk (already in schedules).
E. References: 30 s reference at session start AND re-reference between blocks
   (Phase 3: reference age, not duration, is the constraint).

## 5. Expected additional data requirements

- presence_ml needs >= 3 populated training sessions for LOSO; frozen test needs
  S05+S06 with >= 10 captures per class each (per_class=5 -> the two sessions
  exactly meet it). All on the FIXED-SCALE firmware, same person+layout for the
  first claim; a second person ID is required before any generalization claim.
- Effort: one 15-capture session ≈ 13 min wall time. Minimum honest set:
  3 training + 2 test sessions ≈ 70 min + references and breaks. Recommended:
  add the standing-repeatability block (A/B above), ~+2 sessions.
- TWO_PEOPLE (Phase 6): include_two sessions add the fourth class at per_class
  captures each; only after the three-class model is validated on fixed-scale data.
