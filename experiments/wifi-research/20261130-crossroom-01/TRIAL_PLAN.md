# Minimal labeled bedroom trial plan (cross-room evaluation)

Goal: measure labeled cross-room accuracy of the deployed RF (original-room training) in the
bedroom, and collect enough labels to evaluate simple adaptation. Everything below is the
minimal protocol; nothing here has been run yet.

## Fixed setup

- Same two-node hardware as the baseline acquisition (TX radar1 + RX radar2, fixed placement).
- Record node placement (photo + distances) so it can be reproduced between repeats.
- CSI rate: adopted rate per Phase 2 decision (do not assume 5 Hz or 20 Hz; record whatever
  Phase 2 adopts, and keep it constant within the bedroom cohort).
- One participant, one room, one visit (matches the original-room cohort's granularity).

## Trials (labels from a participant-kept timestamped log; radar weak labels as cross-check)

| # | activity | duration | repeats | label |
|---|---|---|---|---|
| 1 | empty room, door closed | 10 min | 2 (one at start, one at end) | EMPTY |
| 2 | seated still in bed-side chair | 5 min | 2 | STATIONARY |
| 3 | standing still at fixed mark | 5 min | 2 | STATIONARY |
| 4 | slow walking on a fixed taped path | 5 min | 2 | WALKING |
| 5 | lying in bed, still | 10 min | 2 | STATIONARY (new posture; report separately as LYING) |
| 6 | entry/exit transitions (enter, stand 20 s, exit) | ~1 min each | 3 | VACANT/OCCUPIED phases from planned cues |

Total: about 2.5 hours including set-up and breaks. Repeat the whole block on a second day if
one more visit is affordable.

## Label protocol

- Participant keeps a timestamped log (phone clock photo-synced to host clock at start/end).
- Trial boundaries recorded as host_ns from the acquisition journal, not wall clock.
- Radar moving energy is logged alongside as a weak-label cross-check only (it detects motion,
  not stationary presence; it is not ground truth).
- Note confounders in the log: lighting changes, fan/HVAC, other people in adjacent rooms.

## Analysis once labels exist

1. Deployed RF (unadapted) macro F1 and occupancy accuracy/FPR on the bedroom trials.
2. Session-robust normalization variant (median/IQR from the bedroom session's own windows,
   labels unused), mirroring run-03's external-cohort adaptation.
3. Per-class shift table vs the original-room cohort (same scalar set as run-03).
4. LYING windows are reported separately; do not fold them into STATIONARY metrics silently.
