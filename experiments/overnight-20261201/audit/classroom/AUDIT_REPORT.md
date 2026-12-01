# Phase 1 Dataset Audit — Classroom acquisition-20261201T014041Z-classroom

Generated: 2026-12-01T06:12:22Z | tool: phantom_trial_audit.py (phantom-trial-audit-v1)
Trials journal sha256: `343b150f00e92bc4...` | offset wall-mono: 1796081063.8656s (+/-0.5s) | trim margin: 1.0s

## 1. Trial inventory

- Journal records: 82 (done 65, skipped 17)
- Verdicts: **valid 58**, questionable 6, invalid 1, skipped 17
- Repeats (r-suffix): 1 (['T002r1'])
- Total labeled duration (done): 2575.3 s (42.9 min)
- Usable independent trials: **58** covering **23** distinct label groups

## 2. Sensor stream inventory (hardware-independent parse)

| sensor | packets | span s | mean Hz | expected | max gap s | gaps>1s |
|---|---|---|---|---|---|---|
| radar1 | 68334 | 8092.27 | 8.444 | 10.0 | 1223.918 | 2 |
| accelerometer1 | 68133 | 8092.27 | 8.419 | 10.0 | 1277.798 | 1 |
| light1 | 68133 | 8092.27 | 8.419 | 10.0 | 1277.798 | 1 |
| csi1 | 131341 | 8092.26 | 16.23 | 20.0 | 1277.774 | 5 |
| radar2 | 68129 | 8092.16 | 8.419 | 10.0 | 1277.852 | 1 |

- Valid CSI packets inside valid trial windows: **46463** of 131341 total
- Zero JSON parse errors across 669,177 journal lines; all timestamps strictly monotonic.
- Both boards journaled one fault+resegment pair (the 2026-12-01 Wi-Fi dropout); no trial window intersects it.

## 3. Interruptions and timing consistency

- Outage: fault at journal ns 11357606709041 (02:33:41 UTC), recovery segment at 11358119194291 (02:33:41 UTC) -> 1 s dark window (board repositioning; between trials, zero label impact).
- Label alignment: trial wall clocks mapped to journal monotonic domain via mtime-anchored offset (both boards agree to <1 ms); worst-case uncertainty +/-0.5 s, guarded by a 1.0s trim margin inside every window.

## 4. Coverage

- Occupants (done): {'0': 3, '1': 43, '2': 19}
- P1 activities: {'sitting': 2, 'standing': 3, 'walking': 5, 'fast_walking': 3, 'hand_waving': 3, 'raising_hand': 2, 'bending': 2, 'squatting': 2, 'entering': 2, 'exiting': 2, 'sit_to_stand': 2, 'stand_to_sit': 2}
- P2 activities: {'sitting': 3, 'standing': 3, 'walking': 2, 'fast_walking': 2, 'hand_waving': 3}
- Spatial tags: {'between_nodes': 63, 'off_path': 1, 'outside_mmwave': 1}
- Activity distribution: {'bending': 2, 'both_entering': 2, 'both_exiting': 2, 'both_sitting': 2, 'both_standing': 2, 'both_walking': 2, 'empty_room': 3, 'entering': 2, 'exiting': 2, 'fast_walking': 5, 'hand_waving': 6, 'one_enters_one_stationary': 2, 'one_exits_one_stationary': 2, 'one_sitting_one_walking': 2, 'one_standing_one_walking': 1, 'raising_hand': 2, 'same_direction': 2, 'sit_to_stand': 2, 'sitting': 5, 'squatting': 2, 'stand_to_sit': 2, 'standing': 6, 'walking': 7}

## 5. Quality exclusions (preserved, not deleted)

- Invalid: {'T052': ['duration 3.6s < 5.0s']}
- Questionable: {'T001': ['short duration 5.6s'], 'T045': ['short duration 7.3s'], 'T049': ['short duration 7.4s'], 'T050': ['short duration 5.7s'], 'T051': ['short duration 5.7s'], 'T054': ['min sensor rate 0.85 < 0.9']}
- Rationale thresholds: min duration 5 s; valid rate >=90% expected; questionable 70-90% or gap 1-2 s; invalid gap >2 s.

## 6. Split audit (train/test frozen in dataset-manifest.json)

- Done trials: {'train': 55, 'test': 10}; label groups: 25; groups WITH a test member: 5; without: 20. The frozen test set covers only single-person core activities (sitting, standing, walking, fast_walking + two secondary); two-person and spatial-variant groups have train-only coverage and must be evaluated by grouped CV on train, never by touching test.
- Leakage checks: repeat chains share the root split (0 violations); no window overlap across splits (distinct trials by construction).
- Pattern deviations (expected t/t/te, repeats + skips shift positions; informational, not leakage): ["group (1, None, ('sitting',), 'between_nodes', None): test at repetition 2 of 5", "group (1, None, ('sitting',), 'between_nodes', None): test at repetition 5 of 5", "group (1, None, ('walking',), 'between_nodes', None): test at repetition 5 of 5", "group (1, None, ('fast_walking',), 'between_nodes', None): test at repetition 5 of 5"]
- **The test partition is FROZEN as of this manifest.** No model development may inspect test labels/features until final evaluation.

## 7. Suspects for mislabel review

- Two-occupant trials with a single labeled participant activity (independent-activity design allows this; flagged for review): []
- T001 (5.6 s) is a thin empty-room reference; T002 (60.1 s) and repeats carry the empty-room weight.

