# Phase 8 sensor ablation, run ablation-01

Status: EXPLORATORY_WITHIN_SESSION. Single session/room/person/placement. Radar experts and the CSI expert were trained on this same session's other blocks (deployed holdout-B0x engines), so results are optimistic relative to a new room, person or visit. Perfect scores are on 54 windows from 9 trials (3 per class).

Same 54 test windows (4 s, eval hop 4 s) and same 3 whole-block folds as run-02/run-03; deployed holdout-B0x engines; no held-out trial was seen by its fold's engine (guarded in code). Context (accelerometer/light) never votes on occupancy. In the adaptive rule it can only zero the CSI activity weight when the accelerometer reports vibration; tilt only reduces the reliability label. full_context = csi_dual_radar plus real context.

## Reproduction of run-02 (per-window probabilities)

- wifi: 54/54 windows matched, max |diff| 0.0
- radar: 54/54 windows matched, max |diff| 0.0
- combined_legacy: 54/54 windows matched, max |diff| 0.0
(wifi = CSI expert alone, radar = any_radar fusion on all experts, combined_legacy = adaptive fusion without context)

## Main results

Occupancy = fused label is not EMPTY (engine decide path). FPR = EMPTY called occupied; FNR = occupied called vacant. Latency: Expert predict_proba on precomputed features plus A.fuse; excludes feature extraction.

| condition | macro F1 [95% CI] | acc | occ acc | occ FPR | occ FNR | STATIONARY recall | decision ms (median/p95) |
|---|---|---|---|---|---|---|---|
| csi_only | 0.773 [0.489, 0.923] | 0.778 | 0.815 | 0.333 | 0.111 | 0.667 | 7.80 / 11.49 |
| radar1_only | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 7.77 / 11.21 |
| radar2_only | 0.943 [0.816, 1.000] | 0.944 | 0.981 | 0.000 | 0.028 | 0.833 | 7.74 / 8.91 |
| dual_radar | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 15.57 / 17.30 |
| csi_radar1 | 0.886 [0.556, 1.000] | 0.889 | 0.889 | 0.333 | 0.000 | 1.000 | 15.56 / 18.04 |
| csi_radar2 | 0.868 [0.547, 1.000] | 0.870 | 0.870 | 0.333 | 0.028 | 0.944 | 15.37 / 17.94 |
| csi_dual_radar | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 23.16 / 28.29 |
| full_context | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 23.25 / 26.57 |

Perfect scores (radar1_only, dual_radar, csi_dual_radar, full_context) are on 54 windows from 9 trials (3 per class); their CIs reflect trial resampling only and cannot show better-than-observed performance (ceiling).

### Alternative fusion strategies on the csi_dual_radar expert set (secondary)

| row | macro F1 [95% CI] | acc | occ acc | occ FPR | occ FNR | STATIONARY recall |
|---|---|---|---|---|---|---|
| csi_dual_radar@any_radar | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| csi_dual_radar@mean | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| csi_dual_radar@firmware_or (occupancy-only rule: never predicts WALKING) | 0.514 [0.467, 0.556] | 0.611 | 0.944 | 0.167 | 0.000 | 1.000 |

## Paired differences (cluster bootstrap, per-fold gains in order B01 B02 B03)

| condition | vs csi_only gain [95% CI] | folds | vs dual_radar gain [95% CI] | folds |
|---|---|---|---|---|
| radar1_only | +0.227 [+0.077, +0.511] | +0.55 +0.18 +0.06 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| radar2_only | +0.170 [-0.041, +0.454] | +0.55 +0.18 -0.13 | -0.057 [-0.184, +0.000] | +0.00 +0.00 -0.18 |
| csi_radar1 | +0.112 [+0.054, +0.165] | +0.10 +0.18 +0.06 | -0.114 [-0.444, +0.000] | -0.44 +0.00 +0.00 |
| csi_radar2 | +0.095 [+0.000, +0.165] | +0.10 +0.18 +0.00 | -0.132 [-0.453, +0.000] | -0.44 +0.00 -0.06 |
| csi_dual_radar | +0.227 [+0.077, +0.511] | +0.55 +0.18 +0.06 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| full_context | +0.227 [+0.077, +0.511] | +0.55 +0.18 +0.06 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| csi_dual_radar@any_radar | +0.227 [+0.077, +0.511] | +0.55 +0.18 +0.06 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| csi_dual_radar@mean | +0.227 [+0.077, +0.511] | +0.55 +0.18 +0.06 | +0.000 [+0.000, +0.000] | +0.00 +0.00 +0.00 |
| csi_dual_radar@firmware_or | -0.260 [-0.395, -0.023] | +0.01 -0.31 -0.39 | -0.486 [-0.533, -0.444] | -0.53 -0.49 -0.44 |

## Context (condition full_context)

Of 54 test windows, context flags fired on 0 (accelerometer vibration 'disturbed' on 0, tilt 'moved' on 0). Only 'disturbed' changes the adaptive fusion output (it zeros the CSI activity weight); no window was disturbed, so full_context is identical by design to csi_dual_radar on these windows.

## Transition behaviour on ENTRY_EXIT trials (planned cues, not measured crossings; n=2)

* = the condition was already in the cued state at the cue time, so a 0.0 s latency is a pre-existing state, not a reaction to the cue.

### B02-05-ENTRY_EXIT-A01 (116 decisions, 0.4 s hop)

| condition | enter@10 s → OCCUPIED | still@20 s → STATIONARY | exit@30 s → VACANT |
|---|---|---|---|
| csi_only | 0.0 s * | 0.0 s * | 12.8 s * |
| radar1_only | 3.6 s | 0.0 s * | 8.8 s |
| radar2_only | 0.0 s * | 0.0 s * | 13.6 s |
| dual_radar | 0.0 s * | 0.0 s * | 13.6 s |
| csi_radar1 | 0.0 s * | 0.0 s * | 12.8 s |
| csi_radar2 | 0.0 s * | 0.0 s * | 13.6 s |
| csi_dual_radar | 0.0 s * | 0.0 s * | 13.6 s |
| full_context | 0.0 s * | 0.0 s * | 13.6 s |

Basis: Planned cue times (enter 10 s, stand still 20 s, exit 30 s), not measured crossings. Latency is window-end decision time minus cue time; causal 4 s windows at 0.4 s hop; the matching state must persist for all decisions in the next 2 s.
Context on this timeline: flags on 0/116 windows, accelerometer 'disturbed' on 0; full_context output is identical to csi_dual_radar on every window.

### B03-05-ENTRY_EXIT-A01 (116 decisions, 0.4 s hop)

| condition | enter@10 s → OCCUPIED | still@20 s → STATIONARY | exit@30 s → VACANT |
|---|---|---|---|
| csi_only | 2.0 s | 4.4 s | not detected |
| radar1_only | 4.8 s | 2.0 s | 11.2 s |
| radar2_only | 1.6 s | 4.8 s | 13.6 s |
| dual_radar | 1.6 s | 3.6 s | 13.6 s |
| csi_radar1 | 2.0 s | 3.6 s | not detected |
| csi_radar2 | 2.0 s | 4.4 s | 17.6 s |
| csi_dual_radar | 2.0 s | 4.0 s | 13.6 s |
| full_context | 2.0 s | 4.0 s | 13.6 s |

Basis: Planned cue times (enter 10 s, stand still 20 s, exit 30 s), not measured crossings. Latency is window-end decision time minus cue time; causal 4 s windows at 0.4 s hop; the matching state must persist for all decisions in the next 2 s.
Context on this timeline: flags on 0/116 windows, accelerometer 'disturbed' on 0; full_context output is identical to csi_dual_radar on every window.

## Cross-room

NOT_MEASURED (Bedroom recordings are unlabeled).

## Limitations

- Within-session: all experts were trained on other blocks of this same visit/room/person/placement; these are ablation mechanics, not deployed cross-room accuracy.
- 9 test trials (3 per class); cluster-bootstrap CIs cannot represent between-session variance.
- The adaptive rule makes dual radar and any radar+CSI combination identical for occupancy whenever a radar is present (occupancy = any radar), so CSI adds only activity discrimination on top of radar.
- Entry/exit latencies use planned cue times and causal 4 s windows, so ~0-4 s of pre-cue data is in every post-cue window; latencies near 0 mean the state was already detected at the cue.
- Decision latency excludes feature extraction and is measured on this host (median over 54 windows).
