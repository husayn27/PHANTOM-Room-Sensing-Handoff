# Phase 8 comparison (generated from run-01/results.json)

Status: EXPLORATORY_WITHIN_SESSION; independently validated: False.

The any-radar occupancy rule and decision-level fusion were designed after examining the B02-06 failure. B02-06 results are therefore not an independent test; simulated blind-radar scenarios reuse the same session.

## Static trials, 54 windows (leave-one-block-out experts)

Cell = macro F1 / occupancy accuracy / false-empty rate / no-decision rate. Radar-native has no activity classes, so its macro F1 is n/a.

| Scenario | Original CNN (phase 7 dual radar) | Radar-native (firmware presence, either radar) | Decision-level fusion (mean of experts) | Rule fusion (any radar) | Adaptive fusion |
|---|---|---|---|---|---|
| Recorded data, unmodified | 1.00 / 1.00 / 0.00 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: accelerometer and light removed | 1.00 / 1.00 / 0.00 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: 30% of CSI packets randomly dropped | 1.00 / 1.00 / 0.00 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 0.98 / 0.98 / 0.03 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: 50% of CSI packets randomly dropped | 1.00 / 1.00 / 0.00 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: CSI stream removed | 1.00 / 1.00 / 0.00 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: radar 1 replaced by its same-block empty-room recording (person outside radar 1 coverage) | 0.17 / 0.33 / 1.00 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 0.84 / 0.85 / 0.22 / 0.00 | 0.94 / 0.98 / 0.03 / 0.00 | 0.96 / 0.98 / 0.03 / 0.00 |
| SIMULATED: radar 1 stream removed | 0.00 / 0.00 / 0.00 / 1.00 | n/a / 0.94 / 0.00 / 0.00 | 0.98 / 0.98 / 0.03 / 0.00 | 0.94 / 0.98 / 0.03 / 0.00 | 0.96 / 0.98 / 0.03 / 0.00 |
| SIMULATED: radar 2 replaced by its same-block empty-room recording (person outside radar 2 coverage) | 0.54 / 0.74 / 0.39 / 0.00 | n/a / 0.94 / 0.00 / 0.00 | 0.84 / 0.85 / 0.22 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: radar 2 stream removed | 0.00 / 0.00 / 0.00 / 1.00 | n/a / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| SIMULATED: both radar streams removed | 0.00 / 0.00 / 0.00 / 1.00 | n/a / 0.00 / 0.00 / 1.00 | 0.75 / 0.80 / 0.14 / 0.00 | 0.00 / 0.00 / 0.00 / 1.00 | 0.75 / 0.80 / 0.14 / 0.00 |

## Event trials, recorded data (agreement with planned-cue occupancy per phase)

Phases follow planned cue times, not measured crossings.

| Trial | Phase | Windows | Original CNN (phase 7 dual radar) | Radar-native (firmware presence, either radar) | Decision-level fusion (mean of experts) | Rule fusion (any radar) | Adaptive fusion |
|---|---|---|---|---|---|---|---|
| B02-05-ENTRY_EXIT-A01 | 1 VACANT [2, 9] s | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| B02-05-ENTRY_EXIT-A01 | 2 OCCUPIED [13, 29] s | 13 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| B02-05-ENTRY_EXIT-A01 | 3 VACANT [36, 48] s | 9 | 1.00 | 0.00 | 0.67 | 0.56 | 0.56 |
| B02-06-ENVIRONMENT-A01 | 1 OCCUPIED whole trial s | 6 | 0.00 | 1.00 | 0.67 | 1.00 | 1.00 |
| B03-05-ENTRY_EXIT-A01 | 1 VACANT [2, 9] s | 4 | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| B03-05-ENTRY_EXIT-A01 | 2 OCCUPIED [13, 29] s | 13 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| B03-05-ENTRY_EXIT-A01 | 3 VACANT [36, 48] s | 9 | 0.89 | 0.00 | 0.56 | 0.56 | 0.56 |
| B03-06-ENVIRONMENT-A01 | 1 OCCUPIED whole trial s | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## B02-06 (radar 1 blind in the room), events under simulated sensor loss

Agreement in the OCCUPIED phase; 0.00 = false empty or no decision.

| Scenario | Original CNN (phase 7 dual radar) | Radar-native (firmware presence, either radar) | Decision-level fusion (mean of experts) | Rule fusion (any radar) | Adaptive fusion |
|---|---|---|---|---|---|
| Recorded data, unmodified | 0.00 | 1.00 | 0.67 | 1.00 | 1.00 |
| SIMULATED: radar 1 stream removed | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| SIMULATED: radar 2 stream removed | 0.00 | 0.17 | 0.17 | 0.00 | 0.00 |
| SIMULATED: both radar streams removed | 0.00 | 0.00 | 0.83 | 0.00 | 0.83 |
| SIMULATED: CSI stream removed | 0.00 | 1.00 | 0.17 | 1.00 | 1.00 |
| SIMULATED: 50% of CSI packets randomly dropped | 0.00 | 1.00 | 0.50 | 1.00 | 1.00 |
