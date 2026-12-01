# Phase 2 Frozen Baseline — deployed models on classroom ground truth

Generated: 2026-12-01T06:17:28Z | schema phantom-baseline-eval-v1
Source of predictions: the deployed stack's OWN recorded live decisions (`experiments/classroom/live-sessions/session-20261130-204102.jsonl`, 19904 ticks). No re-inference, no retraining. UNKNOWN -> abstain.
Trials scored: 64 (valid+questionable; windows from the frozen dataset manifest).

## Headline: cross-environment transfer

| modality | tick occ acc | trial occ acc | false-vacant | false-occupied | 3-class acc | 3-class macro F1 |
|---|---|---|---|---|---|---|
| wifi | 0.8904 | 0.9219 | 0.0808 | 1.0 | 0.8276 | 0.6008 |
| radar | 0.932 | 0.9531 | 0.0506 | 0.605 | 0.7995 | 0.657 |
| combined | 0.9292 | 0.9375 | 0.0547 | 0.57 | 0.8431 | 0.698 |
| radar1 | 0.8611 | 0.9375 | 0.1338 | 0.295 | 0.5734 | 0.5227 |
| radar2 | 0.9072 | 0.9375 | 0.0814 | 0.445 | 0.8003 | 0.6781 |
| csi1 | 0.9013 | 0.9636 | 0.0987 | None | 0.8329 | 0.5928 |
| cnn | 0.901 | 0.8906 | 0.0751 | 0.84 | 0.726 | 0.558 |

Original-room within-session reference (phase8 results.json, EXPLORATORY, not independently validated): adaptive/any_radar/radar experts occupancy 1.0; csi_v2_dynamic (deployed wifi RF lineage) 0.796; p7_dual_cnn 1.0.

## Reading the transfer gap

- Radar occupancy: 1.0 -> 0.932 tick (0.953 trial). Degradation is modest for presence detection but the empty-room behavior changed sharply: 60.5% of empty-room ticks were called occupied. With only 3 empty trials and participants waiting immediately outside, through-wall/doorway adjacent-space detection is the likely mechanism; treat empty-room false-occupied rates as inflated by adjacent-space activity, not pure noise.
- Wi-Fi CSI RF: 0.796 (within-session) -> 0.890 tick / 0.922 trial occupancy, and 0.828 3-class — BUT it called every empty-room tick occupied (false-occupied 1.0). The model never saw a classroom empty room; its 'empty' class is room-specific. This is the canonical cross-environment Wi-Fi failure and the motivation for empty-reference normalization (Phase 10).
- Combined stays the strongest 3-class pipeline (0.843 acc); CSI carries activity structure the radars lack (radar1-only 0.573).
- phase7 CNN (cnn): 0.726 3-class, 0.840 false-occupied — weakest transfer.

## Entry detection latency (first sustained OCCUPIED, n<=2 entry trials; +/-0.5 s alignment uncertainty)

```json
{
 "wifi": {
  "n": 2,
  "median": 0.8,
  "max": 0.8
 },
 "radar": {
  "n": 2,
  "median": 4.0,
  "max": 4.0
 },
 "combined": {
  "n": 2,
  "median": 4.4,
  "max": 4.4
 },
 "radar1": {
  "n": 2,
  "median": 4.0,
  "max": 4.0
 },
 "radar2": {
  "n": 2,
  "median": 6.0,
  "max": 6.0
 },
 "csi1": {
  "n": 2,
  "median": 0.8,
  "max": 0.8
 },
 "cnn": {
  "n": 1,
  "median": 0.8,
  "max": 0.8
 }
}
```
Wi-Fi/CSI detected entry ~0.8 s; radars 4-6 s. Tiny sample; treat as hypothesis for the transition-latency study, not a measured capability.

## Stability and calibration

- wifi: mean flip rate 0.0186 per tick transition; mean p_occupied 0.8623 (uncalibrated).
- radar: mean flip rate 0.0068 per tick transition; mean p_occupied 0.9242 (uncalibrated).
- combined: mean flip rate 0.0086 per tick transition; mean p_occupied 0.9242 (uncalibrated).

## Verdict

The deployed stack transfers PRESENCE detection to the classroom with modest loss but transfers EMPTY-ROOM rejection badly (wifi worst). Activity structure transfers best through the combined pipeline. All subsequent experiments are measured against this table as the immutable baseline.
