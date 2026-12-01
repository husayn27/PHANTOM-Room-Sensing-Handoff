# NEW-H / Phase-10 — Four-ESP32 acquisition protocol (physical)

Status: READY FOR EXECUTION (pending user hardware gate). This document is the
binding procedure for the first four-node dataset. It encodes every lesson
from the two-node mission (Ph1-Ph14): position confounds, trial counts,
fold noise, drift, and the frozen-test discipline.

## 0. Preconditions (hardware gate — user approval required before flashing)

1. Firmware with multi-link payload extension on all four nodes
   (byte19 = node_id, byte20 = epoch parity; tx_seq stays at offset 15 —
   legacy RX compatible, per `docs/PHANTOM_MULTILINK_ARCHITECTURE.md`).
2. `NodeRegistry` file for the deployment (roles per topology phase).
3. `RoomGeometry` file measured with a tape (±5 cm), zones declared.
4. Studio reachable on port 8777 for live monitoring (mode: LIVE).

## 1. Topology ladder

Execute in order; each stage must pass its MEASURE gate before proceeding.

| Stage | Topology | Links | Target per-link rate |
|---|---|---|---|
| T1 | 1 TX + 3 RX | 3 | 100 Hz (TDMA 40 ms/4 slots, one TX) |
| T2 | 2 TX + 2 RX | 4 | 50 Hz |
| T3 | 4 TRX | 12 | 25 Hz |

## 2. MEASURE gates per stage (record into `phase10-measure-<stage>.json`)

- Achieved link rate per link (LinkHealth.achieved_hz) ≥ 90% of target.
- loss_rate ≤ 5% per link over a 10-min empty-room soak (reposition nodes
  once and re-soak if violated; twice → abort stage, investigate).
- dup_rate ≤ 1%; first_word_invalid_frac ≤ 2%; crc_bad_frac ≤ 1%.
- Clock sync: host_ns − device_us offset EWMA stable (drift < 50 µs/min).
- RSSI per link recorded (no gate; distribution informs quality_score
  calibration).
- RepositionWatcher false-alarm rate over 30 min empty: record drift
  distribution; calibrate threshold to ≥99th percentile × 1.2 (replaces the
  placeholder 0.05).
- quality_score calibration: verify monotone ordering against the injected
  faults in §6.

## 3. Trial matrix (per stage; T3 is the primary dataset)

Activities (same 12-class set as the two-node corpus for comparability):
standing, sitting, walking, fast_walking, hand_waving, raising_hand,
squatting, bending, entering, exiting, sit_to_stand, stand_to_sit.

- **Repetitions: ≥5 trials per class** (two-node lesson: 2-5 trials/class
  made fold noise dominate; 5 is the minimum for the paired-seed protocol,
  8 preferred where session time allows).
- **Position variation (confound breakers, Ph9/Ph14 lesson):** each activity
  recorded at ≥2 distinct spots mapped to DIFFERENT zones where the room
  allows; statics (sitting/standing) at ≥3 spots including swapped spots
  (sit where standing was recorded and vice versa).
- Occupancy: EMPTY (5 soak trials), 1-person (full matrix), 2-person
  (walking/sitting/standing × 2 spots × 3 reps; count labels).
- Trial duration 60 s continuous; activity segment marked with t0/t1 as in
  the two-node labels schema.

## 4. Split declaration (BEFORE data inspection)

- Trial ids assigned sequentially at acquisition.
- Every 5th trial per class → frozen test; remainder → train. Written into
  the labels JSON at acquisition time and never revised.
- The two-node frozen test remains a separate legacy artifact.

## 5. Metadata schema (labels JSON per stage)

Extends the two-node schema: `{schema: "phantom-labels-multilink-v1",
topology, registry_file, room_geometry_file, firmware_git, trials: {T###:
{split, activity, occ, n_people, spot, zone, grid_t0, grid_t1, notes}}}`.
Predictions are never ground truth; human annotation at record time only.

## 6. Fault-injection runs (NEW-G calibration, T3 only)

1. Kill one RX node for 2 min mid-soak → expect link-mask inference, health
   drop, no crash; loss appears in PacketMatcher.loss_report.
2. Kill one TX → topology degrades T3→8 links; Studio must surface the
   topology change (NEW-I).
3. Move one node 30 cm → RepositionWatcher alarm within sustain gate;
   re-measure node_xy, verify alarm clears after reference update.

## 7. Abort / quality criteria

- Any MEASURE gate failed twice → stage aborts, hardware investigation.
- CSI rate collapse across ALL links simultaneously → check Wi-Fi
  environment (interference) before blaming hardware; log channel scan.
- Session logs and raw streams are append-only, read-only after capture.

## 8. Deliverables of Phase-10

`data/multilink/<stage>/` streams + labels JSON; measure JSONs; calibrated
RepositionWatcher thresholds; the first paired-by-seed evaluation of NEW-D
candidates vs the classical baseline (MULTILINK_MODELS.md protocol); zone
arm evaluation (SPATIAL_INTELLIGENCE.md); teacher-student arms
(TEACHER_STUDENT.md). Only then: performance claims.
