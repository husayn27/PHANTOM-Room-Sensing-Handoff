# PHANTOM Phase 7: real guided recording is ready

## Start here

Open **http://127.0.0.1:8773**. The original live dashboard remains at
http://127.0.0.1:8772. Firmware and the physical collector are unchanged.

1. Keep the ESP32s fixed about 2–3 m apart, with the occupied area between them.
   Place the two radars about 1–1.5 m high, facing the area from different sides,
   not directly at each other. Do not obstruct antennas with metal.
2. Secure the accelerometer to a fixed support, not a person. Expose the light
   sensor to room lighting, away from the monitor and direct sunlight. Mark one
   stationary-person spot and a short walking path. Keep placement unchanged.
3. Enter a room ID and anonymous participant IDs (`P01`, or `P01,P02` if two
   people will participate), check the placement box, and confirm setup.
4. Press **Start next trial**. For the first EMPTY trial, everyone leaves during
   the **20-second preparation** period and remains outside for **30 seconds**.
5. After each saved trial, confirm whether the actual activity matched the
   instructions. A mismatch is excluded and retried. A confirmation cannot
   override failed acquisition quality.

Keep the browser awake and within sight/hearing. The Start click enables short
start/end tones where browser audio is permitted; the visual countdown is the
primary cue. Never unplug or move sensors during a trial.

Three blocks are provided, each with EMPTY, one stationary person, one walking
person, two people, entry/exit and environmental disturbance. Skip the two-person
trial if a second participant is unavailable; do not substitute one person.
Disturbance trials require a description and the actual human count. An operator
switching lights inside the room is not an empty-room example.

Entry/exit uses visible timed cues: outside initially, enter at 10 s, stand at
20 s, exit at 30 s, remain outside until 50 s. These are planned cues, **not
measured crossing times**. Entry/exit and disturbance trials are retained as
separate event/robustness experiments, not given false static occupancy labels.

Current real output: `recordings/phase7/P7-S01/`. No labeled trial was started
on the operator's behalf. Setup and subsequent review are intentionally left
for the operator. One session means one independent recording visit, not one
trial or block; later sessions must use new output directories.

## Reused infrastructure and data contract

- `phantom_guided_five.py` follows the existing paired collector's two
  hash-chained journals and raw byte files. It opens **no serial ports**.
- Existing `phantom_recording` canonical JSON, append-chain, checksum and
  exclusive-write utilities and the studio's guarded loopback HTTP handler are
  reused. The original six-stream recording/training contract is unchanged.
- New `phantom-five-stream-v1` trials store declared metadata, source identity
  and common host-clock domain, exact preparation/recording boundaries,
  original packet timestamps/sequences/raw encodings, copied raw receipts,
  quality events, a completion manifest and a manifest-bound operator review.
- The scheduler waits for both source readers to pass the end boundary before
  sealing. Preparation/post-trial samples cannot extend the activity label.
  Trial raw files may start/end with fragments at receipt boundaries; complete
  decoded packet encodings and the original continuous source are preserved.
- Cancelled, incomplete, unreviewed and failed-quality trials are never accepted
  as training examples. Source failures disable recording.

## Timing and physical reliability validation

The real 30-second, explicitly UNLABELED readiness probe is stored under
`experiments/phase7-20261128/unlabeled-readiness-probe/quality-only/`.
It passed checksums, hash-chain boundaries, raw-byte coverage and decoded
packet parity. It is outside the real labeled dataset and is not training data.

| Stream | Samples | Observed rate | Maximum arrival gap |
| --- | ---: | ---: | ---: |
| Radar 1 | 300 | 10.000 Hz | 125 ms |
| Radar 2 | 300 | 10.000 Hz | 183 ms |
| CSI | 149 | 4.973 Hz | 226 ms |
| Accelerometer | 298 | 9.944 Hz | 141 ms |
| Light | 298 | 9.944 Hz | 141 ms |

All interior 5 Hz receipt-time grid points had all five streams available.
No sequence gaps or recorded quality faults occurred in this short probe.
Clock-fit maximum residuals were approximately 25/73/21/38/38 ms respectively.
This is short-run evidence, not a long-duration reliability guarantee.
Phase 6 already observed occasional CSI gaps and malformed serial lines.

Health requires at least 90% expected arrivals and no gap over 750 ms.
Clock slope estimates require at least 20 seconds of history, rather than
mistaking short-window USB buffering variation for oscillator drift.
Alignment is causal, using the latest received sample at or before each
5 Hz grid point, no older than 250 ms. Missing values are null, never zero-filled.

**Physical measurement-time synchronization remains unverified.** Both host
journals share a monotonic clock, but ESP32 clocks have independent origins.
Radar timestamps refer to bridge receipt, not internal radar sampling. Exact
radar packet loss is unobservable. The interface shows measured rates, coverage,
clock-fit diagnostics, current and aligned values, and explicit timing limits.

## Training and evaluation gate

`phantom_five_research.py` provides `audit`, `freeze` and `compare`.
Readiness is currently **BLOCKED**, with zero accepted real labeled recordings.
No model has been trained, no performance metrics exist, and live prediction
is UNKNOWN with confidence and individual attribution unavailable.

Prespecified comparisons: CSI only, radar 1 only, radar 2 only, dual radar and
all five modalities, each using Random Forest and 1D CNN. The adapter reuses
existing model fitting, calibration, leakage validation, checkpoints and metrics.
Input widths are 57 CSI channels including RSSI, 8 per radar, 3 acceleration
axes and 1 light ADC channel. Four-second windows do not overlap and have
two-second recording-boundary guards.

The initial minimum is five independent visits with at least three accepted
recordings per static class (EMPTY, STATIONARY, WALKING, TWO_PEOPLE) per visit:
two fit sessions, one validation, one calibration and one held-out test.
This is a readiness minimum, not proof of sufficient statistical power.

An explicit split uses the existing `phantom-grouped-split-v1` schema,
`group_by: ["session"]` at minimum, explicit session lists under `train`,
`validation`, `calibration`, `test`, and `independent_visits_confirmed: true`.
Participant/room disjointness can additionally be required. If the same people
or room cross partitions, results must not be called cross-person/cross-room
generalization. Renaming continuous trials does not create independent visits.

The freeze binds code, approved recording manifests/reviews, split and fixed
training budget. A dataset-level freeze/exposure ledger prevents silently
rerunning the same held-out test for tuning. Acquisition-time overlap across
partitions is rejected even when folder names differ.

Normalization is fit on training only; validation controls CNN stopping;
dedicated calibration controls confidence/abstention. All prespecified models
are reported, never selected using test scores. Alignment-invalid held-out
windows remain UNKNOWN in metric denominators. Outputs include macro F1,
confusion matrices, per-class recall, recording-level results, and CPU median/
p95 inference latency with preprocessing/acquisition excluded explicitly.

Model comparisons are not live deployment. Validated real checkpoints and an
explicit compatibility/promotion step are still required before replacing
UNKNOWN on the live dashboard. Modality ablations are defensible comparisons,
not causal per-sensor explanations.

## Checks and evidence

Evidence is under `experiments/phase7-20261128/outputs/`: real acquisition probe,
readiness audit, focused/full regression logs, DOM assertions, rendered live
studio and accessibility audit. The new guided DOM suite has 19 assertions.
The complete Python suite passes 179 tests in 109.269 seconds; all six Node
dashboard suites pass 129 assertions.
The browser audit reports 19 passes, zero WCAG 2 A/AA violations and zero
incomplete checks. `final-verification.json` records final test counts and
preservation of all 84 backed-up pre-Phase-7 host files and protected artifacts.
