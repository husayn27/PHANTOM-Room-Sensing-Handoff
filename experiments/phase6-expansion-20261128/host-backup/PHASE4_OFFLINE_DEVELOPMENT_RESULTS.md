# PHASE 4: offline six-sensor development

## Outcome and scope

Implemented a separate six-stream recording, fusion, research, and recording-studio
pipeline. No hardware was accessed, opened, reset, flashed, moved, or deployed.
The four ESP32s and three mmWave units remain unavailable for physical validation.
No deployed model existed at the start; no model has been installed by this phase.

**This is an offline software milestone, not a validated six-sensor hardware product.**
The mmWave model, binary protocol, baud rate, output semantics, and latency are
unknown. `canonical-json-v1` is an explicit adapter contract, not claimed compatibility
with any radar. All new research checkpoints are marked `research_only=true`,
`deployable=false`, and remain outside `models/`. The studio always reports UNKNOWN,
with confidence unavailable, because it does not deploy those research models.

Source: `/Users/shivam/esp/phantom-hardware`.
Artifacts: `experiments/phase4-20261119/`.
Earlier Phase 2/3 reports remain authoritative for physical data and accuracy.

## Preservation and legacy behavior

- Before implementation: 52 host files backed up, 4,779 protected files hashed.
- Protected roots: `datasets`, `recordings`, `backups`, `firmware-experiments`,
  `models`, `esp-csi`, and overnight/Phase 2/Phase 3 experiments. Generated Python
  caches and `.git` internals are excluded from this content comparison.
- All protected files remain unchanged; no new files were added inside those roots.
  The 52 backup checksums pass. Original reports, labels, splits, references,
  recordings, firmware evidence, and prior checkpoints remain unchanged.
- Exactly two existing host files changed: `presence_ml.py` and
  `presence_compare.py` now exclude **S04** before reading training windows.
  This closes the legacy calibration-leakage gap identified in Phase 3.
  It does not change classifier hyperparameters, feature definitions, live policy,
  collector settings, or saved splits. These legacy trainers are still not
  calibrated deployment trainers.
- All other implementation is in new `phantom_*.py`, `phantom_studio.html`,
  `test_phantom_phase4.py`, and `test_phantom_studio.cjs`.
- No packages were installed. No remote data was posted. This workspace is not a
  Git repository, so there is no fabricated commit or Git diff.

The authoritative final protection check and output inventory are in
`experiments/phase4-20261119/outputs/final-manifest.json`.
The pre-edit copies are in `host-backup/`. Any future rollback must compare current
hashes before restoring only the intended two files; do not run earlier rollback
scripts over Phase 4 changes. No rollback has been applied.

## Implemented recording and integrity contract

### `phantom_recording.py`

- Six explicitly identified slots: three CSI RX and three mmWave streams.
- One declared common monotonic host-clock domain. Every accepted packet carries
  sensor identity, sequence, host nanoseconds, optional **unwrapped** device
  microseconds, and modality-specific values.
- CSI: 56 nonnegative amplitudes, channel, RSSI. mmWave: reported presence boolean,
  nonnegative motion, distance in metres. Radar presence is **not ground truth**.
- Session, room, recording, operator, acquisition mode, firmware cohort, activity,
  count, notes, and explicit EMPTY-reference declaration are saved with full config.
  Future placement/person/environment details can be included in metadata, but
  the current schema does not enforce a complete physical survey.
- JSON schema/finite checks, per-sensor monotonic sequence/time checks, gap counters,
  connection events, missing sensors, duplicate rejection, and a reset latch that
  requires a new recording instead of silently recovering into the same stream.
- Exclusive directory creation, append-only hash-chained event journal, flush/fsync,
  start/config hash, and an automatically sealed manifest on normal stop.
- Malformed/rejected input is bounded and audited separately. It is not silently
  inserted into the accepted stream. Extra malformed or duplicate packets need
  not invalidate an otherwise complete accepted window; rejected counts remain visible.
- Reinspection recomputes hashes, counters, ordering, identity, and file integrity.
  Partial recordings are reviewable if their journal is intact, but are excluded
  from training/export. Truncated/corrupt journals fail closed, without repair.
  A manifest/hash chain detects changes; it is not a cryptographic signature against
  an adversary who can rewrite the entire local artifact set.

### `phantom_adapters.py`

- Explicit bridge from the existing signed-I/Q decoder to canonical CSI.
  It requires a verified RX identity and original common-host timestamp.
  It never substitutes the transmitter source MAC.
- Canonical JSON adapter with bounded input. No vendor binary decoder is invented.
- Bounded asynchronous intake queue, explicit/audited overflow, drain-before-seal,
  and incomplete-recording preservation on writer failure.
- No serial port I/O, auto-reset, configuration writes, or retry loop is hidden
  in these interfaces. Actual multi-port transport remains future adapter work.

### Label review and export

Label corrections append to a separate hash-chained review journal, with original
manifest hash, old/new labels, operator, reason, and optimistic-concurrency head.
Original labels and data are unchanged. File locks serialize review/export.
Verified recording exports use a new directory, preserve original files and audit
history, and include effective labels and file hashes in `export.json`.

Exports are **recording-level derivatives**, not a relocatable all-in-one training
dataset package. A training index must also identify the required room profile and
its original reference provenance. Reference/profile paths are currently absolute.

## Causal fusion and explicit room adaptation

### `phantom_fusion.py`

- Bounded per-sensor buffers and a 5 Hz trailing-window grid.
- Window options 2/4/8/12 seconds; default 4 seconds. Nearest unused packet within
  ±150 ms is selected, with **no packet at or after the decision timestamp**.
  Matching either side of an internal grid centre avoids false loss caused by
  tiny jitter. It does not use future decision samples.
- Missing masks, aligned coverage, age, counter gaps, maximum gap, channel mismatch,
  connection state, declared timing uncertainty, and reference age are explicit.
  Default validity requires every sensor, coverage ≥75%, freshness/gaps ≤1 second,
  valid prior references, and uncertainty within tolerance.
- Receipt-time alignment is not proof of simultaneous physical measurement.
  `physical_sync_verified` remains false. Fixture uncertainty is an invented test
  parameter, not a measurement of the real equipment.
- Explicit EMPTY references require ≥10 seconds per stream, adequate coverage,
  continuous counters/channel, no rejects/disconnects, matching room/cohort/mode/
  configuration/clock domain, and completion before the inference window.
- Fixed per-channel median/MAD normalization, with documented floors:
  CSI 0.05 dB, radar 0.1 canonical units. No current-window refitting.
- Baseline-relative change and age warnings do not distinguish occupancy from
  environmental/gain drift, and never trigger automatic calibration.
- “Few-shot adaptation” here means a newly approved immutable **reference version**
  with parent hash, not automatic model-weight fine-tuning.
- A correction to reference labels invalidates the previous approval. A new
  profile must be explicitly approved; a corrected non-EMPTY reference is refused.
- Feature fusion: 537 mean/std/delta/coverage features; CNN input 183 channels ×
  20 grid positions at the default window, including six missingness channels.
- Decision fusion supports explicit weights, required sensors, quorum, freshness,
  confidence threshold, and agreement. Missing required inputs or disagreements
  yield UNKNOWN. It averages probabilities, never multiplies correlated evidence.
  Decision fusion itself is experimental and uncalibrated.

No intensity-to-person-count rule is introduced. Count metadata and TWO_PEOPLE
recordings are supported, but no operational count model is enabled or validated.

## Training and reproducibility

### `phantom_train.py`

Inputs are verified new-format recordings and explicit room profiles, via an index.
No old physical recording is relabeled or converted into fabricated multi-sensor truth.

- Whole-session outer folds and leave-one-room-out outer folds.
- Within each outer fold: separate fit sessions (at least two), tuning session,
  calibration session, and assessment group. Source/recording/session overlap checks
  run between all four partitions. No random-window split.
- S05/S06 are refused by the metadata preflight before raw packet reads.
  When S04 exists it is calibration-only, never fit/tune/assessment.
  A room containing S04 is not assessed as a held-out room using that same S04.
- With no S04, as in the fixtures, dedicated calibration/tuning sessions are chosen
  deterministically from the remaining development sessions.
- RF and temporal RF: seed 1729, 100 trees in the measured run, leaves 1 versus 4
  selected on tuning **recording** macro-F1.
- Temporal context: trailing three windows, reset at recording boundaries, invalid
  windows, and gaps; no future rows contribute.
- CNN: small two-layer 1D convolution network, CPU deterministic training,
  AdamW, 12-epoch maximum in the measured run, learning rates .001/.003,
  class weighting, whole-session tuning loss, patience 5, restored best weights.
- Recording-weighted temperature calibration on a separate calibration session;
  thresholds .6/.7/.8/.9, selected for recording coverage under the calibration
  EMPTY-FPR constraint. If no threshold is feasible, decisions abstain.
- Calibration fitting/threshold selection uses quality-valid calibration windows.
  Invalid assessment windows remain UNKNOWN in denominators. Full calibration
  selection is optimistic and does not certify physical confidence.
- Window and strict-majority recording confusion, per-class recall/FPR/FNR,
  UNKNOWN rates, and recording-weighted probability reliability diagnostics.
- Exclusive experiment/checkpoint directories, trial journal, config, seeds,
  source/environment/data/profile hashes, split membership, temperatures,
  thresholds, and manifest. RF requires explicit trusted-pickle consent to load;
  CNN uses weights-only loading. Reload probability parity is checked.
- LIVE recordings default to 2-second boundary guards; SIMULATION defaults to zero.
  Guards can be declared in metadata. Reference captures are never training truth.

Leave-one-room-out here includes the held-out room's separately approved empty
reference. It is **new-room inference with empty-room calibration**, not zero-shot
room generalization. Shared references and within-session dependence remain.

### Measured software fixtures

The deterministic fixture has 3 synthetic rooms, 9 sessions, 54 labeled recordings
(18/class), three separate references, and 270 windows. It includes correlated
temporal noise, receiver-specific shapes, room offsets, activity modulation, and
small timestamp jitter. It is deliberately constructed software input, not a
validated simulator of human CSI or mmWave physics.

Final authoritative runs:
`research-release/` and `research-release-reproduced/`.
Each evaluates 12 outer folds (9 session, 3 room), three model families,
72 tuning trials, and 36 research-only checkpoints.
`outputs/measured-results.json` contains exact final metrics, reproducibility,
and scoped local CPU timing.

All 270 fixture windows passed the configured quality gate. Both complete runs
produced **identical report metrics and identical checkpoint weight hashes**.
All 36 checkpoint reloads had maximum probability difference **0**.
The final run's recorded source hashes match the final implementation.
Elapsed training/evaluation time was 19.616 s and 20.654 s on this Mac.

Mean outer-fold recording metrics, **software fixtures only**:

| Holdout | Model | Macro-F1 | UNKNOWN | Standing recall | Walking recall |
|---|---|---:|---:|---:|---:|
| Session | RF | 1.0000 | 0.00% | 1.0000 | 1.0000 |
| Session | Temporal RF | 0.9877 | 1.85% | 1.0000 | 0.9444 |
| Session | CNN | 0.3148 | 66.67% | 0.2222 | 0.6111 |
| Room + empty reference | RF | 0.9899 | 1.85% | 0.9444 | 1.0000 |
| Room + empty reference | Temporal RF | 0.9798 | 3.70% | 0.9444 | 1.0000 |
| Room + empty reference | CNN | 0.2088 | 74.07% | 0.1667 | 0.3333 |

All six rows have mean recording EMPTY FPR 0 on these constructed fixtures.
For the CNN, high abstention makes that observation especially insufficient as a
success criterion. Exact per-fold confusion and probability diagnostics are retained.

Local single-window inference, 10 warmups/100 measurements:

| Model | Median / p95 | Saved weight bytes |
|---|---:|---:|
| RF | 4.421 / 4.842 ms | 15,814 |
| Temporal RF | 4.524 / 7.668 ms | 16,107 |
| CNN | 0.105 / 0.137 ms | 41,237 |

These timings include matrix/tensor conversion and model execution on a
**precomputed fixture window**, not acquisition, room normalization/alignment,
calibration policy, plotting, or observation delay. Temporal context is reset for
this microbenchmark. These tiny fixture-trained forests are not comparable to
Phase 3's physical-data forest size/timing, and no Raspberry Pi claim is made.

High RF fixture scores do not establish physical accuracy or superiority to CNN.
The CNN's substantial abstention is retained, not hidden or “fixed” by selecting
on outer assessment labels. No physical gain over Phase 3 is claimed.
No window-independent confidence interval, person-count accuracy, transition
delay, Raspberry Pi performance, or cross-person generalization is claimed.

## Recording studio

`phantom_studio.py` / `phantom_studio.html` provide:

- LIVE canonical intake, clearly marked SIMULATION, and historical REPLAY/review.
- New recording metadata, start/stop/seal, fixture generation restricted to SIMULATION.
- Six health cards, loss/coverage/gaps, timestamps/uncertainty, baseline age and
  warnings, explicit missing-confidence state, and no invented trained predictions.
- Replay seek, explicit profile selection, EMPTY-reference approval, versioned
  adaptation, audited label correction, and verified derivative export.
- Bounded active telemetry buffers; sealed recording integrity data is cached
  using file size/mtime changes. Very large sealed recordings are still loaded
  in memory at review time; indexed/streaming long-session replay is not implemented.
- Loopback binding, Host/Origin/token checks, bounded JSON requests, timeouts,
  controlled workspace paths, and no external scripts. The token is a local
  same-origin/CSRF boundary, not multi-user authentication.
- Failed requests clear displayed sensor readiness and force UNKNOWN.

Browser evidence is in `outputs/browser-*.json` and `studio-replay.png`.
Initial browser interactions verified replay/profile use, simulation start/stop,
label correction/export, and explicit calibration. The final server also returned
all six valid/100%-coverage health cards through the rendered page's request function.
Final repeated pointer actions and the full-page screenshot attempt encountered
browser timeouts; they are not reported as a clean final pointer-based E2E pass.
The final replay accessibility snapshot was saved successfully, as was the final
accessibility audit: **19 passes, zero violations, zero incomplete checks** for
the requested WCAG 2 A/AA tags. This is an automated scan of one state, not an
accessibility certification. The earlier incomplete region-role check was fixed.
After stopping the owned server, browser evidence confirms UNKNOWN and all six
old READY states cleared. No final full-page screenshot is claimed.

## Validation and injected faults

- **124 Python tests pass in 97.486 s**, including all 90 existing tests and
  34 new Phase 4 tests: `outputs/all-tests-release.log`.
- **18 collector-environment tests pass in 0.026 s** under IDF Python 3.10:
  `outputs/idf-tests-final.log`. New recording/adapter modules also import there
  without NumPy, sklearn, or torch. Fusion/training/studio use the ML environment.
- Existing dashboard: **22 Node assertions**. New studio: **20 Node assertions**.
  These are DOM logic harnesses, not browser rendering tests.
- `pip check`: no broken requirements. Final Python syntax and protection checks
  are recorded in `outputs/final-manifest.json`.
- Both old physical raw recordings still pass CSV/timing/serial integrity checks.
- No unit/integration suite failed during this implementation. Browser port 8770
  startup failed because it was already occupied; the test server was moved to
  8771 without touching the other service. Later browser pointer/screenshot
  timeouts are disclosed above, rather than represented as passing tests.
- All owned studio servers were stopped. Reserved port 8766 and test port 8771
  were checked closed. No collector or hardware process was started.

`outputs/validation/faults.json` records five trailing-window decisions per case:

| Fixture case | Valid decisions | Interpretation |
|---|---:|---|
| Nominal | 5/5 | All six canonical streams/reference gates pass |
| Every tenth packet dropped | 5/5 | 10% loss is within the configured gate |
| Every second packet dropped | 0/5 | Insufficient coverage |
| Missing mmWave 3 | 0/5 | Required stream absent |
| mmWave 1 disconnect at 125 s | 1/5 | Earlier decision unaffected; subsequent decisions invalid |
| Extra duplicate packet | 5/5 | One audited reject; accepted stream remains intact |
| Extra malformed packet | 5/5 | One audited reject; accepted stream remains intact |
| CSI 1 counter/device reset | 0/5 | Reset latched, 30 rejected submissions; no silent recovery |

Additional tests cover partial/truncated/corrupt recordings, changed metadata/
manifests, invalid schemas/counts, unknown identities, mixed clocks, future inputs/
references, wrong room, missing calibration, stale LIVE input, queue overflow/I/O
failure, label-review conflicts, reference approval invalidation, source leakage,
S04 exclusion in both legacy trainers, checkpoint corruption, and HTTP boundaries.

Historical raw-data checks are read-only:

- Original recording: 5,822 accepted CSV/timing/serial rows agree.
- Fixed-scale recording: 4,642 accepted rows agree.
- All 10,464 historical decoded packets lack a stored per-packet RX identity.
  The new canonical bridge therefore refuses them without verified identity
  provenance. It does not insert RX1's known MAC or use the spoofed TX MAC.
- No simultaneous CSI/mmWave dataset, physical TWO_PEOPLE truth, or trustworthy
  physical transition annotations exist. This phase does not manufacture them.

## Run offline

Run from `/Users/shivam/esp/phantom-hardware`, using the existing ML Python environment.
All output names below must be new. Existing artifact names are intentionally refused.

```sh
python3 phantom_fixture.py /absolute/new/software-fixture
python3 phantom_train.py /absolute/new/software-fixture/index.json \
  /absolute/new/research-run --epochs 12 --trees 100
python3 phantom_studio.py /absolute/new/studio-workspace \
  --config /absolute/new/software-fixture/config.json --port 8771
```

Open `http://127.0.0.1:8771`. This starts no collector or hardware connection.
Port 8770 was occupied by macOS `sharingd` during testing and was left untouched.
Port 8766 remains reserved for a future explicitly approved real collector restart.

Canonical file intake and inspection:

```sh
python3 phantom_recording.py ingest /absolute/config.json /absolute/metadata.json \
  /absolute/canonical-input.jsonl /absolute/new/recording
python3 phantom_recording.py inspect /absolute/new/recording
python3 phantom_recording.py export /absolute/new/recording /absolute/new/export
python3 -m unittest discover -p 'test_*.py' -v
node test_csi_dashboard.cjs
node test_phantom_studio.cjs
```

`example_config()` is explicitly fixture configuration. Replace fixture identities,
clock domain, rate, and measured uncertainty only after hardware commissioning.
Use the module-level `create_profile`/`load_profile` APIs or studio for approval.
Training index entries have `path` and `profile` absolute paths. Training is a
research operation, not promotion; there is no automatic deployment command.

## Exact future hardware reconnect checklist

This is a future checklist, **not a request to perform hardware actions now**.

1. Obtain explicit approval for physical reconnection and collector startup.
   Preserve current firmware, geometry, cable/power setup, and all recordings.
   Do not flash/reset/reconfigure devices as a troubleshooting shortcut.
2. Inventory the four ESP32 boards by role: one TX, three RX. Identify RX2/RX3
   physically and record their stable station/factory identities. Known RX1 yellow
   sticker: `e0:8c:fe:e6:79:d0`; known TX factory: `30:76:f5:94:40:f8`.
   CSI source `1a:00:00:00:00:00` is TX traffic, never receiver identity.
3. Inventory each mmWave unit's exact model/revision, serial identity, documented
   protocol, baud, voltage/interface, frame boundaries/checksum, units, reported
   fields, update rate, processing latency, startup behavior, and configuration.
   Implement and test that specific adapter against captured vendor frames before
   asserting LIVE support. Do not assume ESP32's baud applies to radar.
4. Verify approved CSI firmware evidence for each RX before combining cohorts:
   `manu_scale=true`, `shift=0`, channel 11, existing TX nominal 5 packets/s,
   CSI serial 115200. Existing rollback evidence:
   `firmware-experiments/rx-fixed-scale-v1/manifest.json` and
   `backups/rx-e08cfee679d0-pre-fixed-scale-20261118-234707-115200.bin`.
   No firmware write/readback operation is authorized by this checklist alone.
5. Enumerate actual port names without opening/resetting boards. Do not assume
   `/dev/cu.usbserial-0001` is still RX1. With approved startup, use no-reset open:
   DTR/RTS inactive before open, no serial writes, bounded attempts.
   Require RX boot identity plus correct CSI header. If the boot banner is absent,
   stop for operator-approved startup; do not pulse reset to recover identity.
6. Establish one acquisition host monotonic clock domain, unique to the actual
   host/boot context. Timestamp each received frame; preserve device counters and
   unwrap documented device-clock wraps. Resets are not wraps.
   Measure transport/processing uncertainty for all six streams. The fixture's
   40 ms uncertainty and ±150 ms matching tolerance are not hardware evidence.
   If different hosts are necessary, validate synchronization separately first.
7. Write a new immutable six-slot configuration with verified identities, firmware/
   protocol evidence, rates, timing uncertainties, room/layout, positions, heights,
   orientations, participant IDs, doors/HVAC, power/cables, and acquisition mode.
   Keep firmware cohorts separate. Use a new session for changed conditions.
8. Start a new raw recording, never append recovery to an old one. Confirm all six
   stream counters, actual rates, clock ordering, formats, channel, loss and gaps.
   Exercise a controlled single-stream disconnect/reconnect only with approval.
   Verify required missing streams cause UNKNOWN; seal or preserve partial output.
   Start a new recording and reapprove calibration after reset/recovery.
9. Collect a new guided **30-second** explicitly empty reference after preparation,
   operator out of the monitored region. Require every receiver/radar's quality
   checks. The new software minimum is 10 seconds, but the prospective Phase 3
   hardware protocol remains 30 seconds. Stability is not proof of emptiness.
10. For the existing fixed-scale S01, preserve its original R001 and 10-second
    reference. Resume the 14 remaining scheduled captures only if setup/session
    continuity is genuine: four STANDING, five EMPTY, five WALKING. Otherwise
    create a new session. Do not treat adjacent prep/wait intervals as EMPTY.
11. Preserve two-second guards and the stored randomized schedule. Record explicit
    pre/post EMPTY controls, standing positions/orientations, walking routes,
    person identity, and reasons for invalid attempts. Preserve anomalies,
    including original R002, unless independently supported correction is audited.
12. Freeze the fixed-scale split before fitting or final collection; it currently
    has no `split.json`. Development: S01/S03/DEV03. Calibration only: S04.
    Untouched final sessions: S05/S06. Do not pool old-scale and fixed-scale data.
    Six-sensor/room experiments require enough independent development sessions
    for fit, tuning and calibration, not merely repeated windows.
13. Collect matched empty/stationary/walking controls across multiple rooms and
    sessions, with each room's separately approved reference. For occupancy research,
    prospectively reserve separate zero/one/two-person sessions and all three
    two-person scenarios: BOTH_STANDING, ONE_WALKING, BOTH_WALKING. Two people do
    not validate three-or-more counting.
14. Record independently timestamped entries/exits, short motion bouts, settled
    standing, and environmental controls, with annotation uncertainty. Without
    these, physical detection delay, stationary-human sensitivity and drift cause
    remain unmeasured.
15. Seal/reinspect manifests, archive raw data and label audit, then run the full
    offline regression and partition checks. Freeze checkpoint/preprocessing/
    calibration/policy/source hashes **before** any final-test exposure.
    The legacy Phase 3 final evaluator is raw-single-CSI only; it is not a final
    calibrated six-sensor evaluator. That final validation/promotion path still
    needs implementation and review before six-sensor final-test exposure.
16. Do not promote on fixture scores. Retain Phase 3's pilot criteria: ≥2 independent
    physical test sessions, ≥10 recordings/class combined, observed EMPTY FPR ≤5%,
    standing/walking recall ≥90%, with UNKNOWN counted and explicit approval.
    This small pilot is not statistical certification; 0/10 EMPTY errors still
    has roughly a 26% one-sided 95% upper bound.

## Remaining limitations / decision

The offline software interfaces, research pipeline, and studio are implemented and
tested. Vendor mmWave transport, physical synchronization, simultaneous real data,
long-session hardware throughput, real cross-room/person accuracy, operational
counting, calibrated live deployment, and six-sensor final-test promotion are **not**
validated or complete. Reference-only adaptation is implemented; supervised few-shot
weight adaptation is not. Checkpoints remain research-only, and all prior physical
findings and collection requirements stand.

**GO: offline recording/research development and future approved commissioning.
NO-GO: deployment, physical accuracy claims, automated counting, or automatic adaptation.**
