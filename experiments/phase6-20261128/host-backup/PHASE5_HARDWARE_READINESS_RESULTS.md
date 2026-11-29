# PHANTOM Phase 5: first six-stream recording readiness

## Outcome

Implemented offline preparation for one existing ESP32 TX, three ESP32 CSI RX,
and three **HLK-LD2450** radar streams:

- A documented, passive LD2450 decoder and opt-in six-port acquisition path.
- Timed guided capture, explicit participant/session/room labels, an 18-trial
  first-day protocol, guarded capture bounds and auditable incomplete attempts.
- Acquisition health independent of classification, with honest distinctions
  between CSI counter/clock evidence and radar arrival estimates.
- Grouped fit/validation/calibration/test research, five prespecified model/fusion
  families, confidence abstention, reproducible checkpoints and exposure guards.
- A guided dashboard with health and opt-in **SIMULATION-only** research predictions
  and defensible standalone sensor-model scores.

**No physical hardware was accessed. No serial port was opened except fake ports
inside tests. No firmware, protected dataset, deployed model, or production model
default was changed. No model was promoted.**

This is software readiness, not a claim that the actual six-stream system already
works. Exact ports, RX2/RX3 identities, radar/adapter electrical compatibility,
actual firmware/protocol revisions, synchronization uncertainty, long-run throughput,
stationary-person sensitivity and physical accuracy require commissioning.

The exact wiring requirements, commands and first-day procedure are in
`PHASE5_HARDWARE_AND_FIRST_DAY.md`.

## Audit findings and changes

Phase 4's report, source modules, tests, manifests and integration boundaries were
inspected before edits. Its final host/artifact hashes were verified. The new
snapshot protects **5,554 files**, including the entire Phase 4 artifact tree,
and backs up **62 host files**.

| Finding | Change |
|---|---|
| Canonical intake existed, but no real six-port reader | `phantom_hardware.py`: explicitly enabled passive readers, no writes/reset/reconnect |
| Radar model was unspecified in Phase 4 | `phantom_ld2450.py`: documented LD2450 report layout and manufacturer example tests |
| No timed preparation/capture lifecycle | `phantom_capture.py`: PREPARING → RECORDING → COMPLETE, explicit abort and new-directory retries |
| Labels lacked participant rosters and furniture activity | Added validated participant IDs, MULTIPLE_PEOPLE and MOVING_FURNITURE; human count remains explicit |
| Packet extents alone could shrink a truncated recording's apparent duration | Capture bounds are now in the hash-chained journal/manifest; training checks coverage and uses declared bounds |
| A room profile checked the manifest hash but not its referenced raw content | Profile loading now also verifies original recording integrity |
| Training did not enforce participant isolation | Connected grouping components include all participants and rooms, with mandatory session separation |
| Feature/room references could be substituted in an index | Guided recordings bind approved profile hashes; training refuses substitution |
| Furniture changes could leave an old reference active | Completion/cancellation invalidates that reference; next protocol block requires explicit approval |
| Dashboard control errors could be hidden by polling, and an action could be dropped while a poll was busy | New guided UI separates action/poll locks and preserves validation errors |
| No justified sensor “contributions” | Late-fusion standalone sensor probabilities are exposed as uncalibrated component scores, not causal attribution |

The Phase 4 recording studio remains available for historical review/export.
Its HTTP handler gained an optional HTML path for reuse; legacy defaults remain
unchanged. New guided recording does not replace or rewrite older datasets.

One compatibility regression was detected during development: validation initially
blocked correcting a falsely declared EMPTY reference to an occupied label.
The fix preserves the original declaration and allows the correction to invalidate
approval. The failing intermediate log is retained, and subsequent suites pass.

## Hardware interface and acquisition

### LD2450, not generic radar support

The parser supports only the documented 30-byte periodic report:
`AA FF 03 00`, three 8-byte target blocks, `55 CC`.
The manufacturer example decodes to X −782 mm, Y +1713 mm, speed −16 cm/s,
resolution 320 mm. Signed-magnitude encoding is tested, including its unusual
positive high-bit convention. Fragmentation, concatenated frames, garbage,
bad tails, all-zero targets and stationary reported targets are tested.

Default documented UART is 256000, 8N1, nominally 10 frames/s. The electrical
requirements and source references are in the hardware document. No baud,
multi-target mode, filter regions, Bluetooth or firmware setting is changed.

The periodic report has no checksum, packet counter, device time or module identity.
Therefore:

- host-derived sequence numbers are labeled as such;
- radar exact packet loss/device drift are **unobservable**, not reported as zero;
- identity requires an explicit physical port map;
- reported targets are not verified people or persistent identities;
- stationary humans may be missed, moving furniture may produce targets, and
  targets across radars must not be summed into person count.

### Serial and raw evidence

The real transport needs a commissioned configuration plus
`--allow-hardware-open`. Merely importing modules, creating a template, running
preflight, or starting SIMULATION does not open hardware.

Readers open with DTR/RTS inactive, 8N1, no flow control and exclusive access where
supported. They send no device commands. CSI uses the existing signed-I/Q decoder,
the exact known CSV header, receiver identity evidence, channel 11 and unwraps
documented device-clock wraps. A reset or fatal read/stale error stops transport;
no automatic reconnect continues the same capture.

Run-level raw `.bin` files retain all bytes, including preparation and malformed
input. Accepted canonical packets retain raw-frame/line hex and monotonic receipt
timestamps. Run events and manifests preserve faults and completed-capture references.
The acquisition uses one host's monotonic domain, not interchangeable wall clocks.

These paths are tested with fakes, not actual USB adapters. Startup identity/header
behavior and OS/USB electrical effects remain hardware validation requirements.

## Guided workflow

`phantom_protocol.py` produces a seeded, prospective 18-trial schedule:

- Three blocks.
- Each starts with an explicitly declared 34-second EMPTY reference.
- Each contains one EMPTY, STANDING, WALKING and TWO_PEOPLE trial in seeded order.
- Each ends with MOVING_FURNITURE, labeled with its actual human mover.
- Defaults: 34-second captures, 15-second preparation, 2-second boundary guards.
- New reference approval is required for each block. Furniture invalidates the
  old reference. Objects must be safe, lightweight and explicitly approved.

Room/session/operator/cohort, duration/preparation/guards, scenario, human count,
participant rosters and notes are configurable. Freeform captures also support
MULTIPLE_PEOPLE with an explicit count ≥2. Sensor target count never supplies truth.

The scheduler advances timers, but **the operator starts each planned trial**.
It does not assume the room became empty merely because time elapsed.
Cancellation, missing/stale streams, clock/counter failure or interruption leaves
an incomplete recording rather than a false success. Retry uses a new `-A02`-style
directory. A run-level manifest does not make its incomplete captures complete.

Capture start/end bounds are journaled and hashed. Input outside those bounds is
not admitted as labeled data. Training checks each guided stream's count and
boundary coverage before extracting guarded windows. Original labels/data remain
immutable; earlier label-review/export tools remain separate.

The training-index builder refuses incomplete attempts by default. An explicit
`--exclude-incomplete` records their paths/hashes in an exclusion audit while
preserving the files. A supposedly complete but corrupt recording still fails.

## Training and evaluation

`phantom_research.py` supplies index, plan, freeze and run commands.

- Four separate partitions: train, validation, calibration, test.
- Default grouping jointly separates **sessions, participants and rooms**.
  Multi-person records connect every named participant's sessions.
- Explicit `--group-by session`, `session participant`, or `session room` permit
  separately scoped studies. Session separation is never optional. Reports state
  when room/person overlap is permitted; that is not generalization evidence.
- At least two fit sessions and independent validation/calibration/test groups
  are required. A single-room first day is not enough for the default joint study.
- Historical S05/S06 are rejected. S04, if used in an explicit compatible plan,
  is calibration-only. No old physical final data was used.
- Raw sources, sessions, recordings, temporal overlap, participant overlap and room
  overlap are checked according to the frozen grouping scope.
- Input/profile/review/source/code hashes and the trees/epochs budget freeze before
  extraction. `--allow-test-exposure` creates a sidecar exposure marker before
  raw-window evaluation; the same freeze cannot be silently reused.
- All five fixed families are reported, not selected/promoted on test scores:
  early-fusion RF, lightweight 1D CNN, CSI-only RF, radar-only RF, and late-fusion RF
  averaging six separately fitted sensor models.
- CNN uses a whole validation session and restores its best tuning-loss weights.
  Confidence calibration and threshold choice use a separate calibration partition.
- UNKNOWN stays in metric denominators. Reports include window and strict-majority
  recording macro F1, per-class recall, confusion matrices, abstention, calibration
  decisions, latency and checkpoint reload parity.
- “Held-out room” uses that room's separately approved prior EMPTY reference:
  it is not zero-shot without room calibration.

The freeze is an audit barrier, not a cryptographic way to stop someone from creating
a new protocol after reading test results. Any such new exposure must be disclosed;
do not tune on the first-day/final labels and call the result untouched assessment.

### Measured software verification

Authoritative final comparison:
`experiments/phase5-20261119/final-research/`.

The software fixture contains 4 artificial rooms, 5 sessions, disjoint participant
groups, 25 recordings, 5 classes, and 75 windows:
30 train, 15 validation, 15 calibration, 15 test.
The held-out set has just **one recording per class**. These are deliberately small
software fixtures, not a physical simulator or a meaningful accuracy benchmark.
Furniture uses the same synthetic signal generator as walking, deliberately making
those labels nonseparable rather than inventing sensor physics.

| Family | Recording macro F1 | UNKNOWN | Median / p95 model time |
|---|---:|---:|---:|
| Early-fusion RF | 0.000 | 100% | 4.445 / 4.672 ms |
| 1D CNN | 0.000 | 100% | 0.113 / 0.122 ms |
| CSI-only RF | 0.200 | 80% | 4.421 / 4.958 ms |
| Radar-only RF | 0.600 | 40% | 4.647 / 5.008 ms |
| Late-fusion RF | 0.200 | 80% | 27.921 / 59.271 ms |

Per-class recording recalls, ordered EMPTY / MOVING_FURNITURE / STANDING /
TWO_PEOPLE / WALKING:

- RF and CNN: `0 / 0 / 0 / 0 / 0`.
- CSI-only and late fusion: `1 / 0 / 0 / 0 / 0`.
- Radar-only: `1 / 0 / 1 / 1 / 0`.

These low/abstaining results are retained without retuning on held-out outcomes.
They verify failure/abstention behavior, not physical success or radar superiority.
Confusion matrices are in each report in `research-primary/results.json`.

Two independent full runs reproduced metrics and checkpoint weight hashes exactly.
All five checkpoint families reloaded with maximum probability difference zero.
Timing uses three warmups and 20 single precomputed-window evaluations, excluding
acquisition, normalization/alignment, calibration display and plotting. It is local
Mac CPU timing, not end-to-end latency or Raspberry Pi evidence.

## Dashboard and inference boundary

The guided UI displays acquisition mode, protocol step, countdown, labels/participants,
six stream health cards, staleness/coverage, CSI counter/clock evidence, radar
observability warnings, reference approval and completed captures.

The optional predictor checks cohort/config/schema, reference/alignment quality,
and acquisition health. It applies stored temperature/UNKNOWN thresholds.
Late-fusion sensor scores are shown only as **uncalibrated standalone model outputs**.
Other models do not invent contribution percentages. Poll/request failures clear
predictions and sensor health.

Loading research checkpoints into LIVE is **refused**. The explicit
`--research-checkpoint` option is SIMULATION-only. A future real-model approval,
validation and deployment path is still required. There is no automatic model
replacement or promotion.

Browser verification uses the assigned desktop browser, not a hidden browser.
The native fill command cleared fields without entering text in this environment.
The app correctly rejected the invalid metadata. After diagnosis, DOM-value input
with real button clicks was used and is disclosed as an automation fallback.
Recorded browser evidence covers timed completion, reference approval, protocol
progress and research display; the automated WCAG 2 A/AA scan had 19 passes,
zero violations and zero incomplete checks in the scanned state.
It is not a full accessibility certification.

## Validation and preservation

- **143 Python tests pass in 105.363 seconds**: all 124 pre-existing tests plus
  19 new Phase 5 tests. `outputs/all-tests-final.log`.
- **18 collector-environment tests pass in 0.021 seconds** under IDF Python 3.10.
  Passive protocol/transport/health/recording modules also import there without
  importing ML libraries. `outputs/idf-tests-final.log`.
- **58 Node assertions pass**: existing CSI dashboard 22, Phase 4 studio 20,
  new guided dashboard 16. These are DOM logic tests, not browser layout evidence.
- `pip check` reports no broken requirements.
- Browser evidence includes automatic timed completion, explicit reference approval,
  scheduled next-trial progression, and real rendered SIMULATION research scores
  with six component-model outputs. Stopping the owned server cleared all sensor
  cards/component scores and changed prediction to UNKNOWN with unavailable
  confidence. Input fallback is disclosed above.
- A final documentation-only decoder clarification was followed by all eight
  protocol/transport tests passing again in 0.007 seconds.
- Both independent final research runs have identical metrics and model-weight
  hashes. All stored research code hashes match the final research implementation.
- Final syntax, backup and protected-content verification is recorded in
  `experiments/phase5-20261119/outputs/final-manifest.json`.

Tests cover the manufacturer report example, signed units, zero/stationary target
reports, fragmented/concatenated/corrupt framing, explicit hardware-open guard,
six fake serial ports with no writes/control pulses, boot identity/header mismatch,
device wrap/reset, drift/staleness, label/roster validation, timed bounds, reference
integrity, protocol retries, audited incomplete exclusions, grouping leakage,
all five models, checkpoint reloads, exposure refusal, and simulated sensor scores.

The earlier Phase 4 regression failure and browser input/selector failures are not
described as passing attempts. The failed regression log is retained. All protected content,
backups, syntax and final source/output hashes are checked by the final manifest.
No packages were installed and no externally posted data or hardware operations
were performed.

## What remains blocked

1. Actual RX2/RX3 identities and all six physical port mappings.
2. Three suitable UART adapters, verified 5 V supplies / 3.3 V logic and wiring.
3. Actual LD2450 revisions/default-baud reporting and CSI startup behavior.
4. Simultaneous real streams, timing uncertainty, interference and long-session load.
5. Physical stationary/walking/furniture/multiple-person data, independent sessions,
   participants/rooms, and trustworthy transition annotations.
6. Real calibration/generalization, count accuracy, physical latency and model approval.
7. Automatic real-model deployment remains intentionally absent.

**GO for offline rehearsal and future approved commissioning.
NO-GO for physical accuracy claims, automatic counting, unapproved hardware changes,
or model deployment.**
