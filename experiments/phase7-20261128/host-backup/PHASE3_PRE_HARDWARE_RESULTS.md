# Phase 3 pre-hardware results

Date: 2026-11-19. Workspace: `/Users/shivam/esp/phantom-hardware`.
This report supersedes older accuracy/performance interpretations, not raw evidence.
Phase 2's report, protocol and reproducibility manifest were read before changes.

## Decision

**GO for operator-approved data collection and further offline research.
NO-GO for deployment, independently validated standing detection, people counting,
physical latency guarantees, or a Raspberry Pi performance claim.**

No serial device was opened, firmware flashed/reset, physical setup changed,
checkpoint deployed, split rewritten or label fabricated during Phase 3.
No fitted model checkpoint was saved. Temporary research RF fits and synthetic
architecture weights were used only in memory. Existing default feature sets,
feature version 3 and live smoothing/hysteresis defaults remain unchanged.

The original cohort still has 15 usable S01 captures, five/class, and an empty S02.
The fixed-scale cohort still has only S01/R001 PERSON_STANDING. It lacks EMPTY,
WALKING, independent sessions and its own split file. The firmware cohorts were
not pooled. S05/S06 were never used to select anything.

The most important outcome is improved evaluation/replay safety, **not demonstrated
accuracy improvement**. Stationary-person versus environmental/reference change
remains unresolved.

## 1. Exact implementation scope

| Files | Change |
|---|---|
| `csi_evaluation.py`, `presence_evaluate.py` | Recording/session/raw-source/interval isolation; recording bootstrap; UNKNOWN-aware P/R/F1/FPR/FNR; dedicated-session temperature and threshold utilities; audit/research/freeze/final entry points |
| `experiments/phase3-20261119/evaluation_protocol.json` and `.sha256` | Frozen seed/partitions/policies/uncertainty/pilot gates; protocol checksum enforced before evaluation |
| `csi_packet.py`, `csi_dataset.py`, `csi_features.py` | Shared signed-I/Q decoder; preserve device/host timestamps, receiver/source metadata, packet format and amplitudes; validate raw clock modulo; reject malformed packets/reference/channel; guard degenerate autocorrelation |
| `csi_runtime.py`, `live_csi.py` | The actual live inference loop and replay use the same causal inference step, signal-health gate and timing fields; raw collection remains separate and no-reset |
| `csi_quality.py` | Read-only per-carrier median/MAD normalization, loss/gap/reset/channel/identity diagnostics, reference age/shift/variability warnings; never automatically recalibrates |
| `csi_replay.py` | Verified saved recordings, virtual monotonic clock, chronological packet/reference events, explicit fault modes, disconnect/stale invalidation and raw-probability parity |
| `csi_live_model.py`, `csi_temporal.py` | Opt-in policy comparison; causal trailing mean/std/delta context with recording/gap resets; unsuccessful reference construction preserves prior valid reference; scores explicitly uncalibrated |
| `csi_fusion.py` | Experimental affine timestamp alignment, per-RX fixed-reference normalization, missing masks, early/late fusion, receiver disagreement abstention; operational ZERO/ONE/MULTIPLE head permanently disabled |
| `presence_cnn.py`, `csi_cnn.py` | Matched RF/temporal-RF/CNN comparison with recording-level reports, S04 reserved, finite-loss/weight checks and stronger serialized CNN provenance checks |
| `presence_ml.py`, `presence_compare.py` | Additional final train/test raw-source separation guard; historical model/search defaults unchanged |
| `replay_dashboard.py`, `live_csi.html` | Read-only loopback viewer for saved replay results; LIVE/REPLAY/SIMULATION, quality/baseline/connectivity/latency, uncalibrated score and UNKNOWN visibility; all replay POSTs rejected |
| `test_csi_phase3.py`, `test_csi_dashboard.cjs` | 18 new Python tests and 22 Node assertions total; synthetic fixtures are software checks, not accuracy evidence |
| `README.md`, Phase 3 protocol/check/verification/rollback scripts | Current safety status, reproducible commands, physical collection priorities, checksums and guarded rollback |

The final manifest enumerates actual modified/new paths and SHA-256s. The unified
source diff is `experiments/phase3-20261119/outputs/host-changes.diff`.

## 2. Frozen protocol and leakage protection

Protocol SHA-256:
`1f0836d6ad13c53a1d360c6efa2a693a3e4c6febdd2d18d2b862961accc1d708`.

- Development excludes S04/S05/S06. **S04 is newly reserved for calibration**, replacing
  the Phase 2 proposal to use it for development. DEV03 supplies a third development
  session. This is a prospective amendment, not an edit to saved split metadata.
- Independent evaluation rejects shared sessions, recording identities, raw-source
  paths, or overlapping intervals. Final interval manifests include references.
  LORO is explicitly exploratory and can share a session/reference; it is not LOSO.
- Recording prediction requires a strict majority of **all** windows. UNKNOWN does
  not vanish from recall/FNR or coverage denominators. Final invalid windows become
  UNKNOWN; the research rerun reports zero invalid/excluded windows.
- Uncertainty uses 2,000 stratified recording bootstrap repetitions, seed 1729.
  The historical RF remains seed 0, 300 trees, balanced-subsample, one worker.
  Overlapping windows are never bootstrap sampling units.
- `--mode freeze --model ...` creates a pre-exposure checkpoint/config/code/protocol/
  split fingerprint. `--mode final --freeze-manifest ... --allow-test-exposure`
  rejects changes, calibration/test training contamination and source overlap,
  preserves `baseline_s`, and writes an exposure marker before raw test extraction.
- Final evaluation is **raw-model only** in this version. Temperature/threshold
  utilities are not integrated into deployment. They require independent fitting/
  calibration sources and exclude frozen tests; no calibrator was fitted here.
- Existing legacy training commands reserve only their original test split. Once
  S04 contains data, do not run them unmodified for Phase 3 final training. A
  calibration-aware training entry point remains a pre-deployment requirement.
- Metadata checks are consistency guards, not proof labels are true or joblib safe.
  Joblib remains trusted-local-only. Neither checkpoint signatures nor firmware
  attestation are claimed.

Within-session recordings and shared references remain statistically dependent.
The intervals below are descriptive recording-resampling intervals, **not estimates
of cross-session population accuracy**. Final/calibration readiness is false.

## 3. Before/after benchmarks

### Compatibility, same observations

The Phase 2 host snapshot and final extractor produced **exactly identical**
345×61 feature matrices on original S01, 4 s windows, 1 s hop:
`583043c08f659e12b8445803a7c38785933b0c155ac70f3750ab167fbbb873db`.
All entries are finite. Existing transforms/schema are not silently replaced.
Evidence: `outputs/feature-parity-v2.json`.

The Phase 2 spatial 4 s benchmark remains **0.84375 window macro-F1 on 180 windows
at 2 s hop**, with EMPTY FPR 0.30. Its original outputs remain untouched.
The following 345-window/1 s-hop analysis is a different sample, not an accuracy
gain over that benchmark.

### Matched Phase 3 exploratory comparison

Original S01 only, 15 whole-recording LORO folds, five recordings/class, identical
345 windows and labels for all candidates. Historical spatial feature baseline,
not a newly deployed default. These are all development/research results.

| Candidate | Window macro-F1 | EMPTY window FPR | Standing window recall | Window UNKNOWN |
|---|---:|---:|---:|---:|
| Flat RF, raw | 0.84532 | 31.30% | 85.22% | 0% |
| Temporal-context RF | 0.85348 | 32.17% | 88.70% | 0% |
| RF + 3 fixed-reference normalized summaries | 0.84835 | 30.43% | 85.22% | 0% |
| Existing default smoothing, confidence .6, switch confirmation 2 | 0.80722 | 29.57% | 66.09% | 12.17% |
| Fast policy, one window, confidence .6, confirmation 1 | 0.82521 | 29.57% | 74.78% | 7.54% |
| Conservative policy, three windows, confidence .8, confirmation 2 | 0.69094 | 13.91% | 41.74% | 35.65% |

| Candidate | Recording macro-F1 | Recording-bootstrap 95% interval | EMPTY recording FPR | Recording UNKNOWN |
|---|---:|---|---:|---:|
| Flat RF, raw | 0.86111 | [0.68254, 1.00000] | 40% | 0% |
| Temporal RF | 0.86111 | [0.68254, 1.00000] | 40% | 0% |
| Normalized-summary RF | 0.93266 | [0.78022, 1.00000] | 20% | 0% |
| Default policy | 0.80556 | [0.58333, 0.96296] | 20% | 20% |
| Fast policy | 0.80556 | [0.58333, 0.96296] | 20% | 20% |
| Conservative policy | 0.71429 | [0.44444, 0.87963] | 0% | 40% |

The normalized-summary recording change is just one EMPTY majority-vote difference.
Broad overlapping intervals and a single session do not validate it. Temporal RF
slightly improves window F1 but worsens EMPTY FPR and changes no recording decisions.
Conservative filtering's zero recording-level false positives coexists with
**60% EMPTY abstention and only 40% standing recording recall**. It does not mean
false alarms are solved. Full confusion matrices, P/R/F1/FNR, per-recording fractions
and uncalibrated Brier/log-loss/reliability bins are in `outputs/research-v2.json`.
All research metrics exactly reproduced from `research.json`; no candidate promoted.

### Temporal delay versus short-motion suppression

Scripted model scores, not labeled physical motion:

| Policy | One-update confident WALKING burst | Persistent confident score switch delay |
|---|---|---:|
| Default | Suppressed to UNKNOWN | 2 updates / 2 s |
| Fast | Displayed immediately | 0 additional updates |
| Conservative | Suppressed to UNKNOWN | 3 updates / 3 s |

These delays begin at the **score change**, after the 4 s observation window,
not at a real person entering. No usable physical transition annotations exist.
Missing windows clear history; no future samples, centered filters or cross-recording
context are used. Standing ambiguity is not converted into confidence by smoothing.
Evidence: `outputs/scripted-policy-delay.json`.

## 4. Replay and live-pipeline parity

Saved serial/CSV/timing inputs were verified and decoded through the shared decoder.
Receiver identity comes from recorded RX boot/timing evidence, never the spoofed TX
MAC. Original packet/device/host times and supported CSI layout are preserved.

| Replay | Accepted raw packets | Decisions | Health OK / warning / invalid | Last state |
|---|---:|---:|---|---|
| Fixed-scale recording | 4,642 | 944 | 767 / 161 / 16 | disconnected, UNKNOWN |
| Original recording | 5,822 | 1,180 | 448 / 721 / 11 | disconnected, UNKNOWN |
| Combined drop/malformed/disconnect simulation | original fixed input | 944 | 0 / 42 / 902 | disconnected, UNKNOWN |

Real input rejections remain accounted for: fixed 1, original 2. Warnings are
descriptive, not labeled person/environment/hardware diagnoses. No no-model replay
produced trained class probabilities. Provisional LOW_MOTION does not imply EMPTY.
Most raw recording time is unlabeled and is never scored as known EMPTY.

- Combined final faults: drop every 10th packet, corrupt every 17th packet, terminal
  disconnect at virtual 520 s. 475 decisions encountered malformed packets.
  Unit tests additionally cover resets, identity/channel errors, gaps, source
  corruption, non-finite inputs, future samples and reverse decision time.
- The first combined run used periods 10/20, so all would-be malformed packets
  were already dropped. It is retained as `replay-faults-v2`, **not malformed-fault
  evidence**. Corrected independent periods are in `replay-faults-v3`.
- Packet advancement now interleaves events chronologically, including when decision
  times jump beyond the finite buffer. A future reference is rejected. Terminal
  failure cannot be undone by a later saved reference event.
- Only explicit dataset empty references are restored. Historical manual reference
  events without reliable interval provenance are conservatively unavailable.
  This is not a claim of bit-identical historical calibration/UI state reproduction.
- A transient RF fitted only to original S01 was replayed across that same source:
  **994 raw-probability comparisons, maximum absolute difference 0.0** against batch
  feature extraction. This checks pipeline agreement, **not held-out accuracy**,
  model quality, or equivalence of smoothing to raw predictions. No checkpoint saved.
- Replay uses the actual shared live inference function, not the serial reader's
  wall-clock thread scheduling. Original/fixed median/p95 shared health+provisional
  compute were 10.66/11.66 and 10.12/11.29 ms on this Mac. These exclude acquisition
  delay and are not hardware disconnect recovery or end-to-end physical latency.

Primary evidence: `replay-fixed-v2`, `replay-original-v2`, `replay-faults-v3`,
`raw-parity-v2.json` and `reproduction-summary.json` under Phase 3 `outputs/`.

## 5. Baselines, multi-receiver and counting

Per-subcarrier dB normalization uses the approved reference median and
`max(0.05 dB, 1.4826 × MAD)` denominator. Reference state is read-only during inference.
Age >300 s, shape/common shifts and high temporal variability issue explicit
descriptive warnings. Loss/reset/channel/identity/malformed inputs invalidate
inference. No warning silently collects a fresh reference or asserts a physical cause.
The age/variability cutoffs are engineering diagnostics, not calibrated drift detectors.
There is no guarantee that environmental drift cannot cause false positives.

Multi-RX remains an **experimental, disconnected architecture**:
three past common-clock anchors, bounded affine drift/residuals, explicit time domain,
causal baseline-before-window checks, per-RX fixed normalization, nearest unused
samples on a 5 Hz grid, missing masks and coverage. Reset latches require explicit
reinitialization. Early fusion returns per-RX summaries/coverage; late fusion requires
all expected receivers, recent valid scores and agreement, averaging rather than
multiplying correlated evidence.

Tests exercise shape/clock/missing/reset/disagreement/future-anchor behavior with
synthetic fixtures. No simultaneous physical two-RX dataset exists. No claim of
fusion accuracy or demonstrated synchronization is made. ZERO/ONE/MULTIPLE
operational prediction returns disabled/UNKNOWN **even after a synthetic research fit**.
The physical plan specifies zero/one/two controls, scenarios, geometry, identities,
independent sessions and untouched TP tests. Two-person data would not prove ≥3 counts.

## 6. RF/temporal-RF/CNN infrastructure and resources

Matched comparison uses the same retained windows and disjoint fit/early-stop/
assessment sessions, reports each model at window and recording levels, and never
saves/deploys a checkpoint. Fewer than three populated development sessions blocks
the real comparison; fixed-scale also lacks its frozen split and classes.
**No real CNN accuracy comparison was run.**

Isolated subprocesses, 10 warm-ups, 100 timed extraction+prediction runs, CPU,
synthetic RF weights/random CNN initialization on real saved input:

| Architecture | Phase 2 median/p95 ms | Phase 3 median/p95 ms | Phase 3 serialized bytes | Peak process RSS MB |
|---|---|---|---:|---:|
| RF | 14.10 / 15.58 | 14.92 / 15.64 | 10,696,545 | 259.42 |
| Temporal-context RF | not measured | 14.51 / 15.63 | 10,473,025 | 262.49 |
| CNN | 0.487 / 0.568 | 0.651 / 0.727 | 59,669 | 259.57 |

Do not infer an accuracy ranking, meaningful speed improvement or Pi budget from
this table. RSS is process-lifetime high-water including imports/decoding/fitting,
not incremental inference allocation. Temporal timing uses a freshly initialized
context. Model sizes are in-memory serialization measurements, not saved deployable
checkpoints. Evidence: `outputs/resources.json`, `checks.py`.

## 7. Dashboard and browser evidence

Actual desktop-browser navigation and accessibility snapshots **succeeded in Phase 3**:

- REPLAY mode showed verified recorded RX identity, health/baseline/compute fields,
  untrained model state, unavailable class scores and disabled collection/load controls.
- SIMULATION mode displayed the injected disconnect and unavailable motion evidence,
  without pretending that replay traffic was a current physical receiver stream.
- After stopping the actual Python listeners, browser fetch failure was checked
  separately; the page clears freshness and shows stale/UNKNOWN/disconnected.
- Node's 22 assertions additionally cover populated synthetic class-score rendering,
  pending switch, UNKNOWN, hidden stale bars and all three mode labels. Populated
  trained-score rendering was **not** validated using a real deployed model.
- GET `/state` and dashboard HTML work; every POST returns 405. Client actions are
  disabled and guarded too. Raw charts show original packets, not injected corruption.
  Replay references/calibration panels are not a full reconstruction of legacy UI.

Evidence: `browser-replay-snapshot.json`, `browser-simulation-snapshot.json`,
`browser-simulation-final.json`, **`browser-server-disconnected-v2.json`**.
The earlier similarly named disconnect snapshot was taken after stopping launcher
shells, before their child listeners, so it is not server-disconnect evidence.
One browser command timed out; local doctor passed 10 checks. Subsequent open/snapshot
checks succeeded. No screenshot or exhaustive visual/accessibility audit is claimed.
The user-owned desktop browser was not closed/reloaded. Replay servers were stopped;
8766/8767/8768 were verified closed.

## 8. Tests, defects and remaining limitations

| Verification | Result |
|---|---|
| Pre-change host suite | 72 passed, 117.209 s |
| Phase 3 complete host suite | 90 passed, 157.593 s |
| Final focused tests after last calibration guard/rate fix | 18 passed |
| IDF Python 3.10 collector tests | 18 passed, 0.021 s |
| Python 3.10 live/runtime/quality/decoder imports | passed without ML imports |
| Node DOM checks | 22 assertions passed |
| Feature preservation and raw probability parity | exact matches as above |
| Research metric/uncertainty repeatability | exact match, zero invalid windows |
| Dependencies | `pip check`: no broken requirements; no Phase 3 package installs |
| Serialization | RF/CNN round-trip/provenance tests passed in host suite |
| Rollback logic | temporary-fixture preview/apply/later-edit refusal passed; actual rollback not applied |
| Python syntax / artifact preservation | final verification manifest records checked files and hashes |
| Physical USB/reset-line behavior, two receivers, Pi, real CNN/counting/transition accuracy | NOT RUN / unavailable |

Environment: Python 3.14.2; numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0,
torch 2.10.0, joblib 1.5.3, pyserial 3.5. Collector remains Python 3.10 compatible.

Defects found/fixed during implementation: sparse replay reference events processed
after buffer eviction; future-reference acceptance; terminal replay failure handling;
missing final baseline-duration/split/calibration/freeze checks; invalid-window
denominators; degenerate autocorrelation; malformed/channel-0 reference validation;
future/ambiguous multi-RX baseline clocks; nested dashboard helper exposed by Node;
unclosed HTTPError fixture. The new Node health test initially failed with a
ReferenceError, then passed after moving the helper to script scope.

Operational validation also initially found replay child listeners still running
after launcher-shell termination. Both actual Python listener PIDs were then stopped,
ports verified closed, and server-disconnect browser evidence recaptured. No
remaining failing test is knowingly hidden.

Remaining limitations: no deployable independent calibration workflow/model; legacy
training commands need explicit S04 exclusion; no physical synchronization test;
historical manual reference replay deliberately incomplete; no annotated physical
latency; no model or counting promotion. Logical cohort metadata is not device
firmware attestation. R002 remains anomalous, not relabeled. The R001 adjacent
prep-overlapping “empty” interval remains unverified. No hardware cause is exonerated.

## 9. Preservation, reproduction and rollback

41 pre-change host files were snapshotted. The final verification checks **1,677
protected files** across datasets, recordings, backups, firmware experiments/builds,
prior overnight/Phase 2 experiments and existing model locations, including absence
of new protected files. It also verifies every snapshot checksum. Existing esp-csi
work and firmware artifacts were not edited or rebuilt.

Evidence: `outputs/protected-before.json`, `outputs/final_manifest.json`,
`host-backup/checksums.json`, `outputs/host-changes.diff`.
The final manifest includes source/report/protocol/output hashes. It excludes its own
hash and subsequent rollback-preview output to avoid circular hashes.
No historical benchmark or first-night artifact was overwritten.

From the workspace, examples (choose **new** output paths, never overwrite evidence):

```bash
python3 -m unittest test_csi_metrics test_csi_trial test_presence test_csi_extensions test_csi_http test_csi_spatial test_csi_cnn test_csi_live_hysteresis test_csi_stability test_csi_serial test_csi_phase2 test_csi_phase3 -v
node test_csi_dashboard.cjs
python3 presence_evaluate.py --dataset datasets/presence-fixed-scale --output /absolute/new-audit.json
python3 presence_evaluate.py --dataset datasets/presence --mode research --output /absolute/new-research.json
python3 experiments/phase3-20261119/checks.py feature-parity --output /absolute/new-feature-check.json
python3 experiments/phase3-20261119/checks.py raw-parity --output /absolute/new-parity.json
python3 experiments/phase3-20261119/checks.py resources --output /absolute/new-resources.json
python3 csi_replay.py --recording recordings/live-20261118-235845 --output /absolute/new-replay
python3 replay_dashboard.py --replay-dir /absolute/new-replay --http-port 8767
python3 experiments/phase3-20261119/rollback.py
```

Rollback defaults to preview. `--apply` restores only changed snapshot host files
after verifying all current and backup hashes, refuses later user edits, never deletes
new evidence and never touches firmware/data. It has **not** been applied. New Phase 3
entry points should not be run after rollback because dependencies then use Phase 2 APIs.
Unlike the older Phase 2 rollback snapshot, this Phase 3 snapshot already contains
the no-reset collector. No rollback authorizes hardware startup.

## 10. Next physical work, in priority order

The detailed prospective plan is
`experiments/phase3-20261119/COLLECTION_PROTOCOL.md`:

1. Approved physical reconnection, passive identity/header verification, fresh guided
   30 s EMPTY reference; preserve geometry and fixed-scale firmware.
2. Finish S01's 14 remaining captures, then independent S03/DEV03. Explicit
   EMPTY→STANDING→EMPTY repeats, positions/orientations and matching controls.
3. WALKING routes and timestamped short-motion/entry/exit transitions, with uncertainty.
4. Prolonged labeled EMPTY drift controls and separate controlled environment changes.
5. S04 calibration only; freeze model/config before S05/S06 final assessment.
6. Only subsequently, approved multi-RX geometry/synchronization and independent
   zero/one/two-person TP sessions. Counting remains disabled until independently
   validated and explicitly approved.

The pilot promotion gate (observed EMPTY FPR ≤5%, standing/walking recall ≥90%,
≥2 test sessions, ≥10 test recordings/class) is **not** an accuracy certification:
zero errors in just 10 independent EMPTY recordings still permits approximately
26% true FPR at a one-sided 95% bound. Shared-session dependence further limits it.
More independent recordings/sessions, not more overlapping windows, are needed.
