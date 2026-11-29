# Overnight phase 2 results

Completed offline, 2026-11-19. This report supersedes causal, accuracy, memory,
Pi-performance and rollback claims in the first-night report where they differ.
All artifacts are local under `experiments/phase2-20261119/`.

## Executive summary

- **No deployment accuracy is established.** No real CNN was trained, no new
  deployment checkpoint was created, and no model was promoted from these experiments.
- The saved calculations reproduce: **51/56** packet-level significant subcarriers,
  smoothness AUC **0.9069 at 4 s**, and RF LORO macro-F1 **0.84375**. They remain
  exploratory, single-session results, not independent-session validation.
- A major audit correction: the supposedly empty R001 comparison span overlaps
  operator preparation. It has no verified EMPTY label. Packet dependence and
  feature-selection bias also weaken the earlier interpretations.
- RF regularization and alternative features are candidates, not proven improvements.
  Longer windows and hierarchical classification do not consistently win.
- Hardened CNN research training, live bundle/cohort checks, stale-state handling,
  receiver identification and disconnect behavior. Removed the collector's deliberate
  reset pulse. No physical board was opened, reset, flashed or reconfigured.
- **72 host tests passed; 18 ESP-IDF Python 3.10 tests passed.** Node dashboard
  state tests passed. Real-browser validation was blocked by the desktop CDP session.
- **231 protected files unchanged**, including recordings, labels, split metadata,
  firmware backups and experiment firmware files in the preservation manifest.
  No USB serial ESP32 appeared in the final port listing; dashboard port 8766 is closed.

## 1. Reproduction and audit

Original first-night outputs are retained in
`experiments/overnight-20261119/outputs-preserved-original/`.
`outputs/original_checksums.txt`, `outputs/code_checksums.txt`,
`outputs/protected_checksums.json` and `outputs/final_manifest.json` preserve
the original-output, initial-source, protected-data and final-source inventories.

Re-ran p1, p1b, p1c, p2, p3, p4 and p8. The first five result JSONs are
**byte-identical** to their preserved originals. Every p4 metric matches; only
timing fields differ. p8 was remeasured, and its unsupported Pi estimate is
superseded by the isolated measurements below.

| Finding | Reproduced result | What it does not establish |
|---|---|---|
| Subcarrier MW tests | 51/56 after Bonferroni; Welch 52/56 | Independent observations or a causal person effect |
| Standing shape median | 0.655915 dB using all 51 reference packets | Repeatability across attempts/sessions |
| Independent q1 shape calculation | 0.650844 dB with the reference endpoint excluded, 50 packets | The small difference was not simply rounding |
| Smoothness AUC | 0.9069 at 4 s, 0.940625 at 12 s | Validated feature selection or deployment AUC |
| RF spatial LORO | 0.84375 at 4 s | Session/person/room generalization |
| Reference drift | 0.187772 and 0.300350 dB median; max 1.448854 dB | A predictable drift process |
| Trial abstention | 92.22% at 4 s; 100% at 8 s | That another detector must succeed live |

### Leakage, artifacts and bias

1. **Window overlap:** capture-group LORO keeps all windows of a capture together.
   Hop 2 s, 180 windows, and disjoint hop 4 s, 90 windows, both yield 0.84375.
   This is one sensitivity check, not proof that overlap or dependence never matters.
2. **Structural intervals:** original 30 spans and fixed-scale 2 spans pass the
   existing ordering/overlap checks. Shared same-session references remain a
   possible source of optimistic validation. Structural checks cannot prove emptiness.
3. **Comparison-span contamination risk:** reference ends at 483.199 s;
   the q1/p1 adjacent comparison continues to 498.199 s. Capture preparation
   starts at 494.615 s, a **3.584 s overlap**. It is not a verified empty control.
   Original p1b calls 484–494 s empty, while p1c calls it operator-in-room.
   These conflicting narrative assumptions are not ground truth.
4. **Temporal dependence:** MW counts using 1/2/4 s block medians are
   48/56, 38/56 and 0/56, versus 51/56 packet-wise. The 4 s comparison has only
   3 versus 6 blocks, hence very low power. Blocks may still be dependent.
   This does not disprove a response; it shows why packet counts cannot support
   independent-replicate claims. Welch uses the same dependent data.
5. **Multiplicity:** exactly **62 feature keys × 3 contrasts × 4 window sizes =
   744 AUC comparisons** in p2. Searching signs, features, windows and later RF
   settings increases selection bias. AUC ranks are not p-values; a retroactive
   Bonferroni alpha does not validate them.
6. **Feature-selection bias:** spatial candidates were selected on the same S01
   used for LORO. The original within/reference versus spatial difference is only
   0.84250 versus 0.84375, not the previously implied +0.02.
7. **Recording-specific errors:** original S01-R002 EMPTY is misclassified in every
   LORO window. Other difficult captures include R008/R009/R012. R002 is an anomaly,
   not a proven mislabel; its relatively young reference does not rule out all
   temporal confounds. No record was relabeled, removed or downweighted.

The observed common-level dips are real measurements; hardware/TX causation is
unproven. No observed stale-reference false alarm in this small experiment is not
a guarantee. Healthy packet/gate statistics do not exonerate every hardware effect.
Keep auto-scale and fixed-scale cohorts separate. Do not reinstate linear drift
extrapolation, which performed worse on the measured references.

## 2. Standing detection

`q2_standing.py` compares the fixed-scale standing capture and placement trial.
Its legacy JSON keys containing `person` or `drift_controlled` now explicitly
mean **noncontemporaneous control subtraction**, not isolated causal body response.

| Diagnostic | R001 | Trial standing |
|---|---:|---:|
| Median residual-profile RMS | 0.644 dB | 0.182 dB |
| Adjacent-control-subtracted RMS | 0.560 dB | 0.221 dB |
| Split-half profile correlation | 0.998 | 0.962 |
| Top-five share of squared profile energy | 46.4% | 31.8% |
| Carriers exceeding 2×comparison-span MAD | 45/56 | 27/56 |

The subtracted profiles correlate −0.487. R001 residual-profile correlation with
the later reference-difference vector is +0.987; this differs from p1's +0.665
because the transforms differ. Neither correlation establishes drift causation.
The 2×MAD counts are descriptive, not significance tests or operating thresholds.

R001 third-wise packet shape medians are **0.702, 0.619, 0.695 dB**.
They do not support the prior narrative of a monotonic rise throughout the capture.
Trial thirds are 0.206, 0.224, 0.265 dB. Position, orientation, settling, drift and
unverified comparison occupancy remain confounded. It is not justified to conclude
that both contrasts are purely person-caused or that centimeter shifts explain them.

`csi_stability.py` supplies read-only profile diagnostics: split-half correlation,
temporal MAD, concentration, strongest/unstable index overlap and optional drift
alignment. Positive-edge concentration is a descriptive flag, not proof of AGC.
No diagnostic is used as a new live presence/count threshold.

### Feature-group screening, original S01 only

All use capture-group LORO, 4 s windows, fixed RF settings:

| Group | Macro-F1 | EMPTY recall | STANDING recall |
|---|---:|---:|---:|
| Within + reference | 0.8425 | 0.700 | 0.833 |
| Enhanced + spatial + reference | 0.8438 | 0.700 | 0.833 |
| Add raw-reference-MAD-normalized profile | 0.8380 | 0.683 | 0.833 |
| Add profile features omitting positive-edge indices 48–55 | 0.8549 | 0.717 | 0.850 |
| Add adjacent covariance/temporal autocorrelation | 0.8492 | 0.700 | 0.850 |
| Enhanced without reference | 0.7986 | 0.750 | 0.650 |

WALKING recall was 1.0 in these folds, not “walking solved.” The edge variant adds
three inner-profile features; it does not remove edge information from the whole
feature vector. MAD normalization uses a fixed 0.05 dB numerical floor. These
changes remain in the research script, not the production feature schema.
No significance threshold or winning feature group is established.

## 3. RF optimization and hierarchy

`q3_rf.py` performs one-factor sensitivity, not an exhaustive or nested grid:
depth 4/8/12/unlimited, leaves 1/2/4/8, 100/300/600 trees, unweighted/balanced/
balanced-subsample classes, sqrt/0.5/all feature sampling, and feature subsets.

On the original 180-window 4 s sample:
- Baseline 0.84375.
- Depth 4: 0.86532; leaves 4 or 8: 0.86573; 100 trees: 0.86483.
- 600 trees: 0.84949; balanced weights: 0.85993; all feature sampling: 0.83292.
- No setting was promoted. Repeated selection on one session remains optimistic.

To compare durations fairly, all variants use the **same 120 decision endpoints**
valid at 2/4/8/12 s, with endpoints starting 12 seconds into the guarded span:

| Window | Flat RF | Presence→motion RF |
|---|---:|---:|
| 2 s | 0.89085 | 0.88205 |
| 4 s | 0.89943 | 0.89083 |
| 8 s | 0.84962 | 0.87404 |
| 12 s | 0.84915 | 0.84045 |

The apparent rise from 0.84 to 0.90 changes the endpoint sample and training
windows; it is **not** a demonstrated improvement on the original benchmark.
Longer windows and the hierarchy do not uniformly help.

Paired 4 s flat confusion, rows/columns EMPTY, STANDING, WALKING:
`[[31,9,0],[3,37,0],[0,0,40]]`.
Thus EMPTY false-positive rate remains 9/40 = 22.5% even in this selected sample.
Separate EMPTY/STANDING and STANDING/WALKING tables retain all three prediction
columns, so out-of-pair misses are not discarded. Full per-recording results and
all paired confusion tables are in `outputs/q3_rf.json`.

## 4. Optional CNN audit and changes

- Input `(N,56,T)`, T = window seconds × 5 Hz. Uses the existing quality gates
  and device-time resampling. Removes each timestep's common level, then applies
  per-window global centering/scaling. No fitted cross-session statistics.
- That normalization discards absolute amplitude scale; it is not assumed to
  preserve every weak static-presence cue or equal reference-relative RF inputs.
- CPU-only Conv1d v2, 14,243 parameters for three classes, dropout, AdamW weight
  decay, training-class balance, seeded initialization/training, session-disjoint
  validation, patience/min-delta early stopping and best-weight restoration.
- Saves architecture/normalization version, config and stopping diagnostics.
  Default loading rejects synthetic or missing-provenance bundles.
  Synthetic round-trip tests explicitly use a research-only loader, never pretend
  synthetic data were operator labels. Old v1 CNN weights are incompatible by design.
- `presence_cnn.py` defaults to a readiness audit. Optional `--run` compares RF
  and CNN on identical valid rows, identical fitting sessions and identical outer
  held sessions. A third whole session controls CNN stopping and enters neither
  model's fit. Frozen sessions are excluded. No checkpoint is deployed by this tool.

**Real training did not run:** fixed-scale has only one populated session with one
class/capture, and no fixed-scale split file. At least three populated all-class
sessions are required for fit/early-stop/assessment. The original cohort also has
only one populated session. Determinism, optimization and pairing tests are software
checks only, not accuracy measurements.

## 5. Dashboard and live models

The dashboard continues to distinguish the **provisional motion heuristic** from
trained classification. Without a valid loaded checkpoint it displays
**MODEL NOT TRAINED** and unavailable probabilities.

Changes:
- RF load checks feature version/names/window/class order, estimator input width,
  enhanced/spatial/reference flags, operator-data origin, training sessions and
  intervals, validation metadata, frozen-test separation and logical cohort.
- Model ID is a checkpoint hash prefix; model/cohort, reference age/quality and
  latency are exposed. Schema/cohort failures refuse loading.
- Display maps internal UNCERTAIN to **UNKNOWN (UNCERTAIN)**. UNKNOWN is abstention,
  not a fabricated fourth calibrated probability. Classes/probabilities/history
  remain explicit; stale streams hide class probabilities immediately in the UI.
- Missing windows reset smoothing and pending hysteresis. Replacing a reference
  resets hysteresis. NaN, negative or unnormalized model probabilities are rejected.
- Fixed a real 12 s integration bug: inference previously retained only 9 seconds
  of packets. It now retains 13 seconds; the UI/API allow 12-second selection.

These are consistency checks, not cryptographic proof that labels are genuine.
Joblib must only load trusted local artifacts, since deserialization can execute
code. Logical cohort IDs are tied to the dataset directory; they prevent accidental
cross-cohort loading but do not independently attest firmware on the physical board.
No automatic migration or synthetic deployment is performed.

## 6. USB reliability and safe recovery

The old recording reports Errno 6, 4,642 accepted packets, 32 counter gaps and
zero counter resets. This establishes device loss, not whether cable, hub, power,
driver or board caused it. The interrupted trial/recording is preserved.

The previous collector pulsed RTS deliberately on every open. That has been
removed. `csi_serial.py` sets DTR/RTS inactive **before opening**, issues no writes,
and provides three bounded initial open attempts. It never retries a failed read
to silently continue the same recording.

New collection is gated on the receiver's current `wifi:mode : sta (...)` boot
banner matching `--receiver-mac`, default RX1 `e0:8c:fe:e6:79:d0`. CSI rows contain
the transmitter's spoofed address, not receiver identity. Port names and USB bridge
serial numbers are not treated as sufficient MAC proof.

If no identity/header arrives within 10 seconds, startup stops safely. Running
firmware may not emit another banner without an approved physical restart; this is
an intentional fail-closed limitation, not a reason to reset automatically.
On disconnect, summary marks partial, raw files remain, stream failure is logged,
references are invalidated and active trial/capture is interrupted. Recovery requires
a new raw recording and fresh guided reference; only session metadata may resume.

Mock tests cover inactive line setup, no writes, bounded retries, cancellation,
RX-vs-TX identity, mismatch rejection and terminal read failure with preserved raw
logs. Physical line transients, reconnect stability and driver behavior remain
unverified. No hardware action was attempted.

## 7. Data gaps, collection and two people

`outputs/q8_data.json` contains the actual schedules, counts and quality audit.
Both dataset source recordings verify byte-for-byte against serial CSI rows:
5,822 original accepted rows and 4,642 fixed-scale accepted rows. Rejected serial
rows are accounted for, not silently treated as accepted packets.

- Original auto-scale S01: 5/class, 15 captures; S02: zero captures.
- Fixed-scale S01: one PERSON_STANDING, no EMPTY/WALKING/TWO_PEOPLE.
- R001 usable 126/130 packets, three gaps, two-second transition guards. Its
  10 s reference was subsequently invalidated. Fresh reference required.
- S03/S04 and S05/S06 do not exist in the fixed-scale cohort.
- Original split reserves S05/S06; fixed-scale split is absent. No split file was
  silently copied or created. Reserve those IDs and create its own split before tuning.
- Five captures/class in each of two holdout sessions means **10/class aggregate**,
  not 10/class in each. RF permits two populated sessions, recommends three; the
  optional CNN comparison requires three. No other-person claim from P01 alone.
- No explicit transition or still-vs-sway annotations exist. Do not infer them
  from prep periods, waiting spans, signal intensity or retrospective hypotheses.

The detailed prospective protocol is
`experiments/phase2-20261119/COLLECTION_PROTOCOL.md`: finish S01's 14 remaining
captures, S03/S04 training sessions, untouched S05/S06, additional REP training
sessions for independently entered standing/orientation repeats, explicit return-to-
empty controls and separately timestamped transitions.

Two-person head reuse: existing presence→motion→conditional-one/two hierarchy.
No counting model is trained. The protocol includes BOTH_STANDING, ONE_WALKING
and BOTH_WALKING, participant IDs, matched one-person controls and swapped roles.
Single-link amplitudes do not uniquely identify people count. If independent
sessions remain inseparable, consider a non-collinear RX or validated mmWave counter
with aligned timestamps and explicit sensor-quality/unknown states. Multi-RX/mmWave
fusion is a design proposal, not an implemented or validated counting capability.

## 8. Validation and resources

| Check | Result |
|---|---|
| Complete host suite | **72 passed**, 71.178 s |
| ESP-IDF Python 3.10 metrics/trial/serial subset | **18 passed**, 0.021 s |
| Collector import in IDF environment | Pass, no numpy/sklearn needed |
| Python syntax | Parsed host and phase-2 scripts |
| JavaScript syntax/state harness | Pass, 13 assertions, no network or real model |
| Raw source alignment | Both dataset source recordings pass |
| Protected data/firmware checksums | 231 files, zero changes/missing |
| Real browser | **Blocked**: stale CDP target; new target creation prohibited |
| Physical USB recovery / Pi hardware | Not tested, hardware absent |

The initial Node fixture lacked DOM `.after()` and failed before running assertions.
The fixture was corrected and rerun successfully. No production JS error was
established by that fixture failure. Browser diagnostics reported no installation
fault, but attachment remained unusable; no claimed browser screenshot/layout test.

Mac arm64, Python 3.14.2, numpy 2.4.2, scipy 1.17.0, sklearn 1.8.0, torch 2.10.0.
Isolated-process `q9_resources.py`, 100 warmed measurements:

| Architecture | Input transform + prediction median / p95 | Serialized weights | Peak process RSS |
|---|---:|---:|---:|
| 300-tree RF | 14.10 / 15.58 ms | 10.70 MB | 260.83 MB |
| CNN v2 | 0.487 / 0.568 ms | 59.67 kB | 253.46 MB |

RF is synthetically fitted and CNN weights are synthetic, solely architecture timing.
Neither becomes a deployed artifact. RSS is lifetime high-water mark including
imports, decoding and fitting, not steady-state inference-only allocation. Earlier
~0.2 MB tracemalloc was incremental traced allocation, **not total memory**.
No Pi 5 speed multiplier or hardware latency guarantee is justified.
Observation and smoothing delay dominate CPU time and require separately annotated
transitions to measure end-to-end. No transition-latency accuracy claim is made.

## 9. Changed files and preservation

Modified host files: `csi_cnn.py`, `csi_live_model.py`, `csi_dataset.py`,
`csi_features.py` (comment only), `presence_ml.py`, `presence_compare.py`,
`live_csi.py`, `live_csi.html`, `test_csi_cnn.py`, `test_csi_http.py`, `README.md`.

Added phase-2 host files: `csi_stability.py`, `test_csi_stability.py`,
`csi_provenance.py`, `csi_serial.py`, `presence_cnn.py`, `test_csi_phase2.py`,
`test_csi_serial.py`, `test_csi_dashboard.cjs`.
The stability module/tests were created before this continuation's host snapshot,
then corrected during this continuation.

Research scripts: q1 verification, q2 standing, q2b feature screening, q3 RF,
q8 data, q9 resources and preservation. Added protocol, rollback helper, manifests,
JSON results and validation logs. First-night p1–p4/p8 generated outputs were rerun;
their original copies are preserved. First-night scripts/findings remain historical
records and are superseded by the corrections here.

No recordings, existing labels/split files, firmware, firmware backups or checkpoints
were overwritten. No sensors were reset or flashed. No model job or collector was
left running. Port 8766 remains available.

## 10. Reproduction commands

From `/Users/shivam/esp/phantom-hardware`:

```bash
python3 experiments/phase2-20261119/q1_verify.py
python3 experiments/phase2-20261119/q2_standing.py
python3 experiments/phase2-20261119/q2b_feature_groups.py
python3 experiments/phase2-20261119/q3_rf.py
python3 experiments/phase2-20261119/q8_data.py
python3 experiments/phase2-20261119/q9_resources.py
python3 experiments/phase2-20261119/q9_preservation.py

# Choose a new output path; readiness audits never overwrite.
python3 presence_cnn.py --dataset datasets/presence-fixed-scale \
  --output experiments/phase2-20261119/outputs/cnn-readiness-next.json

python3 -m unittest test_csi_metrics test_csi_trial test_presence \
  test_csi_extensions test_csi_http test_csi_spatial test_csi_cnn \
  test_csi_live_hysteresis test_csi_stability test_csi_serial test_csi_phase2
node test_csi_dashboard.cjs

/Users/shivam/.espressif/python_env/idf5.4_py3.10_env/bin/python \
  -m unittest test_csi_metrics test_csi_trial test_csi_serial
```

q scripts overwrite their own generated phase-2 results only. Preserve a versioned
copy before a new research iteration. Do not select models from S05/S06, do not
substitute synthetic results, and do not treat the earlier p8 Pi comment as a benchmark.

## 11. Rollback and next physical action

There is no git repository. Actual host backups now exist at
`experiments/phase2-20261119/host-backup/`, with SHA256 checksums. The final manifest
lists changed/new files; `outputs/host-changes.diff` is a unified snapshot diff.
This snapshot restores the start of this continuation, not an invented earlier mtime.
It does not restore an unavailable pre-first-night source version.

```bash
# Safe preview, verifies both backups and absence of later edits:
python3 experiments/phase2-20261119/rollback.py
# Only if rollback is intended:
python3 experiments/phase2-20261119/rollback.py --apply
```

The helper refuses to overwrite later host edits, restores only snapshotted modified
host files and never deletes new modules/tests/reports or touches datasets/firmware.
**Caution:** reverting `live_csi.py` restores its old reset-pulse behavior. Do not run
that old collector on hardware without reset approval.
Firmware rollback remains documented in
`firmware-experiments/rx-fixed-scale-v1/manifest.json`, backed by the preserved
`backups/rx-e08cfee679d0-pre-fixed-scale-20261118-234707-115200.bin`.
No firmware rollback command was run.

Next physical step: reconnect the labeled RX/TX and inspect cabling. Follow the
protocol's passive MAC verification and approved boot-banner procedure, start a new
recording on port 8766, resume fixed-scale S01, and record a fresh **30 s guided
empty-room reference** before the remaining 14 captures. Any physical restart,
reset, firmware change or flash still requires operator approval.
