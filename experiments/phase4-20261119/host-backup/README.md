# PHANTOM hardware bring-up

Local workspace, separate from both PHANTOM research and PHANTOM-Agent repositories. Do not publish flash backups or raw recordings. These may contain private device configuration. No building Wi-Fi credentials are required: the examples exchange ESP-NOW packets directly.

## Current status: Phase 3 offline validation

See `PHASE3_PRE_HARDWARE_RESULTS.md` and
`experiments/phase3-20261119/COLLECTION_PROTOCOL.md` for the current conclusions.
Historical setup/reset commands below are **not authorization to run them**.
The current live collector does not deliberately reset the board and requires
passive receiver identity verification. Fixed-scale firmware remains unchanged.
No model was deployed; stationary presence and people counting remain unvalidated.
Phase 3 reserves **S04 for calibration**, adds DEV03 development, and keeps S05/S06
untouched. Legacy training commands do not yet reserve S04 automatically.

Offline replay, no serial port opened:

```bash
python3 csi_replay.py --recording /absolute/saved-recording --output /absolute/new-replay-directory
python3 replay_dashboard.py --replay-dir /absolute/new-replay-directory --http-port 8767
```

The dashboard explicitly labels REPLAY or SIMULATION and rejects all POST actions.
Port 8766 remains reserved for an operator-approved real restart. New replay output
directories never overwrite previous results.

## Device assignment (verified by chip/MAC read)

| Role | Port at setup | Factory MAC | Chip / flash |
|---|---|---|---|
| TX | /dev/cu.usbserial-0001 | 30:76:f5:94:40:f8 | ESP32-D0WD-V3 rev3.1 / 4 MB |
| RX1 | /dev/cu.usbserial-4 | e0:8c:fe:e6:79:d0 | ESP32-D0WD-V3 rev3.1 / 4 MB |

Physical identification confirmed by the user on November 18, 2026: the board with the yellow sticker is the receiver (RX1).

Ports may change after reconnection. Verify identity before writing flash. TX firmware uses upstream's locally administered source MAC 1a:00:00:00:00:00; this differs from factory identity above. RX keeps factory MAC and filters CSI by that TX address. Label physical boards before disconnecting.

## Software

- Espressif ESP-IDF v5.4.2, commit f5c3654a1c2d2a01f7f67def7a0dc48e691f63c0.
- ESP-CSI commit 8633d67152db2808f141cc1595970aa9cf406045, locally patched; see phantom-example.patch. Preserve upstream notices/licenses.
- Both examples target original `esp32`, channel 11, HT20, MCS0 long GI; TX starts at 5 packets/sec to check reliable text logging at 115200 baud. This is a quality pilot rate, not an established model sampling setting.
- RX gain-control code is disabled by upstream for original ESP32. No learned room normalization or deployed classifier.
- Native ARM tools, isolated Python 3.10 environment, CMake 3.31.10 and Ninja. TLS verification remains enabled using certifi.

Activate tools:

```bash
source /Users/shivam/esp/phantom-hardware/env.sh
```

Build (does not flash):

```bash
cd /Users/shivam/esp/phantom-hardware/esp-csi/examples/get-started/csi_send
idf.py build
cd /Users/shivam/esp/phantom-hardware/esp-csi/examples/get-started/csi_recv
idf.py build
```

After successful backups and verified role/port assignment, flash at the known stable speed:

```bash
cd /Users/shivam/esp/phantom-hardware/esp-csi/examples/get-started/csi_send
idf.py -p /dev/cu.usbserial-0001 -b 115200 flash
cd /Users/shivam/esp/phantom-hardware/esp-csi/examples/get-started/csi_recv
idf.py -p /dev/cu.usbserial-4 -b 115200 flash
```

Capture a quality pilot to a NEW directory (reset RX with its EN button just after starting capture if the header is absent):

```bash
python /Users/shivam/esp/phantom-hardware/capture.py --port /dev/cu.usbserial-4 --reset --seconds 30 --output /Users/shivam/esp/phantom-hardware/recordings/pilot-02
```

Capture preserves serial text, validated packet CSV, host monotonic timing and quality summary. Its label is unknown: no empty/walking truth is inferred. The upstream `id` field is read from the ESP-NOW payload at offset 15 and is intended to contain the transmitter counter; validate its progression before using it to estimate missing packets. Device timestamps wrap and clocks are independent across receivers. No FFT or model inference until layout/timing are validated. The original S3-only PHANTOM parser/model is not compatible merely because this output is CSV.

Keep radar disconnected during this stage. Record separate empty calibration and independent labeled evaluation files later; do not train on the quality pilot or call it an accuracy benchmark.

## Live CSI viewer

Run from any Terminal (only one process may hold the RX serial port):

```bash
/Users/shivam/.espressif/python_env/idf5.4_py3.10_env/bin/python /Users/shivam/esp/phantom-hardware/live_csi.py
```

Open http://127.0.0.1:8765 in your browser. The viewer resets RX to retrieve its header, reads real packets at 115200 baud, plots HT-LTF -20/-10/+10/+20 amplitudes using the verified HT20/non-STBC 256-byte layout, and saves raw CSV/text plus host timing under a unique recordings/live-* directory. It does not flash firmware or run inference. The TX runs its installed firmware whenever powered. Capture auto-stops after 30 minutes; the page then displays STOPPED. Ctrl-C in its Terminal stops the server earlier. A closed browser tab alone does not stop collection. Closing/disconnecting streams is shown as unavailable/stale, not zero-valued measurements.

Amplitude is sqrt(imaginary² + real²) in arbitrary hardware units. HT20 LTF ordering is documented in https://docs.espressif.com/projects/esp-idf/en/v5.4.2/esp32/api-guides/wifi.html#wi-fi-channel-state-information : first 64 complex LLTF slots then 64 HT-LTF slots, each ordered 0..31,-32..-1. Selected carriers exclude guards/DC and the first four invalid LLTF bytes. Unsupported metadata/payloads are rejected; do not reuse this decoder for other layouts. Missing TX-ID counts indicate observed counter gaps, not independently measured over-air packet loss. No activity labels are assigned to these recordings.

### Calibrated channel monitor (November 18 update)

The viewer now compares all 56 active HT-LTF subcarriers with a user-recorded ten-second reference. Click **Record 10-second reference** while the scene is still. The pattern score is the RMS change in dB after subtracting the median common level shift. Its one-second median is compared with an empirical reference-variation threshold. The overall level shift is also displayed, because normalization can remove real attenuation as well as receiver gain changes. Raw amplitudes remain available under connection details.

Calibration is invalidated by a device counter restart, channel change, or a gap over two seconds. New calibrations clear earlier chart comparisons. Reference values, thresholds and user hand/phone/clear-path markers are recorded in `events.jsonl`. `packets.csv` and `serial.txt` preserve the raw measurements. The new heatmap uses fixed ±12 dB colors and the line plots fit their axes to the observations. This supersedes the old viewer's four-carrier fixed-scale display description above.

These are channel-change diagnostics. Sensitivity to a hand or phone must be measured with repeatable, labeled placement and removal trials. The original 5 Hz firmware and 115200-baud link remain installed. Raising the radio rate requires checking serial capacity and receiver callback logging before reflashing either board.

### Guided placement repeatability check

After calibrating a clear path, **Start new placement test** records one clear/object training pair and then two held-out clear/object pairs. Each interval has 8 seconds for placement and return to the resting position, followed by 15 scored seconds. A second is valid only with at least three packets; an interval needs at least 10 of its 15 seconds to be sufficient. Insufficient data is reported as missing, never as correct or uncertain.

The learned nearest-center comparison uses both median pattern-change and median level-shift features and stays frozen through all held-out intervals. Training separation must be at least 3 normalized units. A repeatability pass requires all four held-out intervals to be sufficient and at least 90% correct on valid seconds in every interval; uncertain seconds are not correct. Clear-path object calls are false alarms, object-path clear calls are misses, and uncertain and missing seconds have separate counts. Feature summaries report median and IQR per held-out interval. This is a check for that fixed object and placement, not a general accuracy claim. All scored ranges and interval results are saved in `events.jsonl`.

Run calculation and guided-trial checks with the same Python environment used for the viewer:

```bash
python -m unittest -v test_csi_metrics test_csi_trial
```

On November 18 after the 10-foot layout reconnection, runtime firmware output identified `/dev/cu.usbserial-4` as TX. Valid CSI receiver packets were verified on `/dev/cu.usbserial-0001`. The yellow-sticker board remains RX1. Port names must be checked again after reconnection. Launch the current session with `live_csi.py --port /dev/cu.usbserial-0001`.

## Supervised presence pipeline

Implemented for **EMPTY**, **PERSON_STANDING**, and **PERSON_WALKING**, using this collector and dashboard. No human-labeled dataset or validated presence model exists yet. Synthetic tests validate the software, not detection accuracy. The earlier hand/object trials and quality pilots are not human-presence training data.

Use the existing system `python3` (3.14.2) for ML. Tested dependencies are in `requirements-presence.txt`; none were installed into or changed in the ESP-IDF environment. The plain collector still runs with ESP-IDF Python 3.10 and pyserial, without numpy or scikit-learn. Live inference is optional via `--model`; this supersedes the earlier viewer's “does not run inference” description.

### Raw data and labels

`packets.csv` preserves all 256 signed I/Q values and metadata of every accepted packet. CSV formatting is not a byte-identical serial-file copy; the field values are unchanged. `serial.txt` also retains rejected CSI lines. `timing.jsonl` records host arrival times, device times, and an explicit zero-based `row` join key, excluding repeated CSV headers. Older live captures are joined by order and checked by packet ID and device time. Features are always recomputed from raw I/Q, not the stored derived features.

Verify a **stopped** live recording, since reading three actively written files is not an atomic snapshot:

```bash
cd /Users/shivam/esp/phantom-hardware
python3 presence_ml.py verify-raw recordings/live-20261118-213956
```

The command checks serial/CSV field equality and CSV/timing alignment. A mismatch fails rather than silently truncating. Pilot captures using `host_timing.jsonl` are not supported by the ML loader and remain untouched.

Dataset metadata lives in `datasets/presence/<session>/session.json` and append-only `labels.jsonl`. Each label contains class, session/person/layout IDs, position, capture/usable host-time bounds, wall timestamps, packet counts, and its reference interval. The raw files stay in `recordings/live-*`. Discarding adds a flag, never deletes raw data. Low-quality captures are recorded and requeued. Tests use temporary datasets, not this directory.

### Physical collection plan

Target **six genuinely separate sessions**, five recordings per class per session: **30 × 30 s per class**, 90 recordings total. Use S01–S04 for training/validation and reserve S05–S06 for testing. Space sessions over different times, ideally different days. Renaming parts of one continuous experiment does not make independent sessions.

1. Tape both boards and cables in place. Keep the laptop, antennas, furniture and doors in the same configuration across classes. Do not move either ESP32. Mark the five standing positions and three walking routes offered in the dashboard. If a route is unsafe or unavailable, choose another offered route and document the limitation in session notes.
2. Freeze the split **before training**, preferably before any collection:

   ```bash
   python3 presence_ml.py split --test-sessions S05,S06
   ```

   This creates `datasets/presence/split.json` once and refuses to overwrite it.
3. Only one collector may own RX1. Start after checking the receiver's current port and stopping any previous collector cleanly:

   ```bash
   python3 live_csi.py --port /dev/cu.usbserial-0001 --http-port 8766 --minutes 120
   ```

   Open http://127.0.0.1:8766. Opening the serial connection resets RX to retrieve the header, but does not flash it or change saved configuration. Verify fresh packets near 5 Hz and no repeated counter resets before collecting.
4. In **Presence dataset**, enter session S01, a pseudonymous person ID such as P01, the unchanged layout ID, and five recordings per class. Use a new session ID for each separate visit. Resume only an interrupted visit with the same person/layout; resuming requires a fresh empty-room reference.
5. Click **Record empty-room reference**. You have 15 s to leave the room, then approximately 10 s of reference data are captured. Stay outside until the completion tone. This is separate calibration data, never scored or assigned to an activity class. Keep the door in the same state for occupied and empty recordings. Leave the room far enough that your outside movement does not dominate the link.
6. Click **Record next** and follow the displayed label/position. Every capture allows 15 s preparation, then records 30 s:
   - **EMPTY:** nobody in the room, including the operator.
   - **PERSON_STANDING:** remain at the selected mark, arms relaxed, breathe normally.
   - **PERSON_WALKING:** walk the selected route continuously at a normal pace.
   The first and last 2 s of capture are excluded, leaving 26 s usable. If 15 s is insufficient to reach the position, abort rather than mislabeling data. Verify tones are audible before relying on them. The browser must remain open for prompts and automatic sequencing, though server-side recording does not depend on polling.
7. Return only after the end tone. Discard the last recording if someone entered, the wrong activity occurred, or a board moved. Use manual sequencing initially; automatic sequencing is optional. End the session after its 15 captures. Plan roughly 12–15 minutes per session including preparation, longer with breaks.

Use the same person ID for the same individual. One person is enough for a personal baseline, not generalization to other people. Include multiple people across sessions for broader coverage; unseen-person claims need person-disjoint testing in addition to session separation. If either board must move, stop and use a new layout/dataset rather than mixing geometries without a plan.

### Training, validation, evaluation

Run these from the workspace, with unique output directories:

```bash
python3 presence_ml.py status --windows
python3 presence_ml.py train --task walk-vs-empty --output models/walk-v1
python3 presence_ml.py train --task three-class --output models/presence-v1
# Freeze both models before looking at either test result.
python3 presence_ml.py evaluate --model models/walk-v1
python3 presence_ml.py evaluate --model models/presence-v1
```

`status --windows` extracts training windows only. The training grid compares within-window features against within-window plus reference features, and Random Forest depth/leaf/feature-sampling settings, using 300 trees and fixed seed 0. Leave-one-session-out folds contain entire sessions. No random overlapping-window splits, global normalization, or test-fitted preprocessing are used. Fold metrics used for model selection are optimistic validation estimates, not held-out performance.

Each session has its own independently recorded empty-room reference, including held-out sessions. That is a **calibration-assisted deployment protocol**, not zero-calibration generalization: test calibration does not retrain trees or tune parameters. References must be recorded before the corresponding capture, belong to that session/raw recording, and never overlap any labeled capture. Overlapping labeled intervals or shared reference intervals across session IDs are rejected. Model artifacts preserve training interval provenance for evaluation checks.

Evaluation reports per-class precision, recall and F1, confusion matrix, empty-room false-positive rate, per-session results, per-recording majority decisions, invalid windows, excluded/aborted recordings, and median/p95/max CPU latency for extraction plus one prediction. The existing threshold monitor is evaluated with each session's fixed reference, aggregating its one-second median change calls over a window. It can only distinguish change/presence, not standing versus walking, so the three-class comparison is collapsed to EMPTY/PERSON.

`evaluation-*.json` includes raw window probabilities and a separate one-second-hop replay of the live smoothing policy, counting correct/wrong/uncertain/missing decisions. Recording-cluster bootstrap intervals are conditional on the sampled sessions; overlapping windows are not independent, and perfect small samples can yield misleading zero-width intervals. Collect more independent sessions before making reliability claims.

The raw-window targets are standing/walking recall ≥90% and EMPTY false-positive rate <5%. They are targets, **not achieved results**. Invalid windows are reported separately and excluded from raw classification metrics; uncertainty/missing decisions are not counted as correct in live-policy replay. The report labels which policy each metric describes. A successful raw classifier does not automatically validate live smoothing, activity transitions, or a continuously occupied room.

Model directories and frozen splits are never overwritten. Evaluation creates new reports and records dataset-wide test exposure, including evaluations of other models. Do not change features, thresholds or model settings based on S05/S06 results. If you do, those sessions become development data and new held-out sessions are required.

### Features, quality, and live inference

Four-second windows use a two-second hop inside each guarded capture, yielding 12 windows per good recording. At 5 Hz, expect 20 packets/window. Require at least 15 packets, no host/device gap over 1 s, no clock/counter reversal, and no channel change. Missing packets and rejected windows have explicit counts/reasons. Short gaps within accepted windows are linearly interpolated onto a nominal 5 Hz device-time grid for FFT features; this does not recover missing measurements. No long gap is silently filled. Captures with <80% of expected packets in their usable span are requeued.

Features include per-subcarrier amplitude temporal std/range and linear CV summaries, adjacent-subcarrier dB differences, common-level and shape variation, PCA concentration, RSSI variation, and detrended Hann-window FFT energy/band fractions. Optional reference features include level shift, residual spectral bands, shape change and RSSI offset. Phase is not used. At 5 Hz, Nyquist is 2.5 Hz and a four-second window has 0.25 Hz resolution. Much walking Doppler is aliased, so these FFT bands are empirical motion features, not measured walking speed. Standing can resemble an empty room, especially away from the radio path; the recall target may not be achievable with this hardware/layout/rate.

After training, restart the collector with a trusted local model:

```bash
python3 live_csi.py --port /dev/cu.usbserial-0001 --http-port 8766 --minutes 120 \
  --model models/presence-v1
```

Joblib files can execute code when loaded; use only models you trained or otherwise trust. A reference-dependent model needs the guided empty-room reference procedure. The dashboard shows raw probabilities, the mean of up to three recent predictions, and a 120 s history. A class is emitted only if newest and smoothed probabilities are both ≥60% and agree; otherwise it says UNCERTAIN. These are uncalibrated forest probabilities, not guaranteed confidence. Gaps clear smoothing, and a stream stall invalidates the reference. Inference runs once per second separately from serial capture. CPU latency excludes the four-second observation period and additional smoothing delay.

Keep longer continuous EMPTY sessions, natural standing behavior, varied walking speeds, different people and days, and real entry/exit transitions for follow-up validation. Ten 30 s test captures per class are a useful start, not proof of <5% long-term false alarms.

### Tests

```bash
python3 -m unittest -v test_csi_metrics test_csi_trial test_presence test_csi_extensions test_csi_http
/Users/shivam/.espressif/python_env/idf5.4_py3.10_env/bin/python \
  -m unittest -v test_csi_metrics test_csi_trial
```

The synthetic end-to-end test writes raw I/Q, runs collection, freezes a split, trains both tasks, evaluates, and exercises live inference. Its artificial class separability is not a real accuracy result. Vendor ESP-IDF/ESP-CSI firmware suites are outside these host-side changes; no firmware build or flash is required.

## Live motion, baseline comparisons, and two-person experiment

This update extends, rather than replaces, the pipeline above. At inspection on November 18, S01 had been created but contained no completed baseline or activity recordings. No real checkpoint or real confusion matrix existed. S01 metadata and the frozen S05/S06 holdout were retained.

### Immediate display and genuine model activation

The dashboard always shows the RF panel. Without a checkpoint it says **MODEL NOT TRAINED**, and all human-class probabilities are unavailable. A separate **provisional signal-based motion** panel works without training or calibration. It measures median per-carrier temporal variability after removing common gain over four seconds:

- ≤0.35 dB: LOW_MOTION.
- ≥0.75 dB: MOTION_LIKELY.
- Between these: UNCERTAIN.
- <15 packets, a >1 s gap, a clock/counter reversal, or channel change: INSUFFICIENT_DATA.

These fixed, unvalidated thresholds are not RF probabilities, presence detection, or people counting. A stationary person may produce LOW_MOTION; moving objects and interference may produce MOTION_LIKELY. The panel updates once per second and keeps 120 s of history. `predictions.jsonl` saves provisional and, when loaded, trained outputs alongside the raw recording. Stopped/stale streams never display old estimates as current.

In the RF panel, **Train from real labels** trains only non-test sessions, with enhanced+reference features and a new timestamped checkpoint. The job log and outcome appear on the page. Training requires at least two valid training sessions containing every target class. After successful training it activates the checkpoint unless a recording is in progress. A missing or too-short empty-room reference produces REFERENCE NEEDED, not a guess. **Load trained checkpoint** also accepts nested comparison candidates under `models/`.

**Evaluate loaded model** requires explicit confirmation before reading test sessions. Freeze choices first. Evaluation updates the displayed held-out summary and writes per-class and live-policy reports, including uncertainty. Model loading checks feature version/names, window, class order, and stored training/validation provenance. Files must still be trusted, since joblib loading can execute code. Old artifacts are preserved, but incompatible feature versions must be retrained, not silently reinterpreted.

Training reads only the raw prefix needed by completed labeled intervals, so the collector can keep recording later unlabeled packets during training. Full-file raw verification should still be run after capture has stopped.

### Comparing 10 versus 30 seconds without assuming a winner

The guided reference selector supports 10 and 30 seconds, with the same 15 s exit countdown. Both compute per-subcarrier dB medians, MADs and IQRs. Predeclared baseline-quality rules reject insufficient duration, <80% expected packets, gaps >1 s, clock/counter reversal, channel changes, and conspicuous signal motion/drift. The current gates are shape temporal variability >2 dB, 90th-percentile shape steps >2 dB, any shape step >6 dB, 90th-percentile common-level steps >4 dB, beginning/end shape drift >2 dB, or common-level drift >6 dB.

Those are contamination heuristics, not a guarantee that a person is absent. Slow/weak motion can escape them, and a quiet occupied room can pass. Never collect the reference while someone is present. Rejection retains the raw data and logs the reason; it does not automatically try again. Manual diagnostic calibration never substitutes for the guided empty-room reference of a reference-dependent RF.

For paired experiments, collect **30 seconds once**, then compare the first 10 seconds with the full 30 seconds offline. The unused final 20 seconds are not activity data. This controls the scene and supports paired comparison, but the estimates are nested, not independent. Failure of a required reference quality check stops the comparison; do not silently relabel contaminated reference data. Rejected-reference counts are reported separately.

### Motion features and matched 2/4/8-second comparisons

The original `within` and `within+reference` feature sets remain available. `enhanced` and `enhanced+reference` add one-second rolling standard deviation, RMS/p90 temporal derivatives, acceleration, shape derivatives, spectral energy/peak/entropy, and normalized autocorrelation at 0.2, 0.4 and 1 s lags. FFT bins are 0.5, 0.25 and 0.125 Hz for 2/4/8 s windows at the nominal 5 Hz rate. Frequencies above 2.5 Hz alias; these are empirical features, not walking-speed or breathing measurements.

The same extractor is used offline and live. Shorter windows reduce observation delay but contain only about 10 packets; longer windows average more observations but delay transitions. Packet-fraction requirements and the 60% uncertainty threshold are unchanged. Smoothing requires newest/smoothed agreement and clears across invalid windows.

For a single configuration:

```bash
cd /Users/shivam/esp/phantom-hardware
python3 presence_ml.py train --task three-class --window-s 4 --baseline-s 10 \
  --feature-set enhanced+reference --output models/motion-v2
python3 presence_ml.py evaluate --model models/motion-v2
```

For the full paired study:

```bash
# Uses training sessions only; requires recorded 30 s references.
python3 presence_compare.py train --task three-class --output models/compare-motion-v1
# After freezing all settings and collecting S05/S06:
python3 presence_compare.py evaluate --experiment models/compare-motion-v1 \
  --output models/compare-motion-v1/held-out.json
```

`presence_compare.py` compares the original/enhanced reference feature sets across both baseline durations and all three windows. It uses fixed RF settings (300 trees, minimum leaf 4, unlimited depth, sqrt feature sampling), training-session LOSO, matched decision endpoints beginning eight seconds into each usable interval, and the intersection of valid windows across configurations. Reports include exclusions from pairing, reference MAD/IQR, within-reference drift, later EMPTY offsets, threshold baseline, P/R/F1, FPR, standing-called-walking/walking-called-standing counts, and measured extraction+prediction latency. Live-policy replay uses a separate one-second hop and reports uncertainty/missing rates.

The highest validation macro-F1 selects the configuration; ties prefer the shorter window, then shorter reference. The selection is saved in `comparison.json` **before** test data are read and never changes during held-out evaluation. Test reports are paired descriptive evidence, not a new tuning set. A poor test outcome needs new development and new holdouts, not selection of whichever test candidate scored best. No 10/30 or 2/4/8 winner has been measured yet.

### TWO_PEOPLE collection and occupancy evaluation

New sessions can opt into TWO_PEOPLE and must supply two different pseudonymous participant IDs. Existing three-class session schedules are not rewritten. To extend a completed three-class plan, create additional training sessions with two people and new dedicated four-class held-outs as needed. Do not turn S05/S06 into training sessions; if they lack TWO_PEOPLE, their results cannot establish counting performance.

The guided plan records two-person combinations:

1. BOTH_STANDING: A and B at separate marked positions.
2. ONE_WALKING: A stays still, B walks the displayed path.
3. BOTH_WALKING: both move continuously on separated tracks.

For a roughly 10 ft TX–RX line:

- **T1:** A at midpoint on the direct line; B 1 m to its left. Walking tracks cross the line at separated locations.
- **T2:** A 1 m from TX; B 1 m from RX. Walk on opposite sides, parallel to the link.
- **T3:** A/B 1 m left/right of midpoint. Walk separate loops on their own sides.

Do not move a board to create these marks; use only safe routes with enough room. The schedule varies standing orientation (toward RX, toward TX, sideways) and walking pace (slow, normal, brisk), and records scenario, position, participant IDs, orientation and pace. Take separate sessions with A/B roles reversed, both people represented in single-person examples, and other participant combinations if available. Otherwise the model may identify a particular participant or location rather than count people.

Aim initially for **30 recordings per class**, with at least 10 TWO_PEOPLE captures per combination across the dataset and all combinations in both training and held-out sessions. More positions, pairs and independent sessions will likely be necessary. Because S01 is already a three-class session, additional sessions are needed to reach balanced two-person coverage without rewriting it.

```bash
python3 presence_ml.py train --task four-class --architecture flat \
  --feature-set enhanced+reference --baseline-s 10 --window-s 4 --output models/count-flat-v1
python3 presence_ml.py train --task four-class --architecture hierarchical \
  --feature-set enhanced+reference --baseline-s 10 --window-s 4 --output models/count-hierarchy-v1
# Or benchmark all duration/window/feature combinations and both architectures:
python3 presence_compare.py train --task four-class --output models/compare-count-v1
```

The hierarchy uses RFs for presence, then any motion among occupied windows, then one/two occupancy conditional on still/moving. It combines conditional probabilities into the same four output classes as the flat model. TWO_PEOPLE activity-combination labels are required; they are never inferred from test truth during prediction. Reports include ZERO/ONE/TWO occupancy confusion and one-versus-two precision, recall and F1; predictions of ZERO during occupied windows remain errors. No separate counting-success target or claim is invented.

### If the single link cannot count reliably

A single TX/RX channel combines multipath from the whole area. Two still people, one moving person, attenuation changes, and position changes can overlap in feature space. CSI magnitude is not a spatially resolved people count, and more trees cannot recover missing spatial information.

- **Additional ESP32 receivers:** fixed, non-collinear TX→RX links view different paths. Align their windows by verified TX packet counters plus host timing, retain receiver-specific raw CSI, then compare concatenated features or late-fused RF probabilities against this single-link baseline on the same held-out sessions. Add explicit per-receiver missing-data masks. Independent links can reduce ambiguity and blind spots, but do not guarantee exact counting.
- **mmWave:** hardware with range and angle outputs can separate spatial clusters and track distinct targets; Doppler helps motion and micro-motion may help stationary targets. Fuse time-aligned radar tracks/count evidence with CSI instead of treating CSI energy as a count. A Doppler-only module without range/angle cannot provide the same spatial separation. Exact integration depends on the radar model/output format, which was not configured or verified in this work.

No receiver firmware or mmWave firmware was modified. New hardware/rate changes require a separate backup, capacity assessment, and approval.

### Live collection progress, November 18

S01 was subsequently completed with five EMPTY, five PERSON_STANDING and five PERSON_WALKING captures. The operator confirmed that all activities matched the prompts. All six baseline/window combinations produced valid features with no invalid windows; the 4 s condition has 180 overlapping windows, not 180 independent trials. Finalized raw recording `live-20261118-231101` contains 5,822 accepted packets, all matching serial fields exactly, and two rejected serial lines.

S02 was started as a separately calibrated same-day block with P01 and the same fixed layout, in `live-20261118-233050`. Its first two 30 s references were rejected despite operator-confirmed emptiness. Both contained 150 packets, stable channel/packet format and approximately 0.11 dB shape temporal variability, but p90 common-level steps were 5.98/6.22 dB, above the unchanged 4 dB gate. Many jumps correspond to approximately 2×/½× amplitude, with only 0.18/0.19 dB median shape residual and RSSI spanning 2 dB within each attempt. The receiver source uses automatic CSI scaling (`manu_scale=false`); the recorded metadata has no per-packet gain field. Scaling/gain artifacts are therefore suspected, not proven. Rejected references remain preserved; no S02 activity captures or real RF training had begun at this checkpoint. Do not lower the gate, silently reuse S01 calibration, or mix a future firmware-changed cohort into the old protocol without an explicit comparison.

An operator-approved RX-only reset subsequently verified factory MAC `e0:8c:fe:e6:79:d0` and restarted the unchanged firmware, without writing flash. All 2,149 accepted packets in the pre-reset S02 recording were raw-verified. Three subsequent reference failures are logged in `live-20261118-233836`, bringing S02 to five rejected references and zero activity captures. Observed post-reset p90 common-level steps included 5.87 and 6.01 dB; resetting did not resolve the issue. Further firmware/configuration changes require explicit approval.

With explicit operator approval, the receiver was then backed up (verified 4 MB read at 115200 baud, `backups/rx-e08cfee679d0-pre-fixed-scale-20261118-234707-115200.bin`, app bytes matching the preserved build sha256 `4eeb3d72...`) and flashed with an experimental build changing only CSI scaling to manual (`manu_scale=true, shift=0`) in `firmware-experiments/rx-fixed-scale-v1/` (app-only write at 0x20000, digest verified, MAC re-confirmed; original sdkconfig unchanged). Empty-room diagnostics in `live-20261118-235845` versus pre-flash `live-20261118-233836` show per-subcarrier quiet-room std 2.6 vs 9.4 amplitude units, ~2x/0.5x packet-mean jumps at 1.3% vs 18.2% of steps, and no int8 clipping either way (raw range narrowed to -36..47). A new separate-cohort session S01 in `datasets/presence-fixed-scale` (P01, layout-10ft-1) then passed the unchanged 30 s reference gates with wide margin: level step p90 2.51 dB versus the 4 dB limit that auto-scaling S02 failed at 5.87-6.22 dB, shape std 0.15 dB, drift under 0.12 dB. Automatic CSI scaling is therefore confirmed as the cause of the S02 rejections. All fixed-scaling data is a separate cohort and must never be pooled with the original dataset; S05/S06 remain frozen holdout in the original dataset. Rollback instructions are in `firmware-experiments/rx-fixed-scale-v1/manifest.json`.

### Overnight analysis, November 19

A stationary-person placement trial abstained (separation 0.31 vs required 3.0).
The first pass added opt-in spatial features, 12 s windows, live hysteresis,
an optional untrained CNN and diagnostic displays. Its historical results are
in `OVERNIGHT_RESULTS.md`, but its causal and generalization interpretations
are superseded by the phase-2 audit below. Research RFs were fitted transiently;
no deployment checkpoint or real accuracy has been established.

### Phase-2 audit and safety changes

See `OVERNIGHT_PHASE2_RESULTS.md` for reproduced metrics, corrected interpretations,
tests, exact data gaps and actionable rollback. The 51/56 packet-test result,
4 s AUC 0.9069 and RF LORO 0.84375 reproduce, but temporal dependence, one-session
feature selection and an unverified comparison span prevent deployment claims.
The fixed-scale dataset still has only one standing capture, and its own S05/S06
split file has not been created.

The collector no longer deliberately pulses reset on open. It passively verifies
the receiver's boot-banner MAC, retries initial open only, and stops/marks partial
on disconnect. A missing boot banner blocks collection rather than triggering
an automatic reset. Any physical restart or firmware change still needs permission.
Live models require matching logical cohorts and consistent provenance/schema;
stale predictions are unavailable, not silently confident.

Validation: 72 host tests, 18 IDF-Python compatibility tests, and 13 Node dashboard
assertions passed. Real-browser CDP validation and physical USB/Pi checks remain
unverified. Optional CNN training is session-separated and still blocked by data.
The prospective recording plan is
`experiments/phase2-20261119/COLLECTION_PROTOCOL.md`; use it instead of the old
first-night collection/rollback instructions. Port 8766 remains reserved for restart.
