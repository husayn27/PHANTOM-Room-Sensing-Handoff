# PHANTOM field report · December 2, 2026

## Hardware now running

The Mac launcher identified the transmitter on usbserial-0001, the table receiver on usbserial-5, and the door receiver on usbserial-6. The live dashboard showed 20.0 valid packets/s on each receiver, on channel 11, in a two-second observation window. At that observation the table path measured −44 dBm and the door path −48 dBm. Their receiver-record gap counts were 13 and 0, respectively, with zero rejected frames on both. Receiver counter gaps do not measure all over-air losses. Both links returned live inference. The dashboard observed at least one earlier movement prediction. The physical event producing it was unannotated.

This working copy was made from the December 1 extracted PHANTOM repository with local changes and data. The original snapshot has no Git metadata. Comparison against the current remote head was unavailable. The Espressif sender and receiver sources are in firmware-experiments/csi-rate-study-v1; firmware-experiments/UsbCsi contains the door observer. The updated observer compiled with Arduino ESP32 core 3.3.2 (885,911 flash bytes). Its change adds measured PHY rate, MCS and noise floor to future captures. No firmware was written during this session. Current board flash contents and chip revisions were not read back.

## Model and performance

The four-second random forest trains on 291 nonoverlapping windows from 35 classroom and BUET training recordings. A logistic regression baseline was trained on the same inputs. BUET validation selected the forest. The table lists the forest's held-out window results.

| Source | Recordings | Windows | Quiet correctly classified | Motion correctly classified | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| BUET | 10 | 144 | 79/87 | 54/57 | 92.8% |
| Classroom | 8 | 76 | 43/47 | 29/29 | 95.7% |
| Mac room | 8 | 48 | 30/30 | 15/18 | 91.7% |

These are recording splits. Room trials were collected in one previous session and have been reviewed in earlier iterations. They are useful regression data. A prospective session is needed for a blind estimate. Ground-truth event times and a long empty interval were unavailable for these recordings.

The same code used by the dashboard replayed 3,927 accepted frames from eight room trials, 19.08–20.00 valid packets/s. The model uses a rolling four-second window and evaluates after each additional half second of receiver time. After warm-up there were 40 overlapping decisions per trial. Each single-walker and two-walker trial returned movement 40/40 times. The seated-plus-walking trial returned movement 20/40 times. Both empty and all three stationary trials returned quiet throughout. These decisions overlap. A decision cadence of 0.5 s measures neither physical latency nor 320 independent experiments.

A shorter 0.75 s classifier trained on 27 classroom trials achieved 94.4% balanced accuracy on eight classroom test trials and 80.3% on eight room trials. It remains experimental. The empty-calibrated 0.5 s CSI threshold flagged 54 of 200 quiet windows. RSSI variability flagged 61. Both flagged 149/149 moving windows. Threshold selection used only the reported empty baseline, excluded from scoring. See RESEARCH.md for public data and implementation decisions.

## Startup and field collection

Use Run-Three-USB.command from this directory in Mac Terminal. The existing Python 3.11 environment includes numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3 and pyserial 3.5. Hardware identification uses esptool 5.4.0. Close another serial monitor before launching. For a second computer install those versions in .venv and install esptool on PATH. The USB path discovery targets macOS.

Open http://127.0.0.1:8782/live on the Mac. The server listens on the LAN by default. To use a phone, join the same LAN and open http://MAC_LAN_IP:8782/live, substituting the Mac's Wi-Fi IP from System Settings. Phone access depends on the network allowing traffic between devices. For local-only use set PHANTOM_BIND=127.0.0.1 before launch. Run one live collector at a time.

Place the transmitter where both intended paths cross areas people can actually walk through. Separate the two receiver paths so one walk can intersect each individually. Fix antenna orientation and height, mark the paths on the floor, and keep cables and boards stationary throughout the recording. The illustrative map is a schematic. A crossing of the line between the receivers has no direct third-link measurement.

Use **Start timed session** with both valid packet rates positive. Follow the on-screen prompts for approximately four minutes. Use an observer for motion onset/end markers when available. Each session saves host-timestamped, receiver-labeled frames and a cue manifest in recordings/crossing-sessions. Review cue compliance before scoring. Give the operator a clear sightline to the cues or use the phone. Calibration and zone trials are under /zones. Use separate training and test trials, and repeat after moving hardware. Stationary intervals supply quiet negatives, never automatic evidence of an empty room.

Use Replay-Room.command to play the mixed seated/walking recording through the streaming code with real timing. It needs the dashboard port free. Alternatively open public_csi/Room-Replay.html for a standalone viewer of all eight archived trials. The online replay listens to no USB device.

## Reproduction

Run from this working directory:

```sh
.venv/bin/python public_csi/compare_motion.py ~/Downloads/esp32-based-presence-and-motion-detection-using-wifi-csi-main.zip
.venv/bin/python phantom_fast_model_study.py
.venv/bin/python phantom_short_window_study.py recordings/web-tests/20261201-195258-027598
.venv/bin/python phantom_motion_replay.py recordings/web-tests/20261201-195258-027598 --out public_csi/live-path-replay.json
.venv/bin/python public_csi/export_room_replay.py
.venv/bin/python -m unittest test_phantom_usb_replay test_csi_metrics test_csi_serial test_csi_trial test_phantom_pair test_csi_live_hysteresis test_csi_stability
```

For the two-archive pretraining run use public_csi/train.py as documented in public_csi/README.md. Fresh output is in public_csi/reproduction-dec02. Evaluate a new completed session with phantom_guided_evaluation.py followed by its directory. Onset latency requires an observer to mark every physical transition. Without markers the script reports per-cue coverage and inferred movement intervals only.

## Verification status

Thirty-two focused automated tests passed, including malformed CSI, stale links, occupancy uncertainty, timed capture closure, and existing serial/metric tests. A separate legacy pytest-based replay module could not run in the project environment because pytest is missing. Both JavaScript bundles parsed; the live page and both link diagnostics were inspected in the browser.

**Established:** two live links producing real CSI, real-time model inference and displaying RF diagnostics. Archived single-link motion testing and separately reported public/classroom benchmarks.

**Awaiting physical evidence:** crossed-link attribution, direction, event precision/recall and latency, long-duration empty false alarms, one-hour stability, actual disconnect/reconnect recovery, phone and second-room testing. The 50–100 Hz rate objective exceeds the measured 20 Hz. A receiver can recover on its original port after an identity check; a reassigned port requires restarting the launcher.

**Experimental:** short-window classifier, supervised zone calibration, recent-motion occupancy memory. The display retains possible occupancy for 60 s after observed movement then returns unknown. That duration is a configurable-in-code heuristic with no stationary-presence validation.

**Unsupported:** identifying seated or standing people from a quiet link, counting people, reliable unseen-room activity recognition, breathing, precise coordinates and confirmed entries/exits. A third independently scheduled path would add spatial evidence, subject to a controlled head-to-head comparison.
