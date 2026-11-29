# Phase 8 · Adaptive five-sensor fusion and Raspberry Pi 5 package

**Status: EXPLORATORY_WITHIN_SESSION. Not independently validated.**
Everything below uses one visit (P7-S01), one room, one participant and one sensor placement. The any-radar
occupancy rule and the decision-level fusion were designed *after* looking at the B02-06 failure, so B02-06 is
not an independent test, and the simulated blind-radar scenarios reuse the same session. The strict gate in
`phantom_five_research.py` is unchanged. Firmware, original recordings, phase 7 models and phase 7 results were
not modified. No new physical trials were recorded. Two-person detection is still future work.

## 1. What was built

| File | Purpose |
|---|---|
| `phantom_adaptive.py` | Separate expert per occupancy sensor (radar 1, radar 2, Wi-Fi CSI). Occupancy = OCCUPIED if any fresh radar says so; activity from radar + CSI; CSI alone only when both radars are gone. Light and accelerometer are context only and never vote. Missing or stale sensors are dropped, never filled in. |
| `phantom_adaptive_eval.py` | Leave-one-block-out evaluation of all strategies on recorded and SIMULATED failures; writes `experiments/phase8-adaptive-20261128/run-01/results.json` |
| `phantom_live8.py` + `.html` | Dashboard on 127.0.0.1:8774: LIVE (read-only tail of the collector journal), REPLAY of recorded trials, SIMULATED failures (in memory only), phase 7 CNN side by side, strategy table, performance, evaluation tables |
| `phantom_pi.py`, `deploy/pi5/` | Raspberry Pi 5 package: board identification, pre-flight check, systemd services, disk guard, install and bundle scripts |
| `experiments/phase8-adaptive-20261128/make_comparison.py` | Formats `results.json` into `comparison.md` / `comparison.json` (no new computation) |

## 2. Is the false-empty problem resolved?

**For the failure that was observed, yes; in general, only partly.**

- B02-06 (person present, radar 1 does not see them): the original phase 7 CNN said VACANT in 6/6 evaluation windows.
  Adaptive fusion says OCCUPIED in 6/6, because radar 2 sees the person. In the container replay of the same raw
  bytes at one decision per second, adaptive was OCCUPIED in 27/27 decisions while the radar 1 expert said EMPTY.
- When one radar is SIMULATED as blind on the static trials, the false-empty rate drops from 1.00 (CNN) to 0.03 (adaptive).
- **Not resolved:** if the radar that *can* see the person is lost, adaptive fusion still says VACANT. B02-06 with
  radar 2 removed (SIMULATED) gives 0/6 OCCUPIED; CSI cannot override a radar that says EMPTY.

## 3. Comparison (from `experiments/phase8-adaptive-20261128/comparison.md`)

Static trials, 54 windows, leave-one-block-out experts. Cell = macro F1 / false-empty rate / no-decision rate.
Radar-native = the radars' own firmware presence flag on either radar (occupancy only, so shown as occupancy accuracy).

| Scenario | Original CNN | Radar-native (occ. acc.) | Decision fusion (mean) | Adaptive |
|---|---|---|---|---|
| Recorded, unmodified | 1.00 / 0.00 / 0.00 | 0.94 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| SIMULATED radar 1 blind | 0.17 / **1.00** / 0.00 | 0.94 | 0.84 / 0.22 / 0.00 | 0.96 / **0.03** / 0.00 |
| SIMULATED radar 2 blind | 0.54 / 0.39 / 0.00 | 0.94 | 0.84 / 0.22 / 0.00 | 1.00 / 0.00 / 0.00 |
| SIMULATED radar 1 removed | no decision (100%) | 0.94 | 0.98 / 0.03 / 0.00 | 0.96 / 0.03 / 0.00 |
| SIMULATED radar 2 removed | no decision (100%) | 1.00 | 1.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| SIMULATED both radars removed | no decision (100%) | no decision | 0.75 / 0.14 / 0.00 | 0.75 / 0.14 / 0.00 (CSI only) |
| SIMULATED 30% CSI packets dropped | 1.00 / 0.00 / 0.00 | 0.94 | 0.98 / 0.03 / 0.00 | 1.00 / 0.00 / 0.00 |

Event trials (recorded, agreement with planned-cue occupancy; cues are planned, not measured crossings):

| Trial / phase | Original CNN | Radar-native | Decision fusion | Adaptive |
|---|---|---|---|---|
| B02-06 OCCUPIED (radar 1 blind) | **0.00** | 1.00 | 0.67 | **1.00** |
| B03-06 OCCUPIED | 1.00 | 1.00 | 1.00 | 1.00 |
| B02-05 final VACANT, 36–48 s | 1.00 | 0.00 | 0.67 | 0.56 |
| B03-05 final VACANT, 36–48 s | 0.89 | 0.00 | 0.56 | 0.56 |

The trade-off is visible: "any radar" removes false empties but keeps OCCUPIED longer after the person leaves,
because a radar keeps reporting presence after exit (radar-native scores 0.00 in that phase). The CNN is better
at the final VACANT phase.

## 4. Disconnects and reconnects

- **Real hardware, disconnect:** both boards have been unplugged since about 21:07. The collector (PID 23982) journaled
  each retry (about 800 per board, every 5 s, with the OS error) and kept running. The dashboard shows
  "NO LIVE DATA for … s · collector link disconnected · last collector fault …" and UNKNOWN, never a guess
  (`experiments/phase8-adaptive-20261128/screenshots/final-live-disconnected.png`).
- **Real hardware, reconnect: observed.** After about 2.7 hours unplugged, the boards were plugged back in at about
  23:49 (TX) and 23:50 (RX). The same collector process resumed recording with no restart (new epochs 1945 and 1953),
  the dashboard returned to mode FULL, and its read-only tail verified 47,730 and 143,598 new journal entries with no errors.
  The accelerometer then reported the RX board tilted 109° from the training placement, so the dashboard lowered
  reliability to MEDIUM. This was a live check, not a labeled trial.
- **Emulated reconnect (Debian arm64 container, not a Pi):** a pseudo-terminal emulator replayed 120 s of real
  acquisition-01 serial bytes into the real collector and dashboard. Unplug of the TX board → link disconnected, mode
  DEGRADED, radar 1 listed as missing; replug → FULL again within about 7 s; both unplugged → CSI_ONLY, then UNKNOWN.
  The sealed acquisition passed `phantom_pair.py inspect`. Evidence: `experiments/phase8-adaptive-20261128/pi5-container/integration/`.

## 5. Raspberry Pi 5 package (`deploy/pi5/`, see its `README.md`)

- Services: `phantom-collector` (opens the serial ports, new timestamped folder per start, atomic `current` link),
  `phantom-dashboard` (read-only file system, no device access, restarts itself when `current` moves),
  `phantom-diskguard` timer (stops the collector cleanly when free space is low; never deletes data).
- Stable board names `/dev/phantom-tx` and `/dev/phantom-rx` from `phantom_pi.py ports` (USB port path, because
  both CP2102 adapters report serial number 0001, so keep each board in its port).
- Pinned dependencies without torch: numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3,
  threadpoolctl 3.6.0, pyserial 3.5. The phase 7 CNN baseline is optional.
- Bundle: `./deploy/pi5/bundle.sh` → `dist/phantom-pi5-<time>.tar.gz` (about 25 MB with the P7-S01 replay data).
- **Validation done:** Debian Bookworm (Python 3.11.2) and Trixie (Python 3.13.5) arm64 containers on the M1 Mac:
  `setup.sh` installs the pins, self-tests pass, `systemd-analyze verify` and `udevadm verify` pass, and the
  collector + dashboard integration above. **Not done: any run on real Pi 5 hardware**, so USB power, udev
  naming of the real boards and Pi timing are unverified.

### Bug found and fixed: Python 3.11 integrity mismatch

Python 3.12+ `sum()` of floats uses compensated summation; 3.11 does not. The accelerometer magnitude differed in
the last bit, the journal parity check reported "Decoded packet mismatch" and the P7-S01 catalog had 0 usable trials
on 3.11. `phantom_peripherals.float_sum` now gives bit-identical results on 3.11 (verified on 1.02 M samples;
13 usable / 1 excluded on both 3.11 and 3.14). Originals are in `experiments/phase8-adaptive-20261128/host-backup/`.

## 6. Performance (378 decisions over 13 recorded trials, one decision per second)

| Host | Engine median | Worst trial p95 | CPU (one core) | Memory |
|---|---|---|---|---|
| Bookworm container, Python 3.11, no torch | 20.2 ms | 37.0 ms | 2.1% | 238 MB RSS |
| Trixie container, Python 3.13, no torch | 19.2 ms | 21.1 ms | 2.0% | 228 MB RSS |
| Mac M1 Pro, Python 3.14, with CNN baseline | 25.3 ms (+ CNN 50.2 ms) | 44.5 ms | 7.6% | 427 MB peak |

Containers ran on M1 cores; a Pi 5 will be slower by an unmeasured factor (setup.sh records an on-device benchmark).
Storage: acquisition-01 used 918 MB for about 100 connected minutes (≈ 0.55 GB/hour, 13 GB/day); disconnected time adds
only small retry records.

## 7. Tests (logs in `experiments/phase8-adaptive-20261128/regression/`)

- Python 3.14 with torch: 228 tests, all pass.
- Python 3.11 without torch: 224 run, 1 skipped; 6 errors, all `No module named 'torch'` in the CNN code paths
  (`csi_cnn`, `phantom_research`, `phantom_train`), which the Pi package does not use.
- Node DOM suites: 7 of 7 pass (live8 57 assertions, guided_five 55, pair 40, studio 20, capture 16, commission 12, csi_dashboard 22).
- Browser: live disconnected view, REPLAY B02-06, SIMULATED radar 1 blind and both radars removed checked; axe audit 0 violations
  after two dashboard fixes this session (landmarks, and no "sensors agree" message when nothing can be compared).

## 8. How to run

- **Mac now:** plug both USB cables back in. The collector reconnects by itself. The dashboard is at
  http://127.0.0.1:8774/ (Live mode). To see the B02-06 case: Mode → "Replay a recorded trial" → B02-06 → Apply source.
- **Pi 5:** follow `deploy/pi5/README.md` (bundle, `setup.sh`, `phantom_pi.py ports`, `sudo ./deploy/pi5/install-services.sh`,
  then `ssh -L 8774:127.0.0.1:8774 <user>@<pi-host>.local`).

## 9. Limitations and next steps

1. First real Pi 5 run: setup benchmark, board identification, unplug/replug of each board.
2. Return the RX board to its recorded orientation before comparing live behavior with the evaluation.
3. Radar 2 lingering after exit and the radar-2-loss case on B02-06 need more data, not more rules from this session.
4. More visits (different days, people, placements) before any validation claim under the unchanged strict gate.
