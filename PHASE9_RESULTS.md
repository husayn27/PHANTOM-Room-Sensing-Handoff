# Phase 9 · Autonomous environmental intelligence

**Status: EXPLORATORY_WITHIN_SESSION. Not independently validated.**
Everything below uses the same single visit (P7-S01), one room, one participant and one sensor placement as phase 8.
Tracker timeouts, anomaly thresholds and supervisor rules were designed on these recordings, so the evaluation is
not an independent test. Tampering, missing sensors and blind radars are SIMULATED. Entry and exit references are
planned cue times, not measured crossings. Building automation is SIMULATED and controls nothing. The room layout is
illustrative and the zone estimate is not evaluated. Radar targets are not person counts; nothing here counts people.
Firmware, original recordings, phase 7 and phase 8 code, models and results were not modified, the strict gate in
`phantom_five_research.py` is unchanged, and no new physical trials were recorded. Two-person detection is still future work.

## 1. What was built

All new code runs on top of the unchanged phase 8 engine (`phantom_adaptive.py`) and needs no torch.

| File | Purpose |
|---|---|
| `phantom_temporal.py` | Five-state tracker (VACANT, ENTERING, OCCUPIED, EXITING, UNKNOWN) on top of each phase 8 decision, entry and exit events with estimated times, hash-chained event log, utilization analytics |
| `phantom_anomaly.py` | Health and tamper checks: link and stream loss, stale data, board handled, vibration, placement differs from training, CSI frozen, CSI shifted from baseline, radar disagreement |
| `phantom_supervisor.py` | Deterministic supervisor: reliability, diagnoses with impact and action, recommendations, plain-language explanation, CSI fallback (exclude CSI from the activity vote while it is severely shifted) |
| `phantom_spatial.py` | Room model: LD2410C datasheet coverage (0.75–6 m, ±60°), blind spots, coverage outside the walls, coarse range-only zone estimate. ILLUSTRATIVE |
| `phantom_automation.py` | SIMULATED lighting, HVAC and security with delays, low-reliability delay doubling, and an illustrative energy estimate |
| `phantom_calibration.py` | Guided empty-room calibration: operator confirmation, 30 s capture, blocking checks, versioned baselines, accept or discard |
| `phantom_live9.py` + `.html` | Dashboard on 127.0.0.1:8775: LIVE (read-only journal tail), REPLAY, SIMULATED failures and tampers, all sections above, acquisition history |
| `phantom_history.py` | Replays a whole collector acquisition (read-only, hash chain verified) through the phase 9 pipeline |
| `phantom_eval9.py` | Evaluation on the 13 accepted recordings and labeled simulations; writes `run-01/evaluation.json` |
| `test_phantom_live9.py`, `test_phantom_live9.cjs` | 22 unit tests on synthetic data; Node DOM test (252 assertions) on states produced by the real service |
| `deploy/pi5/phantom-intelligence.service`, `start-intelligence.sh` | Pi 5 service for the phase 9 dashboard (added beside the phase 8 dashboard) |

Outputs are in `experiments/phase9-intelligence-20261129/`.

## 2. Short answers

- **Is the room state more useful than phase 8's?** It adds what phase 8 does not have: entry and exit events with
  estimated times, ENTERING and EXITING states, sessions and utilization, and zero spurious entry or exit events on
  the steady recorded trials. It is **not more accurate per instant**: 0.888 agreement versus 0.954 for phase 8 on
  recorded data. Almost all of the gap is the tracker saying UNKNOWN (7% of instants) while it waits for phase 8 to
  hold steady after a start or a gap; when it does decide it agrees 0.955 of the time.
- **Is vacancy confirmed sooner?** **No, not by default.** In both recorded walk-outs vacancy is confirmed at 43.6 s,
  the same instant phase 8 first says VACANT and 7.6 s after the planned exit window ends. Radar 2 keeps a motionless
  return at about 2.9 m that is also present in the empty room. The optional boundary rule discounts that return
  and confirms vacancy at 42.0 s (1.6 s sooner), but it would miss a person standing still in that band, so it is off.
- **Are tampers and failures detected?** All five SIMULATED tampers were detected in 13 of 13 trials each, with no
  change to the occupancy state. Missing streams and lost links were detected in every scenario.
- **Is the automation safe?** On recorded data it never switched lights off, set back HVAC or armed security while
  the reference was occupied. **It is not safe when radar 2 is lost (SIMULATED):** 56 of 608 occupied instants had
  lights not on, because B02-06 is a person only radar 2 can see (the phase 8 coverage gap, unchanged).
- **Does it run on a Pi 5?** Not tested on real Pi hardware. In Debian arm64 containers on the M1 Mac the whole
  phase 9 layer adds about 1 ms per decision to the 22–23 ms phase 8 engine.

## 3. Evaluation (`run-01/evaluation.json`, 101 s, 13 recordings)

Instants every 0.4 s, scored against an instant reference (static labels, declared people counts, planned entry/exit
cues; guard intervals at trial edges and between cue windows are not scored). ENTERING, OCCUPIED and EXITING count as
OCCUPIED. Phase 8 scored 4 s windows, so these numbers are not comparable with phase 8's tables.

| Scenario | Tracker agreement | When decided | Tracker UNKNOWN | Phase 8 agreement | Spurious events (steady trials) |
|---|---|---|---|---|---|
| Recorded | 0.888 | 0.955 | 7.0% | 0.954 | 0 |
| Recorded, boundary rule on | 0.897 | 0.964 | 7.0% | 0.954 | 0 |
| SIMULATED 50% CSI packets dropped | 0.847 | 0.953 | 11.1% | 0.921 | 0 |
| SIMULATED CSI missing | 0.840 | 0.952 | 11.8% | 0.912 | 0 |
| SIMULATED radar 1 blind | 0.882 | 0.941 | 6.2% | 0.939 | 0 |
| SIMULATED radar 1 missing | 0.887 | 0.954 | 7.0% | 0.949 | 0 |
| SIMULATED radar 2 blind | 0.824 | 0.884 | 6.8% | 0.881 | 0 |
| SIMULATED radar 2 missing | 0.850 | 0.910 | 6.6% | 0.907 | 0 |
| SIMULATED both radars missing | 0.787 | 0.838 | 6.2% | 0.834 | **13** (CSI-only flapping) |

On recorded data the health checks raised no condition at all (no false alarms). The supervisor was NOMINAL for
971 of 1,062 decisions; the FAULT and DEGRADED instants are the first 2–3 s of each trial, before a full window exists.

### Entry and exit timing (recorded; planned entry cue 9–13 s, exit cue 29–36 s; demo automation delays)

| Trial | Entry onset | Entry confirmed | Exit (estimated) | Vacancy confirmed | Phase 8 first VACANT | Lights off (SIMULATED) |
|---|---|---|---|---|---|---|
| B02-05 | 9.2 s | 9.6 s | 33.6 s | 43.6 s | 43.6 s | 48.8 s |
| B03-05 | 11.6 s | 12.0 s | 34.0 s | 43.6 s | 43.6 s | 48.8 s |
| B02-05, boundary rule | 9.2 s | 9.6 s | 33.6 s | 42.0 s | 43.6 s | 47.2 s |
| B03-05, boundary rule | 11.6 s | 12.0 s | 34.0 s | 42.0 s | 43.6 s | 47.2 s |

The exit time is a lookback estimate (when the radars started releasing), reported with the confirmation latency.

### SIMULATED tampers (started 8 s into each of the 13 trials)

| Tamper | Detected | Detection time (median / max) | Escalated to critical | Occupancy changed |
|---|---|---|---|---|
| Board knocked and left turned 10° (jolt) | 13/13 | 0.4 / 0.4 s | yes, 0.4 s | 0 instants |
| CSI frozen (repeated packets) | 13/13 | 0.8 / 0.8 s | no (warning) | 0 |
| Vibration on the RX board | 13/13 | 1.6 / 2.0 s | no (warning) | 0 |
| Slow tilt away from the training placement | 13/13 | 9.2 / 10.4 s | no (warning) | 0 |
| CSI shifted from the baseline | 13/13 | 9.6 / 11.2 s | yes, 9.6 / 11.2 s | 0 |

These are software modifications of copies of real samples, not physical tampering.

### Calibration

The calibration checks passed on the 3 empty-room recordings and failed on all 10 recordings with a person
(radar motion or a sustained target), so a capture with someone in the room is refused. The training baseline
`cal-0000` (sha256 `1f7043fc…`) has one radar 2 boundary band, 2.84–3.12 m. Calibration updates health references and
the boundary band only; it does not retrain or revalidate the occupancy models.

## 4. Bug found and fixed during evaluation

On B01-01 (empty room) the tracker reported a spurious EXIT. Phase 8 briefly said OCCUPIED from 3.2 to 4.0 s because
of radar 2's motionless 2.94 m return (the same boundary-band return as above); the tracker started OCCUPIED from that
and then exited. The tracker now leaves UNKNOWN only after the phase 8 decision has held one value for 2 s (or 10 s
after the first decision), at the start and after every data gap. Spurious events on steady recorded trials went
from 1 to 0, at the cost of the UNKNOWN share above.

## 5. Acquisition history (real, unlabeled; `run-01/history/`)

`phantom_history.py` read the whole collector acquisition `acquisition-01` (5.85 h, 19:27 to 01:18; 3.0 M journal
entries; hash chains verified; read-only while the collector kept writing) through the phase 9 pipeline in 489 s.
Outside the guided trials there is no ground truth, so states, sessions and utilization are system estimates.

- **Links (from the journals):** both boards were disconnected from about 21:07 to 23:50 (gaps of 9,719 s and 9,759 s),
  reconnected once, and disconnected again at 00:00:49 (TX) and 00:02:49 (RX). They were still disconnected at the end of the read.
- **Orientation (from the accelerometer):** when the RX board was plugged back in at about 23:51 it turned by 116°,
  and it ended 108° from the training placement. Live decisions after that are outside the training conditions.
- **System estimates:** 27 entries, 26 exits, 28 sessions (median 49 s), utilization 0.35 of known time, 67.5% of
  the acquisition UNKNOWN (mostly the disconnected hours).
- **Guided trials inside the acquisition (B02, B03):** tracker and phase 8 agreed with the reference in the same
  instants: 1.00 on the static and environment trials, 0.793 on both entry/exit trials.

## 6. Real hardware status

Both USB boards are unplugged now: TX since 00:00:49 and RX since 00:02:49 (2026-11-29). The collector (PID 23982)
keeps retrying every 5 s. The phase 9 dashboard shows NO LIVE DATA, room state UNKNOWN and supervisor FAULT; it never guesses.
The SIMULATED lights stay in their last state (ON) because the automation never switches anything off on UNKNOWN.
To resume: plug both boards back into the same USB ports; nothing needs restarting. Because the RX board is now about
108° from the training placement, run a calibration, and treat occupancy decisions as unvalidated until the boards
are back in the training placement or the models are retrained there.

## 7. Raspberry Pi 5 package (`deploy/pi5/`)

Added beside the unchanged phase 8 dashboard service:

- `phantom-intelligence.service` and `start-intelligence.sh`: the phase 9 dashboard on 127.0.0.1:8775. Read-only file
  system except `PHANTOM_DATA_DIR/intelligence` (event log, calibration baselines, room layout), no device nodes,
  restarts itself when the collector moves `current`.
- `install-services.sh` installs and enables it and creates its folder; `setup.sh` also runs `test_phantom_live9` and
  writes a phase 9 benchmark; `bundle.sh` includes the phase 9 run folder and this file; `phantom.env.example` gains
  `PHANTOM_INTELLIGENCE_PORT`, `PHANTOM_PHASE9_RUN` and `PHANTOM_HISTORY` (all optional, defaults built in).

**Validation in Debian arm64 containers on the M1 Mac, not on a Pi** (`experiments/phase9-intelligence-20261129/pi5-container/`):

- Bookworm (Python 3.11.2, systemd 252) and Trixie (Python 3.13.5): `setup.sh` installs the pins, the 58 self-tests
  pass (1 skipped on Bookworm), both benchmarks are written, and `systemd-analyze verify` passes for the collector,
  phase 8 dashboard and `phantom-intelligence.service` (the disk guard units need a real install to be verified).
- **Emulated boards (Bookworm), same method as phase 8:** pseudo-terminals replay real acquisition-01 serial bytes
  around B02-06 into the real collector, with both dashboards running from the bundle and the phase 9 state sampled
  once a second (`integration/monitor.jsonl`). Times are seconds since the emulator started; the boards are plugged in
  at 8 s and the B02-06 trial covers 33–63 s.
  - 14 s phase 8 mode FULL, 15 s tracker OCCUPIED; the start-up health conditions had all cleared by 20 s.
  - **35–43 s: the tracker showed EXITING for about 8 s while the person was still in the room** (start of B02-06,
    person in radar 1's blind spot), then logged EXIT_CANCELLED because radar 2 kept detecting them. No exit was
    declared and the SIMULATED lights stayed on, but the displayed state was wrong for 8 s. The per-trial evaluation
    cannot show this because each trial starts fresh; it appears in continuous data when radar 1 releases a person who
    then stays in its blind spot. It is not fixed here, to avoid tuning again on the same recordings. A candidate fix
    is to not enter EXITING while another radar still holds the person.
  - 75 s, radar 1 unplugged: link alarm and supervisor ATTENTION at 76 s, mode DEGRADED at 77 s. At 89 s phase 8 said
    VACANT and at 90 s the tracker declared an EXIT, both with radar 1 still unplugged and after the labeled trial had
    ended, so there is no ground truth for it. Replugged at 90 s: FULL at 97 s, NOMINAL at 99 s.
  - 129 s, both unplugged: link alarms and phase 8 mode CSI_ONLY at 130 s, then room state UNKNOWN and supervisor
    FAULT at 131 s. The SIMULATED lights stay ON while the state is UNKNOWN, by design.
  - Collector stopped and started again: the phase 9 dashboard exited by itself 4 s after `current` moved (systemd's
    `Restart=` would start it again; the container has no systemd, so the harness reran `start-intelligence.sh`), and
    it came back on the new acquisition with the 34 persisted events and the history loaded. The sealed
    acquisition passed `phantom_pair.py inspect`.
  - Event log: 34 entries (20 health alarms raised, 11 cleared, TRACKING_STARTED, EXIT_CANCELLED, EXIT), hash chain
    verified on reload. The in-container check stopped on a Python 3.11 f-string syntax error in the harness itself;
    it was rerun on the copied file with Python 3.11 on the Mac, and the harness is fixed.
  - The phase 9 dashboard process averaged 8.9% CPU (peak 11.8%) on the Mac's cores and 242 MB RSS, with a phase 9
    layer median of 0.68 ms, while the collector and the phase 8 dashboard ran beside it.

## 8. Performance (945 decisions every 0.4 s of data over 13 recorded trials)

| Host | Phase 8 engine median | Phase 9 layer median | Worst trial p95, whole step | Memory |
|---|---|---|---|---|
| Mac M1 Pro, Python 3.14 | 23.5 ms | 0.75 ms | 29.9 ms | 288 MB peak RSS |
| Bookworm arm64 container, Python 3.11, no torch | 23.1 ms | 0.93 ms | 43.2 ms | 238 MB RSS |
| Trixie arm64 container, Python 3.13, no torch | 21.8 ms | 0.96 ms | 35.9 ms | 228 MB RSS |

The live cadence is one decision per 0.4 s, so the budget is 400 ms. The two containers ran at the same time on M1
cores; a Pi 5 will be slower by an unmeasured factor (`setup.sh` records an on-device benchmark).

## 9. Tests (logs in `experiments/phase9-intelligence-20261129/regression/`)

- Python 3.14 with torch: 250 tests, all pass.
- Python 3.11 without torch: 246 run, 1 skipped; 6 errors, all `No module named 'torch'` in the existing CNN code
  paths (`csi_cnn`, `phantom_research`, `phantom_train`), the same as in phase 8. All phase 9 tests pass on 3.11.
- Node DOM suites: 8 of 8 pass (live9 252 assertions, live8 57, guided_five 55, pair 40, csi_dashboard 22, studio 20,
  capture 16, commission 12). The live9 DOM test was checked by mutation: removing a SIMULATED label, showing the
  partial-exit warning unconditionally, enabling Accept outside REVIEW or changing the disconnected message each fail it.
- After the accessibility fix in `phantom_live9.html`, the phase 9 unit and DOM tests were rerun and pass on 3.14 and 3.11.

## 10. Dashboard checks in a browser (`experiments/phase9-intelligence-20261129/screenshots/`)

Headless Chrome on 127.0.0.1:8775 against the real services and recordings:

- LIVE with both boards unplugged (`live-disconnected-*`): NO LIVE DATA for each board, UNKNOWN, supervisor FAULT,
  nine active health conditions, and the acquisition history section.
- REPLAY of B02-05 (`replay-b02-05-*`): OCCUPIED at 19.8 s with the estimated zone on the room view, then VACANT
  with the ENTRY (9.2 s, confirmed 0.4 s later) and EXIT (33.6 s, confirmed 10.0 s later) events and SIMULATED lights
  off at 48.8 s, the same values as the recorded scenario in `run-01/evaluation.json`.
- SIMULATED jolt on B02-02 (`tamper-jolt-*`): SIMULATED banner, a critical and a warning condition both tagged
  SIMULATED, supervisor ATTENTION with reliability LOW, occupancy still OCCUPIED.
- Calibration on replays (`calibration-*`): REVIEW with all 11 checks passing on B02-01 (empty), FAILED on three
  blocking checks on B02-02 (person present). Both were discarded; only `cal-0000` is active.
- Accessibility (axe 4.12.1, `a11y-*.json`): the first audit found that the scrollable event and SIMULATED command
  tables could not be reached by keyboard; they now take focus and have a label. After the fix: 0 violations in LIVE
  and in REPLAY with a tamper. In LIVE, axe could not decide colour contrast for event cells partly hidden inside the
  scrolled list (reported as incomplete, not as a violation).

The dashboard was left in LIVE mode with no simulation running.

## 11. How to run

```
# Dashboard (LIVE tail of the running collector, with replay and the acquisition history)
python3 phantom_live9.py experiments/phase8-adaptive-20261128/run-01 \
  --recordings recordings/phase7/P7-S01 --source experiments/phase7-recovery-20261128/acquisition-01 \
  --run experiments/phase9-intelligence-20261129/run-01 --data <folder for events and baselines> \
  --history experiments/phase9-intelligence-20261129/run-01/history/acquisition-01-history.json
# then open http://127.0.0.1:8775/

# Evaluation, acquisition history, benchmark (each writes new files only)
python3 phantom_eval9.py experiments/phase8-adaptive-20261128/run-01 recordings/phase7/P7-S01 <output.json>
python3 phantom_history.py experiments/phase8-adaptive-20261128/run-01 experiments/phase7-recovery-20261128/acquisition-01 \
  --recordings recordings/phase7/P7-S01 --output <history.json> --events <pipeline-events.jsonl>
python3 phantom_live9.py experiments/phase8-adaptive-20261128/run-01 --recordings recordings/phase7/P7-S01 --benchmark <out.json>
```

## 12. Limits and next steps

- One visit, one room, one participant: thresholds and timeouts need a second session recorded on another day to be tested.
- Entry and exit times are estimates against planned cues. Measured crossings (for example a door contact) are needed
  to state timing accuracy.
- Losing radar 2 still loses the person in B02-06; a third viewpoint or a different placement is the fix, not software.
- In continuous data the tracker can show EXITING for several seconds when radar 1 releases a person who stays in its
  blind spot while radar 2 still sees them (8 s in the emulated-board run, cancelled with no exit). The candidate fix in
  section 7 needs testing on a recording other than those it would be tuned on.
- The zone estimate uses range only and an illustrative layout; it needs a measured layout and position ground truth.
- Real Pi 5 validation (USB power, udev names, timing) and two-person scenarios remain to be done.
