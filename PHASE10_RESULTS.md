# Phase 10 · Stabilized spatial estimate

**Status: EXPLORATORY_WITHIN_SESSION. Not independently validated.**
The problem: while a person stood still, the phase 9 room view kept moving the estimated zone. This phase measures
why, and adds a stabilized estimate shown beside the unchanged phase 9 one. All parameters were designed on the same
single visit (P7-S01: one room, one participant, one placement) and the two later live acquisitions they are tested
on, so nothing here is a held-out test. There is no position ground truth: stability and lag are measured,
localization accuracy is not. The layout is ILLUSTRATIVE and the radars give range only (no angle). The relocation
test is SIMULATED by splicing recordings. Radar targets are not person counts; nothing here counts people.
Firmware, original recordings, phase 7 and phase 8 code, models and results were not modified, the strict gate in
`phantom_five_research.py` is unchanged, and no new physical trials were recorded.

## 1. Short answers

- **Was the instability real?** Yes. It is in the radar data and in how phase 9 used it, not in the drawing.
  On the three recorded still trials the phase 9 zone changed 52 times in 71 s (43.8 per minute) while the person
  stood still.
- **Why?** Three causes, measured in section 2: phase 9 drew a ring at the LD2410C "detection distance", which is
  smoothed inside the radar and slides through empty ranges when the target switches; the stationary-target range
  itself hops between the person and other reflectors (one hop held 4.5 s); and the zone was recomputed from scratch
  every 0.4 s, so every ring crossing a zone line flipped the label.
- **Is the stabilized estimate steadier?** On the same still trials: 0 zone changes (from 52). Filtered range
  spread fell from 0.09–0.77 m to 0.03–0.09 m, and the estimated position wandered 0.04–0.11 m (RMS) instead of
  0.25–0.75 m. In live data (unlabeled) zone changes while the system judged the person still fell from 25–31 to
  0.5–1.5 per minute.
- **What does it cost?** Uncertainty is shown instead of hidden: the 80% credible region is 1.2–1.7 m², about twice
  the 0.6–0.7 m² that phase 9 marked. In two of the three still trials the label was "between North-centre and South-centre" for
  the whole trial, where phase 9 named one zone about half the time. When a still person drifts slowly the
  stabilized label lags (B02-06). After a sudden SIMULATED relocation with no walking cue, the filtered range took
  up to 4.4 s to follow, against 0.8 s for phase 9.
- **Does walking stay responsive?** The filtered range follows a walking person with a 0.2 s lag, against 1.0–1.2 s
  for phase 9, and a median gap of 0.07–0.17 m from the reference (0.50–0.73 m for phase 9). The reference is derived
  from the moving-target range, which the filter also uses while walking, so this comparison favours the filter. Two
  walking trials have worse tails (90th percentile 1.6 and 2.6 m) from a far reflection at turnarounds.
- **Live stationary test?** Not done. Both boards were unplugged at 10:58 (2026-11-29), and acquisition-03 holds
  only 14 minutes of radar data. Section 8 gives a short test to run with the parameters frozen.

## 2. Investigation (`experiments/phase10-spatial-20261129/investigation/`)

The LD2410C reports, about 10 times a second, a moving-target range and energy, a stationary-target range and
energy, a target state, and a "detection distance". Phase 9 placed a 0.75 m-wide ring at the 1 s mean of the
detection distance of each engaged radar and took the cells inside both rings (or either ring, when they did not
meet). Findings on the four recorded still trials and the live acquisitions 02 and 03:

1. **The detection distance is a smoothed output, not a measurement.** When the stationary target jumps to another
   reflector, the detection distance ramps there and back over 2–3 s and passes through ranges where nothing is
   (B03-02 radar 2: it stayed a gate or more from the person's range for 4.8 s; dashed line in the radar 2 chart of
   the dashboard capture). `frames_outliers.txt`, `raw-*.png`.
2. **Competing reflections.** The stationary-target range hops between the person and other reflectors: 25 hops of
   0.75 m or more in B02-02 radar 1, 18 and 16 in B03-02 (radar 1 and 2), none in B01-02. In B03-02 radar 2 a
   reflector at about 3.75 m held the stationary target for 4.5 s (`held_runs.txt`).
3. **Gate-multiple readings are suspect.** Readings exactly on a 0.75 m gate boundary were outliers (more than 0.6 m
   from the median) 27% of the time, against 5% for other readings (39 of 144 against 121 of 2,331;
   `gate_multiples.txt`).
4. **Walking flips the channels.** In all three walking trials the stationary-target range sat on a far static
   reflector (median 4.0–4.5 m at energy 100) while the moving-target range followed the person (1.5–2.2 m)
   (`explore_ranges.txt`).
5. **Live data adds near-field returns and empty frames.** In acquisitions 02 and 03, 2–8% of frames per radar had
   a stationary target closer than 0.75 m, and in acquisition-03 2–3% of frames reported no target at all.
   Nobody recorded where the person was, so longer excursions in live data cannot be told apart from real moves.
   The RX board was far from its training placement at the time, so live data is outside the training conditions.
6. **No memory.** The phase 9 zone is recomputed every 0.4 s, so the label flips whenever a ring crosses a zone line,
   and switches between the intersection and the union of the rings when they stop meeting.

## 3. What was built

| File | Purpose |
|---|---|
| `phantom_spatial10.py` | Measurement cleaning, per-radar range tracker with competing hypotheses, activity modes, probability map, credible region and a zone decision with dwell and hysteresis |
| `phantom_live9.py`, `phantom_live9.html` | The phase 9 dashboard gains the stabilized estimate beside the raw one, zone-change counters, per-radar raw and filtered range charts, and phase 10 timing. The phase 9 estimate is unchanged |
| `phantom_eval10.py` | Evaluation on the 13 accepted recordings, a SIMULATED relocation splice and the live acquisitions; writes `run-01/` |
| `phantom_plot10.py` | Range plots (raw and filtered), zone-change bars, side-by-side heatmaps |
| `test_phantom_spatial10.py` | 16 unit tests: measurement cleaning, held reflections, walking ramps, jumps, persistence, scene, counters, dashboard integration, relocation, real run |
| `test_phantom_live9.cjs`, `test_phantom_live9.py` | DOM assertions for the new panels (275 in total); the benchmark test checks phase 10 timing |
| `deploy/pi5/` | `setup.sh` runs the new tests; `bundle.sh` ships them and this file; README section added. No new service, port or setting |

### How the stabilized estimate works

1. **Clean each frame.** Use the stationary and moving ranges only when the radar flags that target and its energy
   is at least 15. Readings on a gate boundary, near-field readings (under 0.75 m) and returns inside a calibrated
   empty-room band get less weight and a wider spread. The detection distance is not used.
2. **Track a range per radar.** Keep one confirmed range plus up to three competing candidates. A reading far from
   the track starts a candidate; the candidate takes over only after it has led for a mode-dependent time while the
   track lost support. While both are supported, the radar's output is a two-part mixture, drawn as two arcs or a
   broader region, never a jump.
3. **Choose how fast to react from activity.** Modes come from the phase 8 label, the phase 9 tracker state and a
   1 s motion cue:

   | Mode | Range drift | Range switch needs | Zone change needs | Preferred channel |
   |---|---|---|---|---|
   | STILL | 0.1 m/s | 6 s | 3 s | stationary target |
   | SETTLING | 0.6 m/s | 1.5 s | 1.5 s | both |
   | MOVING | 1.5 m/s | 0.6 s | 0.6 s | moving target |

   STILL holds a range for 6 s because the longest competing reflection in a still trial lasted 4.5 s, while a
   real move needs walking, which leaves STILL within about a second.
4. **Map and decide.** Each decision builds a probability map over the room from both radars' range distributions
   and an 80% credible region. Only the zone label needs sustained evidence; it can be one zone, "between" two
   zones, "uncertain: broad region", or outside the walls.

The frozen parameter set is `phantom_spatial10.config()`, sha256 of its sorted JSON `8d1b859d…26ee6`, the same
value recorded in `run-01/evaluation.json`.

## 4. Evaluation (`experiments/phase10-spatial-20261129/run-01/`)

Decisions every 0.4 s, the live cadence. Each trial is scored from 4 s after its start to 2 s before its end. A zone
change is two consecutive decisions with different labels; a decision without a label is a gap, not a change.
"Raw" is the phase 9 estimate; "stable" is the label shown after dwell.

### Still trials (person instructed to stand still)

| Trial | Zone changes per min, raw → stable | Distinct labels | Most common label (share) | Position wander RMS | 80% region |
|---|---|---|---|---|---|
| B01-02 | 42.5 → 0.0 | 3 → 1 | South-centre (62%) → between North- and South-centre (100%) | 0.25 → 0.04 m | 0.64 → 1.68 m² |
| B02-02 | 47.5 → 0.0 | 5 → 1 | South-centre (48%) → between North- and South-centre (100%) | 0.33 → 0.07 m | 0.68 → 1.20 m² |
| B03-02 | 41.4 → 0.0 | 4 → 1 | South-centre (46%) → South-centre (97%, 3% no label) | 0.75 → 0.11 m | 0.60 → 1.28 m² |
| Pooled | 43.8 → 0.0 (52 → 0 in 71 s) | | | | |

Range per radar while still (standard deviation over the trial; jumps are consecutive decisions more than half a
gate apart; hops are raw stationary-target frames a gate or more apart):

| Trial, radar | Phase 9 range std | Filtered std | Phase 9 jumps | Filtered jumps | Raw hops |
|---|---|---|---|---|---|
| B01-02 radar 1 | 0.091 m | 0.039 m | 0 | 0 | 0 |
| B01-02 radar 2 | 0.177 m | 0.027 m | 0 | 0 | 0 |
| B02-02 radar 1 | 0.241 m | 0.063 m | 0 | 0 | 25 |
| B02-02 radar 2 | 0.173 m | 0.025 m | 2 | 0 | 0 |
| B03-02 radar 1 | 0.154 m | 0.088 m | 0 | 0 | 18 |
| B03-02 radar 2 | 0.770 m | 0.046 m | 7 | 0 | 16 |

The range tracker reported TRACKING on every still decision except B03-02 radar 2, which was AMBIGUOUS 22% of the
time: that is the held 3.75 m reflection, drawn as a second arc instead of being followed.

Other trials with a person not moving:

- **B03-06 (environment):** both 0 changes; the 80% region grew from 0.56 to 2.12 m².
- **B02-06 (environment, person in radar 1's blind spot):** raw 15.0 → stable 2.5 changes per minute; the stable
  label was "uncertain: broad region" 87% of the time, because only radar 2 sees the person. Here the stabilized
  position wandered more than the raw one (0.22 against 0.10 m RMS): the label is steadier, the position is not.
- **Empty trials (B01-01, B02-01, B03-01):** no estimate from either, as before.

### Walking trials (all decisions in MOVING mode)

| Trial | Zone changes per min, raw → stable | Radar | Lag, phase 9 / filtered | Median gap from reference, phase 9 / filtered | 90th percentile gap, phase 9 / filtered |
|---|---|---|---|---|---|
| B01-03 | 50.0 → 26.8 | 1 | 1.2 / 0.2 s | 0.69 / 0.09 m | 0.97 / 0.98 m |
| | | 2 | 1.0 / 0.2 s | 0.73 / 0.17 m | 1.84 / **2.58** m |
| B02-03 | 67.5 → 20.0 | 1 | 1.0 / 0.2 s | 0.61 / 0.08 m | 0.80 / 0.25 m |
| | | 2 | 1.2 / 0.2 s | 0.50 / 0.07 m | 0.84 / 0.25 m |
| B03-03 | 82.5 → 27.5 | 1 | 1.2 / 0.2 s | 0.67 / 0.12 m | 1.08 / **1.63** m |
| | | 2 | 1.0 / 0.2 s | 0.50 / 0.07 m | 1.42 / 0.32 m |

The reference is the centred median (±0.5 s) of the moving-target range: not ground truth, and closely related to
what the filter uses while walking. Lag is the time shift that best aligns each series with it. Fewer zone changes
while walking is not necessarily better, because a walking person really does cross zones; there is no ground truth
for how many crossings happened. The two bold tails come from the far stationary reflection briefly winning at
turnarounds, when the moving target drops out.

### Entry and exit (planned cues: occupied 13–29 s; not measured crossings)

| Trial | Tracker onset | First raw estimate | First stable estimate | First stable zone label (not "broad") | Zone changes per min in the occupied window, raw → stable |
|---|---|---|---|---|---|
| B02-05 | 9.2 s | 9.6 s | 11.2 s | 16.4 s | 42.3 → 3.8 |
| B03-05 | 11.6 s | 12.0 s | 12.4 s | 17.2 s | 42.3 → 3.8 |

On the way out, walking was detected at 34.8 s (B02-05) and 38.0 s (B03-05) and the stable label changed at that
same decision; the raw label changed at 34.8 and 43.6 s.

### SIMULATED relocation (B01-02 spliced to B03-06 and back, 20 s each)

In this layout both positions fall in or next to North-centre, so the zone label did not change for either
estimate and zone settling time is uninformative. Range settling (within 0.25 m of the new position for 3.2 s):
phase 9 0–0.8 s; filtered 0.4–2.4 s with a 2 s walking cue supplied, 0.4–4.4 s with no walking cue (the person
"teleports" while the system still thinks they are still). A real move involves walking, which the splice does not
contain.

### Live acquisitions (real, unlabeled)

"Still" here means the system's own STILL mode, not an instruction to the person; nobody recorded what the person
was doing. The RX board was far from its training placement, so these are outside the training conditions.

| | acquisition-02 | acquisition-03 |
|---|---|---|
| Span replayed | 197 s | 1,499 s (radar data for about 14 min; 45% of decisions have no estimate) |
| Decisions STILL / SETTLING / MOVING | 351 / 108 / 24 | 1,521 / 1,971 / 245 |
| Zone changes per min while STILL, raw → stable | 25.1 → 0.5 (55 → 1) | 31.2 → 1.5 (308 → 15) |
| Zone changes per min, all decisions | 21.1 → 1.9 | 30.7 → 3.8 |
| Position wander RMS while STILL | 0.40 → 0.13 m | 0.72 → 0.45 m |
| Largest single position step while STILL | 1.24 → 0.38 m | 1.32 → **1.44 m** |
| Radar 1 range jumps while STILL, phase 9 → filtered | 13 → 3 | 45 → 26 |
| Radar 2 range jumps while STILL, phase 9 → filtered | 2 → 1 | 77 → 18 |
| Radar 1 / 2 range std while STILL, phase 9 → filtered | 0.37 → 0.15 / 0.34 → 0.20 m | 0.52 → **0.55** / 0.63 → 0.51 m |
| Range tracker AMBIGUOUS while STILL, radar 1 / 2 | 4% / 7% | 17% / 19% |

In acquisition-03 the filtered radar 1 spread did not improve, and the stabilized position made one larger step
than any raw step: when a range switch is finally accepted the stabilized estimate moves in one step. Over 10
minutes of unlabeled STILL time the person may also really have stood in several places, so spread is not a pure
noise measure here. `figures/ranges-decisions-acquisition-03.png` shows 575–650 s: 64 s of STILL with 29 raw zone
changes and none stabilized; the filtered radar 2 range drifts toward a 2.25 m reflection between 590 and 608 s
without changing the zone.

### Figures

- `run-01/figures/zone-changes.png`: zone changes per minute, raw and stable, per trial and live.
- `run-01/figures/ranges-<trial>.png`: per radar, the raw stationary, moving and detection ranges, the phase 9
  range and the filtered track with its ±2σ band, coloured by mode.
- `run-01/figures/heatmaps-side-by-side.png`: B03-02 at 12, 16.4 and 20 s, raw zone cells against the stabilized
  probability map and credible region.
- `screenshots/dashboard-room-B03-02-STATIONARY-A02-replay.png`: the dashboard's room view and range charts captured
  from the page canvases during a replay of B03-02 at 27.2 s: raw "Most likely North-centre", stabilized
  "South-centre, STILL mode"; 15 raw changes and 0 stabilized in 22 s. Browser screenshots timed out in this session,
  so the canvases were read from the page and composed with their captions.

## 5. Dashboard (`phantom_live9.py` on 127.0.0.1:8775)

The Room view now has two maps side by side:

- **Raw estimate (phase 9):** unchanged cells, now with the range ring of each engaged radar drawn in white.
- **Stabilized estimate (phase 10):** probability shading, the 80% credible region outline, the zone shown (yellow
  rectangle), each radar's filtered range arc (thicker for more weight; two arcs when ambiguous) and a cross at the
  most likely position. Coverage is dimmed so the estimate stands out.

Below them: the raw and stabilized labels, the current mode and what a change needs ("has led for 1.2 of the 3.0 s
needed to change"), each radar's tracker status in words, zone-change counters for the last minute (raw and
stable, all decisions and STILL only), and a range chart per radar for the last 30 s (stationary and moving
readings, detection distance dashed, filtered line with ±2σ band, competing candidates, gate lines). On disconnect
both estimates are cleared. The dashboard was restarted with this code in LIVE mode (PID 71263) and shows NO LIVE
DATA because the boards are unplugged.

## 6. Performance (`benchmark-mac-*.json`, 945 decisions over 13 recorded trials)

| Host | Phase 8 engine median | Phase 9 layer median | Phase 10 median | Worst trial p95, phase 10 | Worst trial p95, whole step | Memory |
|---|---|---|---|---|---|---|
| Mac M1 Pro, Python 3.14 | 23.3 ms | 0.77 ms | 0.93 ms | 1.76 ms | 40.0 ms | 273 MB peak RSS |
| Mac M1 Pro, Python 3.11, no torch | 19.1 ms | 0.72 ms | 0.76 ms | 2.42 ms | 62.4 ms | 216 MB peak RSS |

The phase 9 benchmark (`phantom_live9.py --benchmark`, also run by `setup.sh` on the Pi) now times phase 10
separately (`spatial10_median_ms`) and includes it in the whole step. Not measured on a Pi 5.

## 7. Tests (logs in `experiments/phase10-spatial-20261129/regression/`)

- Python 3.14 with torch: 266 tests, all pass.
- Python 3.11 without torch: 262 run, 1 skipped; 6 errors, all `No module named 'torch'` in the existing CNN code
  paths, the same as in phases 8 and 9. All phase 10 tests pass on 3.11.
- Node DOM suites: 8 of 8 pass (live9 275 assertions, live8 57, guided_five 55, pair 40, csi_dashboard, studio 20,
  capture 16, commission 12).
- The live9 DOM test was checked by mutation on copies of the page (`regression/mutate_live9.py`, output in
  `mutate_live9.txt`): a stabilized label without its zone, swapped raw and stable counters, the ambiguity
  explanation removed, the disconnect message not clearing the stabilized estimate, the credible outline drawn
  around non-credible cells, the filtered line missing from the range chart, and the range rings missing from the
  raw map. All 7 fail the test. The last three survived at first; assertions that count what is drawn in each
  colour were added for them.
- Python 3.11 and 3.14 replays gave different zone decisions at first, because `sum()` of floats differs between
  them; sums that feed thresholds now use `math.fsum`, and the two versions give identical decisions.

## 8. Real hardware status and the held-out stationary test

Both boards are unplugged: radar 1 since 10:58:23 and radar 2 since 10:58:58 (2026-11-29). The collector (PID
60209) keeps retrying, both dashboards show NO LIVE DATA, and nothing needs restarting when the boards return.

The test that would actually check this work, with the parameters frozen at `8d1b859d…`:

1. Plug both boards back into the same USB ports, check that both dashboards show live data, and run a calibration
   with the room empty (the RX board was far from its training placement).
2. With spoken cues and noted clock times: stand still for 60 s at spot A, walk to spot B (a different zone, ideally
   a different distance from both radars), stand still for 60 s, walk out.
3. Replay that stretch of the acquisition with `phantom_eval10.py --source ... --max-s ...` and report the same
   numbers as above without changing any parameter: zone changes per minute while still, the label at each spot,
   and how long the stabilized zone took to follow the walk from A to B.

## 9. How to run

```
# Evaluation (writes a new run folder) and figures
python3 phantom_eval10.py experiments/phase8-adaptive-20261128/run-01 --recordings recordings/phase7/P7-S01 \
  --output <new run folder> --source experiments/phase7-recovery-20261128/acquisition-02 \
  --source experiments/phase7-recovery-20261128/acquisition-03 --max-s 1500
python3 phantom_plot10.py <run folder> --deployment experiments/phase8-adaptive-20261128/run-01 \
  --recordings recordings/phase7/P7-S01 --snapshot B03-02-STATIONARY-A02:12,16.4,20 \
  --live <run folder>/decisions-acquisition-03.json --live-window 575 650

# Dashboard: same command as phase 9; the stabilized view is part of the Room view
python3 phantom_live9.py experiments/phase8-adaptive-20261128/run-01 --recordings recordings/phase7/P7-S01 \
  --source <acquisition> --run experiments/phase9-intelligence-20261129/run-01 --data <folder> --mode LIVE

# Investigation scripts (run from the repository root)
PYTHONPATH=. python3 experiments/phase10-spatial-20261129/investigation/held_runs.py
```

## 10. Limits and next steps

- Designed and evaluated on the same visit and the same two live acquisitions. The held-out stationary test in
  section 8 is the next step, then a second session on another day.
- No position ground truth. "Steadier" is shown; "more accurate" is not. Marked floor spots or a camera would be
  needed to measure localization error.
- Range only, one target per radar, two radars: when the radars disagree or one cannot see the person, the honest
  answer is a broad region, and the estimate says so.
- Slow drift while still lags by design (STILL allows 0.1 m/s and needs 6 s to switch). A person who shuffles slowly
  without the system detecting walking will be followed late.
- Walking tails: a far static reflection can briefly win at turnarounds (90th percentile gap up to 2.6 m in one
  trial). A turnaround rule would have to be tested on new recordings, not tuned on these.
- In long live data a held reflection can still win after 6 s, and the stabilized position then moves in one step
  (1.44 m once in acquisition-03).
