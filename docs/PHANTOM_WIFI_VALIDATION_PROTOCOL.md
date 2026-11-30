# PHANTOM minimal physical validation protocol (cycle 3, Phase 17)

Status: PREPARED, NOT RUN. For explicit participant sessions only — nothing here
may start unattended. Supersedes nothing: the 2.5 h `experiments/wifi-research/
20261130-crossroom-01/TRIAL_PLAN.md` remains the full cross-room protocol; this
is a shorter, hypothesis-targeted set designed so each experiment is independent
and skippable. Total participant time ~2 h if all eight run; the top three (~45
min) unlock the most research value.

## Fixed setup (all experiments)

- Deployed two-node hardware, adopted 20 Hz compact-b64 cohorts, fixed placement;
  photograph node positions and record distances before the first experiment.
- One participant, bedroom. Labels come from a participant-kept timestamped log,
  photo-synced to the host clock at start and end; trial boundaries are recorded
  as host_ns from the acquisition journal. Radar streams are recorded alongside
  but are never used as occupancy ground truth (weak cross-check only).
- Live annotation (Studio truth bar, keys E/S/W/O/V) may supplement the written
  log but the written log is authoritative.
- Recording split: designate session A (adaptation) and session B (evaluation),
  ideally different days. Models may be tuned on A only; B is touched once.

## Experiments

### E1. Empty vs stationary bedroom occupancy (~25 min) — tests H1, enables E3

- Empty room, door closed, 10 min x2 (start and end of session).
- Seated still (chair) 5 min; standing still (fixed mark) 5 min; lying still in
  bed 10 min (report LYING separately, never folded into STATIONARY silently).
- Output: labeled EMPTY/STATIONARY/LYING windows at native 20 Hz.
- Unlocks: labeled bedroom CSI accuracy (currently NOT_MEASURED), the H1
  corr-only hypothesis at 20 Hz, per-room adaptation evaluation (session A vs B).

### E2. Native 20 Hz vs decimated 5 Hz (0 extra minutes) — tests H3

- Analysis-only: reuse E1/E4 recordings; compare native 20 Hz features vs
  at-training-rate decimation on identical windows (latency, sub-second
  variance utility, transient onset timing). No separate trials.

### E3. Correlation-only RF validation (0 extra minutes) — tests H1

- Analysis-only on E1 labels: corr_only_rf and the best corr+group combination
  from the cycle-3 corr study, trained on original-room + session-A bedroom
  windows, evaluated once on session B, run-03 adoption rule. Predeclare the
  variant set before touching session B.

### E4. Entry/exit latency (~15 min) — tests temporal hypotheses (H3-related)

- 5 x (enter, stand still 20 s, exit, stay out 60 s) with planned cues noted in
  the log at the moment of crossing (participant taps the log, not the door
  frame). Measure detection latency vs planned cue for the deployed tracker and
  the cycle-3 multi-timescale candidates; report the false-transition rate in
  the 60 s empty gaps.
- Requirements from temporal-01 (the coexistence finding): >= 5 ENTRY_EXIT
  trials per block across >= 2 sessions (session A tuning, session B scored
  once); crossing timestamps operator-marked at the crossing moment (a door
  contact sensor is better if available); run at native 20 Hz so sub-second
  windows are scoreable; deliberately include a post-activity empty block
  (walk for 2 min, leave, record 5 min empty) so the drifted-EMPTY condition
  that broke every fast path is scored, not assumed.

### E5. Movement outside radar coverage (~10 min) — tests Wi-Fi complementary value

- Map the mmWave FOV first (slow walk at 1 m grid marks, note where radar
  moving-energy drops). Then 3 x 1 min slow walking in each radar-blind zone
  (behind furniture, FOV edge), labels from the log. Analysis: does CSI motion
  evidence persist where radar reports nothing? Report as coverage complement,
  not accuracy (no truth beyond the log).

### E6. Cross-room generalization (~20 min, optional if TRIAL_PLAN runs instead)

- Repeat E1's empty + seated-still blocks in a second room (any other room,
  same hardware, 10 min empty + 5 min still). Output: second-room labeled
  windows for transfer evaluation with per-room calibration (adapt-01 hooks).
- If the full 2.5 h TRIAL_PLAN is run instead, E6 is redundant — skip it.

### E7. Phase-based periodic-motion feasibility (~20 min) — tests H4

- Requires the participant and an independent reference; the pipeline output is
  validated against the reference, never the other way around.
- Reference: paced breathing from a silent visual metronome (phone screen,
  vibration cue) at 0.20, 0.30, 0.45 Hz, 3 min each, seated still at a fixed
  mark; plus 3 min spontaneous breathing logged with a manual breath count.
- Controls: 3 min breath-hold with micro-movements; 3 min absent (empty room).
- Analysis: candidate-component detection rate and frequency RMSE vs the paced
  reference; false-detection rate on controls. Reported as periodic-motion
  feasibility; any health-adjacent interpretation is out of scope.

### E8. Single-link crossing detection (~10 min) — tests H5

- 10 crossings of the TX-RX line at the marked midpoint, alternating directions,
  ~15 s apart, crossing timestamps in the log; plus 5 min of off-line movement
  (walking paths that do NOT cross the link line) as controls.
- Analysis: per-crossing detection rate and control false-alarm rate for the
  cycle-3 crossing detector; decides whether single-link spatial events are a
  real capability (docs/PHANTOM_WIFI_SPATIAL.md).

## Data budget and storage

- E1-E8 add ~1.5 h of acquisition (~1 GB at the observed ~700 MB/h). Keep the
  monitor's 6 GiB per-acquisition budget; start a fresh acquisition tag per
  session (e.g., `validation-a`, `validation-b`).
- Labeled windows needed per class: >= 2 blocks of >= 5 min (mirrors the
  original-room cohort granularity); transitions: >= 5 events (E4), >= 10 (E8).
