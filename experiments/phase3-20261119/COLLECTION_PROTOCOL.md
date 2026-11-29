# Phase 3 prospective physical validation

This is a plan, not evidence of collection, labels, or authorization to move/reset/flash
hardware. Phase 2's startup/identity/safety requirements remain mandatory. In particular:
RX1 yellow label `e0:8c:fe:e6:79:d0`; channel 11; fixed scale `manu_scale=true, shift=0`;
TX source `1a:00:00:00:00:00` is not receiver identity. Never assume the serial port.
Port 8766 is reserved for a future approved real restart. The replay server uses 8767.

## Partition amendment, before collecting more data

**S04 is now dedicated confidence calibration, not development.** This supersedes the
Phase 2 S04-training proposal, not any saved dataset/split. Add DEV03 for the third
development session. No saved split or label has been changed.

| Partition | Sessions | Minimum core plan |
|---|---|---|
| Development | S01, S03, DEV03 | 5 EMPTY, 5 STANDING, 5 WALKING per session |
| Calibration only | S04 | 5 of each, preferably more independent repeats |
| Untouched final assessment | S05, S06 | 5 of each per session, 10/class combined |

S01 currently has one standing capture. Resume its existing 14 remaining scheduled
captures only after a new guided 30 s empty reference. Resuming S01 after a break does
not create an independent session. Its R001 used a 10 s reference; do not rewrite it
or silently apply a 30 s-only comparison to that capture. The fixed-scale dataset
still has no `split.json`. Create its separate immutable split before training/final
collection under the Phase 2 documented procedure, never altering the original cohort.

Phase 3 evaluator excludes S04/S05/S06 from research. Legacy `presence_ml train` and
`presence_compare` commands retain their historical split semantics; **do not use them
unmodified after S04 is populated**, because the old split reserves only S05/S06.
An explicit calibration-aware training entry point is required before fitting a
deployable final model. The Phase 3 pre-exposure gate rejects a model trained on S04.

Choose features/architecture/policy on development sessions only. Use the held-out S04
to fit temperature and select an abstention threshold, not to pick architecture.
One calibration session is insufficient to establish calibration generalization.
The utilities are not wired into live deployment. Freeze checkpoint, source/config,
protocol, preprocessing and policy hashes before any final test extraction.
`presence_evaluate.py --mode freeze` creates that manifest; `--mode final` requires
it and explicit `--allow-test-exposure`. This version's final path is raw-model only,
not a calibrated deployment test. Repeated test exposure must be disclosed; a new
model after seeing S05/S06 requires new prospectively reserved test sessions.

## Priority 1: reconnect without corrupting evidence

1. Obtain approval for physical reconnection/startup. Keep approved firmware and
   geometry unchanged. Log actual board IDs, firmware evidence, channel, distances,
   heights, orientations, participant, room state, doors, power/cable/hub and time.
2. Enumerate ports without opening them. Passively verify RX boot identity plus CSI
   header in the no-reset collector. A running device might not repeat the banner.
   If absent, stop and request approval for physical startup, never reset automatically.
3. If mounting/room conditions changed, use a new session, not a false “same setup”
   resume. Disconnects terminate raw recordings. Preserve partial data and invalid
   captures; start a new raw directory on recovery.
4. Record guided 30 s empty reference after the displayed prep period, operator out.
   Quality acceptance means stability, not proof the room was empty. Never adapt a
   reference while someone is present, or replace it because a prediction disagrees.

## Priority 2: empty versus stationary person

Follow the block-randomized stored class schedule. Use explicit EMPTY controls both
before and after standing trials, not unlabeled waiting/prep. Preserve 2 s guards.
Cover S1 midpoint, S2 near TX, S3 near RX, S4/S5 off-link, toward/away/side orientations.
Keep natural breathing/arms relaxed; do not invent “perfectly motionless” ground truth.
Record departure and return to baseline against the **same** old reference before
deliberately collecting another reference, otherwise recalibration hides the offset.

Add development-only REP01/REP02 standing repeatability sessions: per_class=10,
standing position overridden to S1, obey the scheduled orientation, interleave real
EMPTY/WALKING controls. Ten attempts/session gives 3 or 4 of each scheduled
orientation, not five. Across both, at least six/orientation. Use REP03/REP04 for
near-endpoint repeats if needed. Do not infer occupancy from CSI amplitude.

Log still/natural-sway conditions prospectively in a separate supplementary protocol
if needed; they are not currently separate guided labels. Keep R002's original EMPTY
label unless independently documented evidence warrants an auditable correction.
Do not use the old R001 adjacent/prep-overlapping interval as verified EMPTY.

## Priority 3: walking, short motion and transition latency

Steady-state captures use W1/W2/W3 routes and the displayed guards. Separately record
operator-timestamped EMPTY→entry→settled standing, standing→walking, walking→exit→EMPTY.
Timestamp uncertainty must be recorded. Include 0.5, 1, 2, 4 and 8 s movement bouts
with at least 10 separately initiated attempts each across development sessions.
At 5 Hz, 0.5 s contains only about 2–3 samples; full-window decisions will miss some
short events. These durations are experimental targets, not promised resolution.

Report time to first correct decision, sustained correct decision, UNKNOWN fraction,
missed events and false alarm duration per recording. Do not drop failed/missing
events from latency summaries. Separate acquisition window/update/hysteresis delay
from CPU compute time. No current recordings supply reliable transition truth.

## Priority 4: environment and baseline drift controls

First obtain labeled prolonged EMPTY controls, 10–20 min per session, at several
reference ages. Then prospectively isolate door changes, fan/HVAC, furniture/object
movement, off-link people and cable/power conditions, one factor per separate
recording/session. Each change needs operator approval and explicit notes.
Repeat matched stationary-person trials under the same conditions.

Report observed RSSI, common shift, shape shift/variability, per-carrier median/MAD
normalization, packet/clock/channel quality and reference age. These are not calibrated
SNR or a diagnosis of AGC, multipath, temperature, posture, hardware or human cause.
Review age/shift warnings manually. Do not loosen gates or auto-recalibrate to pass.

## Priority 5: two receivers and zero/one/multiple people

No second receiver is installed/validated by Phase 3. Proposed geometry: two separated,
non-collinear links covering the same monitored region, fixed antenna orientations
and measured positions/heights, with a safe marked walking area. Hardware acquisition,
placement and configuration require separate approval.

Use a common host monotonic clock or externally validated synchronization anchors.
Do not merge independent device clocks or different hosts' wall times as though
they were identical. Record at least three past anchors per RX, residual/jitter bounds,
counter wraps, resets and receiver identity. Experimental affine fit bounds
(.999–1.001 slope, ≤100 ms residual) and ±150 ms nearest-grid matching are plumbing
choices to validate, not demonstrated synchronization accuracy.
Each receiver needs its own approved empty reference in that same time domain before
the inference window. Missing receivers produce explicit masks/UNKNOWN, not zero CSI.
Reinitialization after reset must be explicit; no clock/ref adaptation while occupied.

After three-class validation, collect TP01..TP03 development sessions with zero,
one and two people, 9 repeats/class/session as a minimum pilot. For two people:
BOTH_STANDING, ONE_WALKING, BOTH_WALKING, three independently initiated repeats of
each scenario/session, multiple geometries, both identities and swapped roles.
Include each participant alone at the same marks/path and zero-person controls.
Reserve new TP calibration and test sessions before tuning, never repurpose S05/S06.
Add person-2 entry/exit while person-1 remains, with explicit transition annotations.

The experimental head maps labels to ZERO/ONE/MULTIPLE; amplitude alone never maps
to count. “Multiple” observations of two people cannot validate three or more.
All operational count predictions remain disabled/UNKNOWN even after a research fit.
Report count confusion, false-zero-while-occupied, presence/activity separately,
scenario/participant/geometry strata and uncertainty.

## Decision gates and uncertainty

The frozen pilot gate is ≥2 independent test sessions, ≥10 recordings/class combined,
observed EMPTY FPR ≤5%, standing and walking recall ≥90%, no promotion without approval.
UNKNOWN is a miss/abstention, never silently discarded. Report both window diagnostics
and whole-recording strict-majority metrics, bootstrapping recordings, not windows.
Report session strata. Shared references and within-session dependence remain.

Zero false positives in only 10 independent EMPTY recordings still has a one-sided
95% binomial upper bound of about 26%, not 5%. Roughly 59 independent zero-error trials
would be needed to put that bound below 5%, and session dependence weakens even this
calculation. The pilot observed-rate gate is not an accuracy certification.
The present result is **GO for approved data collection; NO-GO for deployment,
counting, physical delay claims or generalizable accuracy**.
