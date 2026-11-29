# Fixed-scale collection protocol, phase 2

This is a prospective plan, not labels or evidence that any action happened.
Do not modify completed captures, infer occupancy from CSI, or pool firmware cohorts.
Frozen test IDs S05/S06 are never used to choose features, models, or thresholds.

## Current state and split

`datasets/presence-fixed-scale/S01` contains exactly one usable capture:
R001 PERSON_STANDING, S1 midpoint, toward RX, 126/130 packets, 3 counter gaps,
2-second guards at both ends. It used a 10-second reference, not the earlier
30-second reference. The last event invalidated that reference. Four standing,
five EMPTY and five WALKING captures remain in the stored schedule.

The original auto-scale dataset has 15 usable captures in S01, no captures in S02,
and its own frozen S05/S06 split. The fixed-scale dataset currently has **no split
file**. Keep the original split untouched. Before fixed-scale training or additional
held-out collection, create the separate split once:

```bash
cd /Users/shivam/esp/phantom-hardware
python3 presence_ml.py --dataset datasets/presence-fixed-scale split --test-sessions S05,S06
```

This command has NOT been run by the overnight analysis. It writes only the new
split metadata, refuses overwrite, and does not label any recording.

## Physical startup, operator action required

1. Keep TX/RX mounting, channel, firmware and geometry unchanged. RX1 yellow label
   has station/factory MAC `e0:8c:fe:e6:79:d0`. TX factory MAC is
   `30:76:f5:94:40:f8`; its transmitted CSI source address is
   `1a:00:00:00:00:00`, which does NOT identify the receiver.
2. Inspect the cable, hub and connector; use a known-good data cable/direct USB port
   if needed. Log any changed power/cabling as a new session condition. The saved
   Errno 6 proves device loss, not the root cause of that loss.
3. List ports without opening/resetting boards:
   `python3 -m serial.tools.list_ports -v`.
   Select the physically connected RX port, never assume a previous suffix is stable.
4. The collector now opens with DTR/RTS inactive and never deliberately pulses reset.
   It accepts CSI only after the current connection's RX boot banner MAC matches.
   It waits at most 10 seconds for both identity and the CSV header. Existing running
   firmware may emit neither again: in that case it stops, rather than guessing.
   **A physical restart/power cycle needs operator approval and has NOT been done.**
   If the banner cannot be captured with an approved physical startup, leave collection
   blocked. Do not bypass identity or run esptool/reset commands automatically.
5. With a verified current port and a startup that exposes the banner, use:

```bash
python3 -u live_csi.py --port /dev/cu.CURRENT_RX_PORT \
  --receiver-mac e0:8c:fe:e6:79:d0 --http-port 8766 --minutes 90 \
  --dataset-dir datasets/presence-fixed-scale --resume-session S01
```

The placeholder port is intentionally not executable as written. Port 8766 is
reserved for the real dashboard. Three bounded open attempts apply only before
collection. A read disconnect stops that recording permanently, preserves partial
files, interrupts the trial/capture and invalidates the reference. Start a NEW raw
recording on recovery; resume session metadata only, never continue the old raw files.
USB driver line behavior still needs physical verification; mock tests cannot prove it.

## Core sessions

Keep participant P01 and layout `layout-10ft-1` initially. Write actual firmware,
board IDs, distances/heights, room state, doors, cable changes, and start time in
session notes. A resumed S01 after an overnight break is not an independent session.
Use S03/S04 on separated occasions to test session variation.

| Session | Plan | Captures |
|---|---|---|
| S01 | Resume stored schedule, new 30 s guided EMPTY reference first | 14 remaining |
| S03 | New session, per_class=5, all three classes | 15 |
| S04 | New session, per_class=5, all three classes | 15 |
| S05 | Frozen, independently collected after model/config lock | 15 |
| S06 | Frozen, independently collected after model/config lock | 15 |

Five captures per class in each of S05 and S06 gives **10 per class across the
two sessions**, not 10 per class in each. The status target is aggregate.
RF code permits two populated sessions; three are recommended, and the optional
CNN fit/early-stop/assessment comparison requires three. Every partition needs
all target classes. One person/layout supports no other-person/room claim.

The scheduler block-randomizes class order, not every position/orientation combination.
It cycles S1..S5 and W1..W3 using the count of existing session files as an offset.
Positions/orientations therefore remain partly coupled. Check the stored schedule,
do not guess its exact random order from the session ID. Never rewrite S01's schedule.

For each reference: operator outside, doors fixed, 30 seconds recorded after 15 seconds
prep. Baseline acceptance measures signal stability, not truth of an empty-room label.
Use a fresh reference between activity blocks. Do not relax existing gates.
After each standing capture, leave for at least 20 seconds of explicitly recorded
EMPTY verification, using a guided EMPTY capture where available. Unlabeled waiting
time is not automatically an EMPTY training span. A new reference alone cannot
prove return to baseline, since recalibration would erase the old offset.

## Standing repeatability and orientation supplement

Use extra **training-only** sessions, e.g. REP01/REP02, never S05/S06.
The current UI allows position overrides but follows scheduled orientations.
Use per_class=10, override each standing position to S1, and obey the displayed
orientation. This gives 10 independently entered standing attempts per session,
3 or 4 per displayed orientation, interleaved with real EMPTY/WALKING controls.
Across two sessions each orientation has at least six attempts. Report session
and orientation strata; do not call these five same-orientation repeats per session.
Record fresh references between blocks, never adapt a reference while occupied.

Core S01/S03/S04 supply near-TX S2 and near-RX S3 coverage as well as off-link S4/S5.
If adding dedicated near-endpoint repeats, use separate REP03/REP04 sessions and the
same explicit position-override procedure. Do not expect them to be stronger a priori.

Still-versus-natural-sway is NOT currently a distinct guided label. Keep the core
standing instruction unchanged (arms relaxed, breathe normally). For a future sway
experiment, first create a prospective operator annotation plan with exact intervals,
condition, orientation and position, then collect it; do not retroactively infer
micro-motion from these signals or mix that experiment into PERSON_STANDING silently.

## Transitions, missing data and delay

The 2-second guards exclude entry/exit from steady-state training. Existing captures
cannot measure transition latency. In a separate operator-annotated recording mark:
EMPTY→enter→settled standing; standing→walking; walking→exit→EMPTY. Log actual
transition/settled times externally or via explicit timestamped annotation, with
uncertainty. Default hand/phone marks are not person-transition labels.
Do not auto-label prep periods. In particular the old adjacent R001 comparison
overlaps its prep interval, and must not be called verified EMPTY.

Report dropped packets, resets, invalid windows, reference age and uncertainty time.
Keep invalid/aborted files and reasons. A USB gap invalidates the reference and any
unfinished label. Never interpolate across a disconnect. Decisions have observation
window delay plus update/smoothing/hysteresis delay; laptop CPU timing is not that delay.

## Two-person protocol and head

No TWO_PEOPLE samples exist. Do not infer count from intensity or advertise counting.
Only after the three-class protocol is assessed, collect separate training sessions
TP01..TP03 with include_two=true, per_class=9 and two distinct participant IDs.
Use the existing fourth class and three explicit scenarios:

| Scenario | A | B | Required control |
|---|---|---|---|
| BOTH_STANDING | stationary at assigned mark | stationary at separate mark | each alone, same marks |
| ONE_WALKING | stationary | walking assigned safe path | A alone, B walking alone |
| BOTH_WALKING | walking first path | walking nonintersecting path | each path alone |

Nine TWO_PEOPLE captures cycle each scenario three times at multiple geometries.
Check the displayed schedule, including which participant walks. Add separately
annotated person-2 entry/exit with person-1 remaining; never label transitions as
steady state. Balance empty/one/two examples across time, reference age and geometry.
Use new frozen TP test IDs decided before tuning; do not repurpose S05/S06 after
observing their scores. Record both identities and evaluate swapped roles.

The existing head is presence→any motion→conditional one/two, with four normalized
class probabilities. Count uncertainty must not erase strong presence evidence.
Report presence, standing/walking and one/two confusion separately, including
zero predictions on truly occupied windows, plus abstention and scenario strata.
No count threshold is justified yet.

A single scalar/link response is non-injective: two people can cancel/reinforce
paths, and one moving person can disturb more than two stationary people. CSI
amplitude at ~5 Hz supplies no direct range or unique person count. More amplitude
does not imply more people.

If ONE/TWO remains inseparable across independent sessions/placements, add a
non-collinear receiver for diversity, or a validated mmWave range/track counter.
Future fusion should align host/device times, retain per-sensor quality and stale
states, and learn only on paired labeled sessions. Missing/conflicting sensors must
yield unknown count, not a guessed count. Do not assume current code already implements
multi-RX synchronization or mmWave tracking. No hardware changes are made here.
