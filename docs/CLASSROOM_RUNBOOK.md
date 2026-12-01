# Classroom Data-Collection Runbook

Guided two-person trial collection on the wireless Path B stack. Firmware and
network are unchanged from the bedroom deployment (PHANTOM-LOCAL SoftAP, UDP
telemetry). All collection software is committed (`a90677b` + resume fix).

## Transport checklist

1. Both boards on independent power (power banks). Power the **TX first**,
   wait ~15 s, confirm the `PHANTOM-LOCAL` SSID is visible, then power the RX.
2. MacBook + iPhone (USB tethering). Keep the iPhone FIRST in macOS service
   order so internet stays on tethering while Wi-Fi carries the sensors.
3. On the Mac: join `PHANTOM-LOCAL` (Wi-Fi password in
   `backups/wireless-deploy-20261130/psk.env`) with manual address
   **192.168.4.10** ("DHCP with manual address"). If the Mac roams back to a
   remembered network when the AP is off, rejoin remotely:
   `networksetup -setairportnetwork en0 PHANTOM-LOCAL "$PHANTOM_AP_PASS"`
   (prints nothing on success; trust the collector, not the Wi-Fi menu).

## On-site bring-up (one command)

```sh
cd ~/esp/phantom-hardware
./run_classroom_live.sh all classroom
```

This starts the UDP collector (port 8772, fresh
`recordings/classroom/acquisition-<ts>-classroom/`, stamps
`environments/classroom/profile.json:active_acquisition`) in the background and
the Studio in the foreground (8777) with the trial conductor. To run them in
separate terminals instead: `./run_classroom_live.sh collector classroom` and
`./run_classroom_live.sh studio <acq-dir>`.

Then:

1. Open **http://127.0.0.1:8777/trials**.
2. Fill Session Setup: room id, participant names, measured sensor positions
   (TX/RX locations, separation distance), the acquisition folder printed by
   the launcher, environment notes (desk layout, wall materials). SAVE SETUP.
3. Wait for the **HEALTH OK** badge (CSI AVAILABLE ~20 Hz, both radars
   AVAILABLE). The gate re-checks at every START; a red badge blocks recording.

## Trial flow

- T001/T002 are **empty-room references**: everyone leaves, START, hold ~45 s,
  STOP. Do these first, before any furniture is moved or people settle in.
- Then follow the queue (84 trials, ~1 hour): core single-person activities x
  each participant x 3 reps, secondary activities x 2, two-person activities
  x 2, spatial variants (off-path, outside mmWave, distance 1.5 m / 6 m,
  through-wall).
- Controls: **START** (5 s countdown with ticks, Glass tone = begin),
  **STOP** (end, Hero tone), **SKIP** (bad take, records the reason),
  **REPEAT** (redo the last trial; inherits its train/test split, chained
  T001 -> T001r1 -> T001r2). Click any queued row to run it out of order.
- Splits are pre-assigned train/train/test per label group (every 3rd
  repetition is test). Never hand-edit trial ids; the manifest tracks them.
- Sensor data flows continuously for the whole session; trials are time-window
  labels over the shared acquisition, so a mis-timed STOP costs nothing raw.

## Data layout

| What | Where |
| --- | --- |
| Raw streams (CSI B64 20 Hz, radar1/2 10 Hz, ADXL345, TEMT6000) | `recordings/classroom/acquisition-<ts>-classroom/` |
| Trial labels + journal | `experiments/classroom/trials/session-<ts>/trials.jsonl` |
| Dataset manifest (counts, splits, label schema, streams) | `experiments/classroom/trials/session-<ts>/manifest.json` |
| Decision records incl. wifi/radar/combined predictions + live scoring | `experiments/classroom/live-sessions/` |
| Environment metadata | `environments/classroom/profile.json` |

## Recovery

- **Board power-cycle / drop-out**: automatic. Boards re-associate, collector
  segments resume (< 20 s, verified in the bedroom soak). The health badge goes
  red while streams are down; wait for green, then START.
- **Studio crash/restart**: relaunch with the SAME trials dir
  (`./run_classroom_live.sh studio <acq> <trials-dir>`). The conductor resumes
  from `trials.jsonl`: completed/skipped trials stay done, the queue keeps only
  what is left, repeat() still works, and the manifest rebuilds from disk.
- **Collector restart**: start a NEW acquisition folder and update the
  acquisition field in Session Setup so later trials point at it.

## Journal clock domains (analysis caveat)

Bedroom wireless acquisitions (through `acquisition-20261130T191200Z-wireless-pathb-b64`)
stamp journal `host_ns` with the WALL clock (`time.time_ns`); that bug starved the
live Studio tailer (all three engines UNKNOWN, "Source monotonic clock is
incompatible") and skewed latency readouts. Fixed in `phantom_wireless` +
`phantom_wireless_commission` (now `time.monotonic_ns`, serial-era parity), so
classroom journals are monotonic. Offline tooling that mixes the two eras must
key off `session.json:clock_domain` rather than assuming one domain.

## Housekeeping (from the bedroom deployment, still open)

- Rotate the WhiteSky password (it was pasted in chat).
- Disable WhiteSky Auto-Join on the Mac so it cannot roam off PHANTOM-LOCAL.
