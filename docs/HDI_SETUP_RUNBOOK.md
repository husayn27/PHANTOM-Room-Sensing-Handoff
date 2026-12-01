# PHANTOM HDI: Hardware Setup + Acquisition Day Runbook

Human & Device Intelligence studio: 4 ESP32 (Wi-Fi CSI, primary) + 2 mmWave
radars + 6 enrolled devices (3 phones, 3 laptops, opt-in). The operator
interface is the Studio `/hdi` page; after the one-time setup below, no
terminal commands are needed between trials.

Status: IMPLEMENTED software + MEASURE-flagged hardware gates. Nothing here
claims sensing performance; Phase 14 pipelines are awaiting data.

---

## 1. Hardware prep (one time)

### 1.1 Audit

| Item | Count | Role |
|---|---|---|
| ESP32 dev boards (exact variants recorded at setup) | 4 | N1 TX, N2-N4 RX |
| mmWave radar modules | 2 | RADAR-1, RADAR-2 |
| Acquisition laptop | 1 | collector + Studio + host BLE scan |
| Phones / laptops (consenting owners) | 3 + 3 | PHONE-01..03, LAPTOP-01..03 |

The existing two-node configuration (1 TX + 1 RX) is preserved: N1/N2 run
the same `firmware-experiments/wireless-telemetry-v1` images; N3/N4 are
additional RX nodes. Do not overwrite the working two-node pair until the
four-node bench check passes.

### 1.2 Firmware backup before ANY overwrite

```sh
# per node, BEFORE flashing anything new
esptool.py --port <PORT> read_flash 0x0 0x400000 backups/<node>-$(date +%Y%m%d).bin
```

### 1.3 Flashing (per node)

Firmware: `firmware-experiments/wireless-telemetry-v1/{tx,rx}` (build +
flash commands in `docs/PHANTOM_WIRELESS_FIRMWARE.md`). Credentials come
from NVS, never hardcoded; set them per the firmware doc.

Serial port identification (macOS): `ls /dev/cu.usbserial-* /dev/cu.wchusbserial-*`.
The `/hdi` readiness checklist reports which nodes are live; assign roles
by flashing one node at a time and watching it appear:

| Node | Image | Role |
|---|---|---|
| N1 | `tx/` | CSI transmitter |
| N2 | `rx/` | receiver (existing pair member) |
| N3 | `rx/` | receiver (new) |
| N4 | `rx/` | receiver (new) |

### 1.4 MEASURE gates (all must pass before acquisition)

1. Collector up (`--collector-url`, default `http://localhost:8772`).
2. CSI report rate 18-22 Hz per RX, age < 2 s (the `/hdi` health gate
   shows this; it is the same gate `phantom_trials` uses).
3. Sequence loss and sync residuals within the commissioning tolerances
   (`phantom_wireless_commission.py`, MEASURE).
4. Radar 1 and 2 `AVAILABLE`.
5. Coexistence bench (`python3 phantom_coexist_bench.py --collector-url
   http://localhost:8772 --phase-s 60`, add `--with-ble` when BLE is in
   play): verdict must be `NO MEASURABLE DEGRADATION`. CSI is primary; a
   DEGRADED verdict blocks BLE-on-ESP32 until resolved. Host-laptop BLE
   scanning does not touch the ESP32 radios.

### 1.5 BLE scan status

Host-side scanning (`phantom_ble_scan.HostBleScanner`, needs `pip install
bleak`) is the reference path. ESP32-side BLE scanning is under
investigation and NOT deployed until the coexistence bench passes with it;
no firmware with BLE duty cycle ships untested.

## 2. Device enrollment (opt-in, Phase 2 + 17)

1. Open Studio `http://localhost:8777/hdi` -> **Devices** tab.
2. For each of PHONE-01..03, LAPTOP-01..03: tick the explicit consent box,
   ENROLL. Pseudonymous IDs only; type is operator-supplied metadata, never
   inferred.
3. On the device, start the opt-in advertiser: BLE manufacturer data
   `b"PHDI" + device id` at ~4 Hz (documented in
   `device_registry.compatibility_check_protocol()`; any advertiser app
   that can emit custom manufacturer data works, e.g. nRF Connect on
   phones). Laptops may instead run the Wi-Fi telemetry client when BLE
   advertising is unavailable.
4. Run the compatibility check (advertise -> 2 min stability -> spatial
   sanity). Outcomes: `supported` (method `ble_adv` or `wifi_client`) or
   `unsupported`. Ordinary devices are NOT assumed to advertise stable
   identifiers; BLE MAC rotation is expected and irrelevant - identity is
   the payload marker only.
5. Unsupported devices are recorded as such and excluded from device
   trials. This is a first-class outcome, not a failure to hide.
6. If the acquisition host laptop is also LAPTOP-0x, it stays at the host
   desk and is never a movable experimental device during host duties.
7. Unenroll / data deletion controls are in the Devices tab; unenrollment
   tombstones the record (auditable), deletion removes observations.

## 3. Room configuration (Phase 4)

In `/hdi` -> **Room**: enter measured width/length, drag the five zones to
match the real room (Desk 1/2/3, Walking aisle, Entrance/exit), set the 4
ESP32 + 2 radar positions and orientations, then SAVE. The map shows the
zone-coverage report: any zone with zero incident ESP32 links is
geometry-blind for Wi-Fi zone sensing - reposition nodes until every zone
has coverage, and treat remaining blind zones honestly in analysis.

## 4. Acquisition day runbook

1. Power: 4 ESP32 + 2 radars + host laptop; start the collector; confirm
   the `/hdi` readiness checklist is green (disk >= 2 GB, room saved,
   participants P1-P3 entered, sensors reporting).
2. **Blocks tab**: work through A -> G. Select a trial (or press START for
   the next queued one); the big card shows the instruction; countdown +
   auto-stop handle timing. No terminal between trials.
3. **Block A** (human-only): all enrolled devices OUTSIDE the room.
   Rotate participants and seats across repetitions.
4. **Block B** (device localization): placement operator presses DEV
   PLACED, then leaves the room before START. Randomize orientation.
5. **Block C/D** (movement, entry/exit): press DOORWAY IN/OUT at the
   crossing moment; save pre/post counts in Confirmed Truth; use
   CORRECTION for anything unscripted.
6. **Block E** (lifecycle): one continuous session; press NEXT PHASE at
   each of the 12 boundaries. Recording never stops between phases.
7. **Block F** (failures): the health gate is waived by design here; mark
   FAIL ONSET when you cause the failure; DETECTED/RECOVERED come from the
   diagnostics panel. Physical failures only - software-injected failures
   belong to replay simulation and stay labeled SIMULATED.
8. **Block G** (blind): scenario/labels stay sealed from inference until
   the delayed REVEAL (Inventory tab); reveals are logged. The previous
   frozen test partition is SPENT and never reused; train/dev/test were
   predeclared at acquisition, whole trials only.
9. Interruptions: PAUSE/RESUME freezes the timer; ABORT keeps the raw
   segment and reason; SKIP defers; REPEAT re-arms the same split (no
   near-duplicate leakage). The journal is append-only; a crashed session
   resumes where it stopped on the next launch.
10. Recovery: if the studio restarts, reopen `/hdi` - the conductor
    rebuilds from `recordings/hdi/hdi-trials.jsonl`.

## 5. Privacy (binding)

Enrolled devices and consenting participants only. Pseudonymous IDs
everywhere. No communication contents, no unrelated traffic, no persistent
identifiers of uninvolved people (unenrolled BLE devices are dropped at the
sink, never journaled). Processing is local. Correlated movement between a
person and a device is supplementary evidence, never proof of identity,
ownership or intent.
