# Phase 6: first physical LD2410C working

Date: 2026-11-28. Scope narrowed by the operator to one ESP32 and one radar.

## Outcome

Actual HLK-LD2410C telemetry is displayed in a local PHANTOM commissioning view:
**http://127.0.0.1:8772**.

The first sealed dashboard recording contains **5,519 physical radar reports over
551.784 seconds**. The recorded radar state distribution is:

| Manufacturer-reported state | Reports |
|---|---:|
| Moving and stationary | 3,797 |
| Stationary | 1,373 |
| Moving | 14 |
| None | 335 |

The operator reports completing a walk/stand check and seeing readings change.
Exact ground-truth transition timestamps were not annotated. These are **radar
reports**, not verified people, person counts, accuracy or recall measurements.
No occupancy model is installed; prediction remains **UNKNOWN**.

Verified recording: `experiments/phase6-20261128/radar-live-01/`.
Measured summary: `experiments/phase6-20261128/outputs/physical-dashboard-summary.json`.
The fresh session left running for the operator is `radar-live-02/`.

## Hardware identification and wiring

- USB bridge: Silicon Labs CP2102, VID:PID `10c4:ea60`, serial `0001`.
- Current port: `/dev/cu.usbserial-0001`, re-enumerate after reconnecting.
- ESP32: **ESP32-D0WD-V3, revision v3.1, 4 MB flash**, identified directly using
  esptool. Factory MAC `30:76:f5:94:40:f8`.
- Original application: `csi_send`, ESP-IDF v5.4.2, ELF prefix `c9abd15fd`,
  matching the preserved local TX build. This was not MicroPython.
- Radar: **HLK-LD2410C, PCB V1.1**, confirmed from rear-board silkscreen.
  PCB revision is not radar firmware version; the latter remains unqueried.
- The exact ESP32 development-board clone manufacturer/revision is not established.
  Its ESP32 chip identity and visible 30-pin labels are established.

Working receive-only wiring, changed only with power disconnected:

| Radar | ESP32 |
|---|---|
| TX | RX2 / GPIO16 |
| GND | GND |
| VCC | USB-powered VIN/5V |
| RX | Unconnected |
| OUT | Unconnected |

Use the Mac USB supply only, not an additional external VIN supply simultaneously.
Do not use the ESP32's 3V3 pin to supply this radar. Hi-Link documentation specifies
5 V supply, supply capability greater than 200 mA, 3.3 V IO output, and default
256000-baud UART. The bridge uses 256000 8N1 and never transmits radar commands.

The operator has no multimeter. We proceeded, following the request to use reasonable
engineering assumptions, with the conventional USB-to-VIN arrangement of the pictured
30-pin development board. **No measured VIN voltage, exact clone schematic match,
available-current measurement, or electrical certification is claimed.**
Successful framing establishes communication, not power-margin certification.

Manufacturer documentation consulted through indexed sources:

- `https://naylampmechatronics.com/img/cms/001080/HLK-LD2410C_datasheet.pdf`
- Hi-Link LD2410 serial communication protocol, normal reporting example, indexed
  through the sudo.is and DFRobot mirrors.
- `https://esphome.io/components/sensor/ld2410/`

The LD2450 decoder was not reused. LD2410 energy is a manufacturer-relative 0–100
score, **not speed**, and its reports contain no persistent person identity,
physical count, radar clock or radar packet counter.

## Firmware preservation and approved change

The operator explicitly approved resets, a fresh verified full-flash backup and
an application-only extension preserving CSI TX settings. No mass erase or radar
configuration writes were approved or performed.

Fresh complete backup:

`experiments/phase6-20261128/firmware-backup/windowed-full/flash.bin`

SHA256:
`039e4a96c8cbef55590838ad97cccfb7ac07e0f78f24fce37ed3d3eaab7567b8`

Every read chunk was checked against the stub digest, and the assembled 4 MB
backup matched a complete device-side digest. The private backup may contain NVS
state; do not upload it casually.

Original firmware source trees and historical backups remain unchanged.
New firmware is isolated under:
`experiments/phase6-20261128/firmware/tx-radar-passive-v1/`.

Application image:

- `build/phantom_tx_radar.bin`, 759,456 bytes.
- SHA256 `88340e81222797d5b136b6a40b544eb0c74d94ce4847618f948b6720b7bcf53e`.
- Written only at **0x20000**, within the existing 1 MB factory application partition.
- Built partition table was compared against the device backup before writing.
- Flash tool verified the written image hash.
- Bootloader, partition table and NVS were not flash-write targets.

The extension retains channel 11, nominal 5 Hz ESP-NOW transmission and the existing
TX source MAC configuration. It adds a low-priority core-1 receive-only UART2 task,
a bounded driver buffer, raw-hex bridge records, chunk sequence/receipt timestamps,
factory-MAC startup identification, and UART fault reports. No radar TX pin is
configured and no radar UART write call exists. The copied application's automatic
NVS-erase fallback was removed so initialization failure cannot erase existing NVS.

CSI transmission settings remain, but **over-air CSI reception, rate and measurement
quality have not been validated** in this phase. No receiver stream is fabricated.

## Failures retained and resolved

- Original 460800-baud bulk flash backup failed with a framing error.
- Standard 115200-baud bulk read failed after approximately 799 KB.
- `backup_windowed.py` uses the existing esptool read protocol with 1 KiB blocks
  and only one block in flight, with chunk and complete-device checksums.
  A 64 KiB pilot and then the full 4 MB backup succeeded. No firmware was written
  before backup verification.
- `get_security_info` was unsupported by this chip/stub command. It was not treated
  as proof of disabled security; no fuses, security settings or bypass flags changed.
- A preflash host validation script initially called an integer file-size property
  as a function. It failed before flashing; the corrected validation passed.
- First bridge capture received no radar bytes. The operator corrected a wiring
  issue. The next 12-second check received **114 valid reports at 10.002 Hz**,
  with no UART/framing faults, unsupported packets or discarded bytes.
- Initial browser snapshot/screenshot automation timed out after the page opened
  and reported AVAILABLE. Diagnosis passed; direct rendered-DOM inspection verified
  the actual telemetry. No successful screenshot is claimed.
- An earlier regression attempt was canceled while photos were being supplied.
  It is not counted as a pass.

## PHANTOM software reuse and data contract

New files:

- `phantom_ld2410.py`: bounded, resynchronizing **normal-report** decoder.
  Validates 23-byte framing, payload markers, target state and energy ranges.
  Engineering reports are explicitly unsupported and retained in raw logs, not
  silently interpreted as normal data.
- `phantom_commission.py` / `.html`: small physical commissioning adapter/view.
  Reuses PHANTOM's loopback HTTP handler, metadata validation, SHA helpers,
  append-only hash-chain journal and integrity reader.
- `test_phantom_phase6.py` / `test_phantom_commission.cjs`.

The existing `phantom-six-stream-v1` configuration and fixed-shape models remain
unchanged. New recordings use the distinct **phantom-commissioning-v1** schema,
marked `training_ready=false`. This avoids passing LD2410 energy off as LD2450
speed or filling missing feature columns with zeros.

Only radar1 is active. CSI RX, radar2, accelerometer and light sensor are explicitly
**UNAVAILABLE**, with reasons. The first-radar collector does not claim those
additional devices are already supported or commissioned.

The view distinguishes WAITING, AVAILABLE, STALE and DISCONNECTED. Values are
hidden on stale/disconnected input or request failure. Availability means recent
valid framing, not independently calibrated measurement quality.

Each USB connection is a separate segment. Reset/nonmonotonic bridge data or UART
faults terminate the reader. USB errors do not automatically reopen the port;
the operator uses **Reconnect into a new segment**. Exact radar loss/drift remain
unknown; bridge chunk gaps are reported separately.

Recording contents:

- `serial.bin`: all received USB bytes, including boot/fault output.
- `events.jsonl`: hash-chained raw-byte receipt ranges, host monotonic timestamps,
  decoded packets with original radar hex, bridge chunk timestamps/counters,
  connection/health/fault events and optional operator annotations.
- `session.json`: explicit profile, hardware mapping, unknown room/participants,
  firmware cohort and schema.
- `manifest.json`: created on orderly stop, with file hashes and final chain hash.

Host receipt and bridge chunk receipt timestamps are not radar measurement
timestamps. Multiple frames completed in one chunk can share receipt time.
Raw commissioning is initially UNLABELED. Optional annotations preserve room,
human count, participant IDs, activity and notes with the time of the operator action,
not fabricated retrospective transition times.

**Stop capture and seal recording** closes the serial port and writes the manifest.
An interrupted run without a manifest remains incomplete. New captures require
new directories. Physical USB-unplug/replug recovery was not exercised through
the dashboard; fake-transport tests cover disconnect and explicit new-segment
recovery. A controlled physical disconnect test remains future validation.

## Commands

Do not start a second collector on the same serial port while the live view is running.
Future new capture:

```sh
cd /Users/shivam/esp/phantom-hardware
python3 phantom_commission.py serve \
  /Users/shivam/esp/phantom-hardware/experiments/phase6-20261128/radar-live-03 \
  --serial-port /dev/cu.usbserial-0001 --http-port 8772 --allow-hardware-open
```

Inspect the sealed physical recording:

```sh
python3 phantom_commission.py inspect \
  /Users/shivam/esp/phantom-hardware/experiments/phase6-20261128/radar-live-01
```

Existing Python 3.14, IDF Python 3.10, ESP-IDF 5.4.2, pyserial and esptool were
sufficient. No dependency installation or MicroPython replacement was necessary.

## Validation and remaining scope

Final test and preservation evidence is in
`experiments/phase6-20261128/outputs/final-verification.json`.

- **154 Python tests passed in 103.078 seconds**, including all 143 Phase 5 tests
  and 11 new decoder/commissioning tests.
- **18 IDF Python 3.10 collector tests passed in 0.022 seconds**.
- **70 Node assertions passed**: original dashboard 22, studio 20, guided capture
  16, commissioning view 12.
- Firmware build succeeded, application fit the existing partition, and device
  write verification succeeded.
- The sealed physical recording passed hashes, journal chain, raw-byte coverage,
  decoded-frame parity and packet-count checks.
- Final rendered page showed LIVE / AVAILABLE, STATIONARY, 10.00 Hz, zero reported
  frame/chunk faults, and an enabled Stop capture control.
- Automated WCAG 2 A/AA scan: **14 passes, zero violations, zero incomplete checks**
  in the scanned live state, not a full accessibility certification.
- `pip check` passed. No packages were installed.

The inactive moving/stationary distance fields can retain radar-reported values;
the UI marks whether that target type is reported. An inactive field is not
evidence of a detected target at that distance.

No classification/count accuracy, independent stationary-person sensitivity,
ground-truth transition latency, physical synchronization, room/person
generalization or CSI quality improvement is claimed.

Remaining scope: physically test unplug/replug; validate power/long-run margins;
integrate the second board/radar and other sensors; extend the guided protocol
and training to the actual reduced sensor layout; train and approve models
only with suitable independently labeled data. These are not prerequisites for
the now-working first live radar.
