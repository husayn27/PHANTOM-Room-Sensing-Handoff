# Phase 6 expansion: two radars, CSI, accelerometer and light

## Outcome

Both ESP32s now provide five simultaneous logical streams: two LD2410C radar
reports, one fixed-scale CSI receiver, ADXL345 acceleration and TEMT6000 raw ADC.
The operator confirmed changing XYZ during tilt and changing ADC readings during
cover/illumination. These are commissioning results, not calibrated accuracy,
occupancy classification or proof of physical synchronization.

Live dashboard: http://127.0.0.1:8772

Current recording, intentionally left active:
`experiments/phase6-expansion-20261128/peripheral-live-02`.
Its mutable files are not claimed to be a sealed, integrity-verified recording.

## Hardware and preservation

| Role | Factory MAC | Current USB port | USB location |
| --- | --- | --- | --- |
| TX + radar 1 | `30:76:f5:94:40:f8` | `/dev/cu.usbserial-0001` | `1-1` |
| RX + radar 2 + peripherals | `e0:8c:fe:e6:79:d0` | `/dev/cu.usbserial-4` | `2-1` |

Both USB bridges advertise serial number `0001`; it is not a unique identity.
Re-enumerate ports after reconnection, and verify factory MAC before flashing.

The first board's firmware was not changed during this expansion. Its earlier
`radar-live-02` recording was gracefully sealed and verified with 17,748 reports.
The second board retains channel 11, factory receiver MAC, existing TX filter,
CSI CSV/IQ format, manual scale enabled and shift 0. Radar UART remains
receive-only GPIO16 at 256000 baud. USB console remains 115200 baud.

Only the second board's factory application at `0x20000` was written, under
explicit approval. No mass erase, bootloader/partition-table/NVS write target,
radar configuration write or first-board firmware change was performed.
The peripheral flash additionally verifies device digests for both regions
outside the application's sector-rounded erase region.

All following paths are relative to `experiments/phase6-expansion-20261128/`:

| Artifact | SHA-256 |
| --- | --- |
| Verified original second-board full backup, `second-full-backup-resumed/flash.bin` | `7d34663325bd3a4223e6e400e48463a1a551968cf2bb4801ab3bd959e7621da8` |
| Fresh working radar/CSI backup before peripherals, `second-pre-peripherals-backup/flash.bin` | `59c0595dc7ee73fb829d4e417159c83a2ed14ce32462d35314e1e75b0b2ba16c` |
| Current 783,552-byte application, `firmware/rx-peripherals-v1/build/phantom_rx_aux.bin` | `55a63c61e13c6dee14123aa609ff4e6966a7d8202e1f11dfc3108d5b660a1a14` |

Both full backups are 4,194,304 bytes and match whole-device MD5 checks. The first
second-board backup attempt encountered a chunk digest failure; its partial
file is preserved. The resumed backup independently checked its saved prefix
against the device before completing. Backups contain private device data and
remain local. The new peripheral backup completed without that failure.

## Peripheral interfaces

Exact photos, pin mapping and powered-off instructions: `PERIPHERAL_WIRING.md`
inside the experiment directory.

- ADXL345 breakout: VIN at 3V3, SDA21/SCL22, I2C address 0x53. Firmware checks
  device ID 0xE5 and configuration readback. Full-resolution +/-2g, 25 Hz sensor
  output, approximately 10 Hz host telemetry, nominal 0.0039 g/count.
  Acceleration includes gravity; calibration and vibration analysis are not
  established.
- TEMT6000: VCC at 3V3, OUT to GPIO34/ADC1 channel 6, 12-bit readings.
  ADC1 avoids ADC2's Wi-Fi sharing. Values are raw ADC, not calibrated volts
  or lux. A floating/disconnected analog input cannot be reliably detected.
- Each peripheral's error/freshness is independent. Invalid or stale values
  are null, not fabricated zeros. Faults, sequence gaps, raw serial bytes and
  decoded packets are retained.
- `--peripherals-wired` requires explicit operator-confirmed wiring before
  the host enables the new streams. This is distinct from the fixed six-stream
  training profile. Predictions remain UNKNOWN, confidence unavailable.

## Physical evidence and quality limits

`pair-live-01`, before the peripheral update, is sealed and verified:
5,538 radar-1 reports, 5,540 radar-2 reports and 2,659 CSI packets over about
554 seconds. It recorded 96 missing CSI sequence numbers, with no parser
rejects or recorded reader faults. Do not describe this as lossless CSI.

`peripheral-live-01` is sealed and verified:

| Measurement | Result |
| --- | --- |
| Duration | Approximately 297 seconds |
| Radar reports | 2,968 first board; 2,969 second board |
| CSI packets | 1,457, with 19 missing sequence numbers |
| Auxiliary reports | 2,954, all with successful accelerometer and ADC reads |
| Auxiliary sequence gaps / failed samples | 0 / 0 |
| Raw acceleration ranges, X/Y/Z | -86..272 / -224..247 / 8..255 |
| Light ADC range | 0..258 out of 4095 |
| Physical response | Operator confirmed both XYZ and light ADC changes |

The response interval was bracketed by host timestamps, but individual tilt,
cover and illumination boundaries were not precisely annotated. Dynamic
acceleration magnitudes ranged about 6.42–12.45 m/s²; this is not a calibration
or accuracy measurement.

One malformed CSI line was rejected explicitly (an empty number in its IQ
array). A final partial CSI line remained in raw bytes when the run stopped.
The fresh live run also logged one malformed first-board bridge line near
connection, then recovered. Occasional serial corruption and CSI gaps remain
quality caveats; no comprehensive long-duration reliability claim is made.

The initial post-flash auxiliary check failed because ESP-IDF emits CRLF while
the new parser expected LF. Host parsing was corrected, a regression test was
added, and all 113 preserved auxiliary lines then decoded with zero gaps.
No additional firmware flash was required. That check initially assumed the
peripherals were disconnected; its correction artifact explicitly records
that wiring had not yet been operator-confirmed.

## Validation

- ESP-IDF 5.4.2 build succeeds; application fits the existing 1 MiB partition.
  Two inherited unused gain-variable warnings remain in the CSI example.
- Latest full Python regression: **167 tests pass**, 105.519 seconds.
- Focused commissioning/pair/peripheral tests: **24 pass**.
- Five Node dashboard suites: **110 assertions pass**, including 40 new
  paired/peripheral dashboard assertions.
- Real browser rendering confirmed all five streams AVAILABLE.
- Live WCAG 2 A/AA audit: **11 passes, zero violations, zero incomplete**.
- Preservation: 7,559 protected files, 79 original host backups and the
  additional four pre-peripheral host backups are checked by
  `outputs/expansion-final-verification.json`. Among the original root files,
  only `phantom_commission.py` is intentionally modified; new pair/peripheral
  files are additions. Historical reports and training infrastructure remain
  unchanged.

Primary evidence is under the experiment's `outputs/`: flash verification,
full regression logs, baseline and peripheral capture inspections, response
timestamps, actual browser renderings and accessibility results.

To restart after deliberately stopping/sealing the current run, choose a
**new** output directory and use `phantom_pair.py serve` with the explicitly
verified TX/RX ports, `--http-port 8772 --allow-hardware-open --peripherals-wired`.
Never open duplicate readers on these ports. No model was trained or promoted.
