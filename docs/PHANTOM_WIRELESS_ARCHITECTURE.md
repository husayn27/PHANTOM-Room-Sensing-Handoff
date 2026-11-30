# PHANTOM wireless transition: architecture audit, baseline, and coexistence plan

Date: 2026-11-30. Status: AUDIT COMPLETE, NO FIRMWARE OR COLLECTOR CHANGES MADE.
The live system (collector, Studio, monitor, adopted firmware) is untouched and running.
This document is the Phase 1 deliverable of the wireless transition: it records how the
current system works, preserves a verified recovery checkpoint, documents current sensing
performance, and analyzes how Wi-Fi telemetry can coexist with dedicated CSI sensing.

## 1. Node inventory (verified against firmware sources and live journals)

| Node | Role | Factory MAC | USB port | Deployed firmware | Sensors |
|---|---|---|---|---|---|
| TX "radar1" | CSI transmitter + radar bridge | 30:76:f5:94:40:f8 | /dev/cu.usbserial-4 | `build-fixed-20` (cohort tx-csi-fixed-20hz-v1) | LD2410C mmWave (UART2 RX GPIO16 @ 256000) |
| RX "radar2" | CSI receiver + radar bridge + aux | e0:8c:fe:e6:79:d0 | /dev/cu.usbserial-0001 | `build-b64-115200` (cohort rx-csi-compact-b64-115200-v1) | LD2410C (UART2 RX GPIO16 @ 256000), ADXL345 (I2C 0x53, GPIO21/22), TEMT6000 (ADC1 CH6 GPIO34) |

Firmware sources: `firmware-experiments/csi-rate-study-v1/{tx,rx}/main/`. Build toolchain:
`esp-idf/export.sh` present (IDF checkout on disk), projects derive from
`esp-csi/examples/get-started/csi_send` / `csi_recv`.

## 2. Current data plane (exact behavior, from firmware sources)

**Dedicated CSI sensing link (the primary research capability).**
- TX (`tx/main/app_main.c`): Wi-Fi in STA mode, **not associated to any AP**, fixed
  channel 11 HT20, power-save off, custom STA MAC `1a:00:00:00:00:00`. ESP-NOW
  unencrypted broadcast peer (ff:ff:ff:ff:ff:ff), HT20 MCS0 LGI. Sends a 4-byte counter
  at exactly 20 Hz (`PHANTOM_TX_FIXED_HZ=20`) with deadline pacing.
- RX (`rx/main/app_main.c`): STA unassociated, channel 11, factory MAC, promiscuous +
  CSI enabled (LLTF/HT-LTF/STBC-HT-LTF, channel filter). The CSI callback **filters by
  the TX custom MAC** — this filter is what makes the link dedicated; no other traffic
  produces CSI records. It reads the TX counter at payload offset 15 as `rx_id`
  (the CSI sequence number) and emits one compact `CSI_B64` line per frame: metadata
  (id, rssi, rate, sig_mode, mcs, bandwidth, stbc, noise_floor, channel, secondary,
  local_timestamp µs from the Wi-Fi MAC clock, len, first_word) + CRC32 + base64 of the
  raw signed I/Q buffer (256 bytes for HT20/64 carriers). Lines go to a bounded queue
  (depth 8) drained by a lower-priority writer task; overflow increments
  `PHANTOM_CSI_DROP` and the host treats any drop as a fatal segment error.

**Radar links (both boards, identical `radar_uart.c`).** Passive UART2 read of the
LD2410C @ 256000 baud on GPIO16; reader task (priority 2, core 1) emits
`PHANTOM_UART_V1,<seq>,<device_us>,<hex chunk>` lines; UART faults emit
`PHANTOM_UART_FAULT`. Read-only: firmware never configures the radar.

**Aux link (RX only, `peripherals.c`).** ADXL345 (verified device ID 0xe5, ±2 g full
resolution, 25 Hz ODR) read at 10 Hz + TEMT6000 raw 12-bit ADC; one
`PHANTOM_AUX_V1,<seq>,<sampled_us>,<accel_err>,<x>,<y>,<z>,<adc_err>,<raw>` line per
sample.

**Console sharing.** All of the above plus ESP_LOG share UART0 @ 115200 on the RX node.
The 20 Hz compact format was adopted precisely because this UART is the bottleneck:
rate-study measured 0.82 utilization at 20 Hz, 0.13-0.37% loss, zero corruption over a
30.6 min soak (text formats at 460800/921600 corrupt; 50/100 Hz saturate).

**Host ingestion (`phantom_pair.py` + `phantom_commission.py`).** One `Commission`
per serial port; a reader thread writes `serial.bin` + `raw_receipt` events, splits
lines, and routes them: `CSI_B64` → `CSIParser` (CRC-checked decode, `csi_packet`
events with `raw_hex` of the serial line), `PHANTOM_UART_V1` → `BridgeDecoder` →
`LD2410Parser` (`packet` events), `PHANTOM_AUX_V1` → `Peripherals` (`peripheral_packet`
events). Everything is appended to a hash-chained `events.jsonl` per node; both nodes
share one host clock domain (receipt timestamps). Downstream (`phantom_app`,
features, models, Studio) consumes only the journals, never the serial ports.

## 3. Recovery checkpoint (verified 2026-11-30)

- Current firmware: `backups/bedroom-wireless-transition-20261130/manifest.json` —
  byte copies of the exact build outputs running now (tx `a5976fa4…`, rx `f6ca80cb…`),
  app partition 0x20000 only. Flash-read verification is PENDING a maintenance window
  because `esptool read_flash` resets the boards and would interrupt the live
  acquisition; the binaries are the soak-verified build outputs.
- Older builds (pre-rate-study): `backups/bedroom-before-rate-study-20261129/
  manifest.json` — all four sha256 hashes re-verified MATCH today (both on-disk backups
  and both deployed build files).
- Recovery procedure (unchanged): `esptool.py --port <port chosen by MAC> --baud 115200
  write_flash 0x20000 <image>` then `verify_flash`; never write bootloader, partition
  table, or NVS. Restore collector cohort env vars per manifest.
- Rule for this transition: no firmware is flashed until the experimental wireless
  build exists, its own checkpoint is written, and the user has been notified with the
  physical steps.
- Toolchain verification (2026-11-30): ESP-IDF v5.4.2 python env rebuilt
  (`esp-idf/install.sh`), cmake 4.5.1 + ninja via Homebrew, xtensa-esp-elf tools
  present. Both deployed projects REBUILD cleanly from their unchanged sources to
  scratch dirs (rx 783552 B, tx 759776 B). Rebuilt hashes differ from the deployed
  binaries by build metadata (sizes within 64 B); the checkpoint binaries in
  `backups/bedroom-wireless-transition-20261130/` remain the authoritative restore
  images.

## 4. Current sensing performance baseline (pre-modification)

Measured from the running acquisition (trailing 60 s, 2026-11-30):

| Stream | Rate | Notes |
|---|---|---|
| CSI (dedicated link) | 19.87 pkt/s (nominal 20) | 8 sequence gaps in 60 s (~0.7%; soak range 0.13-0.37%) |
| Radar TX node | 10.00 pkt/s | LD2410C engineering frames |
| Radar RX node | 10.00 pkt/s | same |
| Aux (ADXL345+TEMT6000) | 10.00 pkt/s | RX node only |
| Phase coherence (1 s) | 0.998-0.999 | live Studio indicator |
| UART0 utilization (RX) | 0.82 | rate-study, 20 Hz compact |
| USB-serial corruption | 0 | CRC32-checked compact format |

Model performance (unchanged, from cycle-2/3): deployed RF fusion macro F1 0.773
[0.489, 0.923]; deployed stack ablation 1.000 on 54 windows; CSI-only EXPERIMENTAL.
Wireless validation must reproduce the CSI rate, gap fraction, and phase coherence
rows within measured tolerance, and show no degradation of radar/aux rates.

## 5. Coexistence: Wi-Fi telemetry + dedicated CSI sensing

Radio facts that constrain the design:

1. **Single 2.4 GHz radio per node.** Today both nodes are unassociated on fixed
   channel 11. ESP-NOW works unassociated; infrastructure association forces the radio
   onto the AP's channel. **If the AP is not on channel 11, the ESP-NOW sensing link
   breaks** (ESP-NOW follows the associated STA channel).
2. **ESP-NOW + STA coexistence is supported on the same channel** (Espressif
   documented); CSI acquisition from the ESP-NOW link continues while associated.
3. **The CSI source stays the dedicated link.** The RX callback accepts CSI only from
   the TX's custom MAC; association adds AP/broadcast traffic that the filter rejects.
   Router traffic must never become the CSI source (per project directive); the
   channel plan below keeps the ESP-NOW link intact so it never has to.
4. **Airtime budget.** Sensing frames: 4-byte payload at MCS0 ≈ 50 µs airtime × 20 Hz
   ≈ 0.1% duty. Telemetry: CSI records are ~600 B at 20 Hz ≈ 96 kbps (≈1-2% airtime as
   UDP); radar+aux ≈ 3 kbps. Total well under 5% even with overhead. The risk is not
   average throughput but **bursts**: TCP retransmit storms and AP broadcast/multicast
   reception on the nodes. Mitigations: UDP for data (no retransmits), static IP (no
   DHCP chatter), multicast/broadcast filtering, telemetry batched at lower priority
   than the CSI callback, firmware drop counters (mirror the existing
   `PHANTOM_CSI_DROP` pattern) so contention is measured, never silent.
5. **Timestamps survive transport.** CSI records carry `local_timestamp` (Wi-Fi MAC µs)
   and the sequence number; CSI feature timing derives from device timestamps, so
   network jitter does not distort CSI features (loss shows up as sequence gaps, which
   are already journaled). **Radar is different**: today radar packets are timestamped
   by host receipt (`radar_device_us=None`, documented limitation). Over wireless,
   receipt jitter is larger, so the firmware bridge timestamp (`bridge_receipt_us`,
   already emitted) must become the primary device clock, mapped to host time.
6. **Clock sync across nodes.** USB today gives one host clock domain for free. The
   wireless collector needs per-node offset estimation (device µs → host ns): periodic
   host↔node round-trip beacons (LAN RTT ~1-3 ms; offset error well under the 50 ms
   CSI quantum and 100 ms radar quantum). NTP-on-LAN is acceptable as a fallback but
   beacon RTT is simpler and dependency-free.
7. **Channel plan options.** (a) Lock the existing home AP to channel 11 — fragile,
   affects the home network, rejected. (b) **Dedicated 2.4 GHz AP for the sensor LAN
   on channel 11 — recommended**: isolates airtime, keeps the home network untouched,
   nodes associate to a fixed channel; ~$20-30 hardware, not assumed available today.
   (c) Move the sensing link to the home AP's current channel (one-line firmware
   change per node) — viable for the initial two-node wireless test since it requires
   no new hardware, but shares airtime with home traffic; acceptable at the measured
   budgets, and the transition target stays (b).
8. **Security boundary.** Sensor LAN only: WPA2 on the sensor SSID, nodes and
   collector bind to the LAN, every datagram carries an HMAC tag from a pre-shared
   key, control endpoints reject unauthenticated input, nothing is exposed publicly.
   Configuration lives in NVS or at flash time, never on an open listener.

## 6. Transport evaluation (decision for Phase 2)

| Transport | Latency | Loss behavior | Fit |
|---|---|---|---|
| **UDP** | lowest, no head-of-line | measurable via sequence numbers; duplicates/out-of-order detectable | **chosen data plane**: one datagram per record (or small batches), HMAC-tagged |
| TCP | head-of-line on loss; retransmit bursts collide with sensing airtime | loss hidden (shows up as jitter) | control/config channel only |
| MQTT (QoS0) | broker hop adds latency and a daemon dependency | same TCP properties | rejected for the hot path; acceptable later for health/status if wanted |

Packet format (v1, to be implemented): the same line records the firmware already
emits (`CSI_B64`, `PHANTOM_UART_V1`, `PHANTOM_AUX_V1`, plus new `PHANTOM_NODE_HEALTH`)
framed in UDP datagrams with a small header: magic, node id (factory MAC), payload
sequence, device timestamp, HMAC tag. Keeping the line records identical means
`CSIParser`, `BridgeDecoder`, `Peripherals`, and every downstream consumer work
unchanged — only the byte source changes (serial read vs datagram receive).

## 7. Collector direction (Phase 4 preview)

Introduce a transport interface under `Commission` (today: pyserial reader thread;
new: UDP listener per node) that yields `(host_ns, line_bytes)` into the same routing
code. Journals, hash chain, session.json, cohort labels gain a transport field;
serial stays fully supported as fallback/debug. Node registry = explicit config
(MAC ↔ IP), no auto-discovery in v1 beyond optional mDNS. Loss/dedup/out-of-order
handled per stream from existing sequence numbers.

## 8. Risks to measure in Phase 5 (before any rate increase)

- ESP-NOW loss and CSI gap fraction while associated vs unassociated (identical
  positions, A/B against the serial baseline above).
- CSI callback overhead from AP broadcast/multicast reception (drop counters,
  observed_hz, phase coherence).
- Radar timestamp quality using `bridge_receipt_us` offset mapping vs host receipt.
- Node memory headroom and CPU with the Wi-Fi stack associated (heap high-water,
  task high-water marks in health records).
- Only after these pass: evaluate whether removing the 0.82-utilization UART
  bottleneck permits CSI rates above 20 Hz. Reliable 20 Hz comes first.
