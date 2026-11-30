# PHANTOM CSI integrity under wireless telemetry: design rules and proof obligations

Date: 2026-11-30. Status: DESIGN RULES (Phase 3 of the wireless transition). No
firmware changed. Companion to `docs/PHANTOM_WIRELESS_ARCHITECTURE.md` (audit,
channel plan, airtime budget); this document turns that analysis into enforceable
invariants and measurable acceptance criteria.

## 1. What must be preserved (the invariant set)

The dedicated sensing link is the primary research capability. The wireless
telemetry feature is subordinate to it. These invariants are drawn directly from the
deployed firmware (`firmware-experiments/csi-rate-study-v1/{tx,rx}/main/`) and every
wireless build MUST keep all of them:

1. **Dedicated ESP-NOW link.** TX transmits 4-byte counters via ESP-NOW broadcast,
   HT20 MCS0 LGI, custom STA MAC `1a:00:00:00:00:00`, fixed 20 Hz deadline pacing.
2. **MAC-address filtering.** The RX CSI callback accepts CSI only from that custom
   MAC (`memcmp(info->mac, CONFIG_CSI_SEND_MAC, 6)` early-return). This is the
   mechanism that makes the link dedicated; it must stay the first operation in the
   callback. No CSI record may ever originate from AP, router, or client traffic.
3. **CSI record content.** Signed raw I/Q bytes (256 for HT20), `rx_id` from payload
   offset 15, `local_timestamp` (Wi-Fi MAC µs), rssi/rate/mcs/noise_floor/channel/
   first_word metadata, CRC32 over metadata+payload, compact base64 encoding.
4. **Non-blocking callback with visible drops.** CSI handling queues to a bounded
   buffer drained by a lower-priority task; overflow increments a counter that the
   host treats as a fatal segment error. Telemetry work must never run inside the
   Wi-Fi callback and must never be higher priority than it.
5. **Channel unity.** Sensing link and infrastructure association share one channel
   (single radio). The association channel must equal the sensing channel (today 11),
   either by fixing the sensor AP to 11 or by moving both ends of the sensing link
   together.
6. **Unchanged pacing semantics.** TX sends with deadline pacing; no sleep, no
   power-save (`WIFI_PS_NONE`) on either node; the 20 Hz rate is a deadline, not an
   average.

## 2. What the wireless build is allowed to change

- UART0 output may be mirrored or replaced by UDP datagrams (`PHW1` protocol,
  `phantom_wireless.py`), line records byte-identical to section 1.3.
- New records may be added (node health, clock-sync beacons) under new line prefixes.
- Radar bridge timestamps (`bridge_receipt_us`) become the primary radar device clock
  on wireless; the radar UART path itself is untouched.
- USB serial remains fully functional as fallback and debug interface (the console
  writer task stays; telemetry is additive until validation completes).

## 3. Explicitly forbidden

- Using AP/router/client traffic as a CSI source (research-integrity violation).
- TCP or any retransmitting transport on the sensing-data path (retransmit bursts
  consume the airtime the sensing link needs; loss must stay measurable).
- Scanning/roaming on the nodes (fixed channel, fixed BSSID, static IP) — scans move
  the radio off-channel and drop sensing frames.
- Raising the CSI rate above 20 Hz before Phase 5 acceptance passes at 20 Hz.
- Power-save modes, dynamic channel switching, or throughput-favoring Wi-Fi options
  on either node.
- Blocking the CSI callback on network transmission (queue + task, like csi_serial).

## 4. Contention budget (what "not compromised" means in numbers)

From the audit (section 5.4 of the architecture doc): sensing ≈ 0.1% airtime duty,
telemetry ≈ 1-2%, association overhead small. The measurable risks are jitter and
loss under burst conditions, not average throughput. Acceptance thresholds for
Phase 5 A/B validation (same positions, ≥30 min per arm, USB-serial arm as control):

| Metric | Control (serial, measured) | Wireless acceptance |
|---|---|---|
| CSI observed rate | 19.87/s (60 s) / 19.96-20.0 (soak) | ≥ 19.5/s sustained |
| CSI sequence-gap fraction | 0.13-0.7% | ≤ 1.5x control arm same-window |
| Compact-record CRC failures | 0 | 0 (any failure is a stop condition) |
| Phase coherence (1 s) | 0.998-0.999 | ≥ 0.995 |
| Radar packet rate (each node) | 10.00/s | ≥ 9.8/s |
| Aux packet rate | 10.00/s | ≥ 9.8/s |
| Firmware queue drops | 0 tolerated | 0 tolerated (fatal, like today) |
| Telemetry end-to-end latency (p50/p95) | n/a (serial) | report; p95 ≤ 100 ms |
| Timestamp jitter (device-us deltas) | report serial | report wireless; no model-facing regression |

## 5. Synchronization design rules (multi-node)

- Each node keeps its own free-running µs clock; `local_timestamp` (CSI),
  `bridge_receipt_us` (radar), `sampled_us` (aux) are per-node clocks.
- The collector estimates per-node offset and drift (host ns ↔ device µs) from
  round-trip sync beacons (target: offset error ≤ 5 ms, drift-corrected linearly
  between beacons; both well under the 50 ms CSI quantum and 100 ms radar quantum).
- Cross-node alignment uses mapped device time, never host receipt time, on wireless.
- Every journal event continues to carry `host_ns`; the mapped device time is added,
  not substituted, so today's consumers are unaffected.

## 6. Integrity checklist for any wireless firmware change

Before any wireless build is flashed, verify on the bench (serial console attached):
1. `grep` the diff: MAC filter still first in the callback; CSI record fields
   unchanged; CRC still computed over identical bytes; queue/drop pattern present.
2. Flash-read backup of the current image completed and manifest written
   (`backups/`, app partition 0x20000 only).
3. Boot with Wi-Fi association enabled: confirm sensing frames still received at
   20 Hz on the console for ≥ 10 min with zero drops before any UDP is enabled.
4. Only then enable telemetry and run the Phase 5 A/B protocol.
