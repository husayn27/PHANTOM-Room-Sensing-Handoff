# PHANTOM wireless firmware: experimental build design (pre-implementation)

Date: 2026-11-30. Status: DESIGN ONLY. Nothing flashed; the deployed builds stay on
the boards until you approve deployment. This document defines exactly what changes
in each node's firmware, how every CSI-integrity invariant is preserved, and what
you will physically need to do when the build is ready. Implementation begins only
after the host collector (Phase 4) is proven against a simulated wireless node.

Governing documents: `docs/PHANTOM_WIRELESS_ARCHITECTURE.md` (audit, channel plan),
`docs/PHANTOM_CSI_INTEGRITY.md` (invariants + acceptance thresholds),
`docs/PHANTOM_DISTRIBUTED_ARCHITECTURE.md` (roles, scaling).

## 1. New firmware projects

New sibling projects (the deployed `csi-rate-study-v1` trees stay untouched):
`firmware-experiments/wireless-telemetry-v1/tx` and `.../rx`, forked from the
deployed sources. Cohort labels: `tx-wireless-v1`, `rx-wireless-v1` (journals keep
cohort provenance; the old cohorts remain the rollback labels).

Both nodes get the same new components (one shared C file each concern):

1. **`wifi_link.c/h` — infrastructure association.**
   - STA associates to the sensor SSID (WPA2-PSK), credentials from NVS keys
     `phantom/ssid`, `phantom/pass` (provisioned once over USB serial at the bench;
     never compiled into the repo, never logged).
   - Static IP (registry address), fixed channel == sensing channel (11 today),
     `WIFI_PS_NONE`, roaming/scanning off, PMF off (LAN), IPv4 only.
   - Association watchdog task: on disconnect, retry with backoff (1/2/5/10/30 s
     capped), emit `PHANTOM_LINK_FAULT,<state>` records; never reboot-loop.
2. **`telemetry.c/h` — UDP data plane (mirrors the csi_serial pattern).**
   - Every line record that today goes to the UART queue (`CSI_B64`,
     `PHANTOM_UART_V1`, `PHANTOM_AUX_V1`, faults) is additionally queued to a
     bounded telemetry queue (depth 16, 2 KiB slots) by the same call sites.
   - A low-priority telemetry task (priority below the CSI writer) batches up to
     ~1200 bytes of queued lines into one PHW1 datagram (header: magic, version,
     node factory MAC, payload seq, device µs, record count, HMAC-SHA256-12 over
     the PSK) and sends to the collector address (NVS `phantom/collector_ip`,
     port `phantom/collector_port`, default 8790).
   - Queue overflow increments a drop counter reported in health records — drops
     are visible, never silent. UART console output is unchanged (fallback +
     debug), so a serial run and a wireless run can even be compared live.
3. **`sync.c/h` — clock-sync beacons + health.**
   - Every 5 s, emit a `PHANTOM_NODE_HEALTH,<seq>,<device_us>,<uptime_s>,
     <heap_free>,<heap_min>,<rssi>,<assoc_uptime_s>,<telemetry_drops>,
     <csi_drops>,<uart_faults>` record through both paths.
   - Answer collector sync probes: UDP `PHS1,<t0_host_ns>` → immediate reply
     `PHS1,<t0_host_ns>,<device_us>` (round-trip offset estimation, target
     ≤5 ms error per docs/PHANTOM_CSI_INTEGRITY.md §5).
4. **Node config block (sdkconfig/NVS).** Node role string, link MAC assignments,
   collector address. No control listeners in v1 beyond the sync reply; nothing
   else accepts inbound traffic.

## 2. Per-node deltas from the deployed firmware

**TX (`tx-wireless-v1`):** app_main gains wifi_link + telemetry + sync start after
the existing init. The ESP-NOW sensing loop is byte-identical (same custom MAC,
same channel, same 20 Hz deadline pacing). Radar bridge records flow to both UART
and the telemetry queue (one-line change at the existing printf call site, through
a shared `emit_line()` helper).

**RX (`rx-wireless-v1`):** same additions. The CSI callback keeps the MAC filter
first and stays non-blocking: the callback still only queues to the existing
csi_serial queue; `emit_line()` is called from the WRITER task (not the callback),
so telemetry can never delay CSI handling. CSI_B64 record content byte-identical.
Association adds AP traffic the promiscuous receiver hears; the MAC filter rejects
it in the callback as today (measured overhead is a Phase 5 acceptance item).

## 3. Invariant compliance checklist (maps to PHANTOM_CSI_INTEGRITY.md §1)

| Invariant | How this design keeps it |
|---|---|
| Dedicated ESP-NOW link | sensing TX loop untouched; channel fixed |
| MAC filter first | untouched, first statement of callback |
| Record content | same formatting code path feeds both UART and UDP |
| Non-blocking callback, visible drops | telemetry queued from writer task; drop counters in health |
| Channel unity | association channel == sensing channel (11) |
| Pacing semantics | deadline loop untouched, PS off |

Forbidden-list compliance: UDP only on data path; no scans/roaming; no rate change
above 20 Hz before acceptance; no power-save; no router-traffic CSI.

## 4. What you will physically need to do (when notified the build is ready)

1. Decide the sensor network: reuse your home Wi-Fi (its 2.4 GHz channel must be
   fixed — I will tell you the channel the nodes must use; if your AP is not on
   channel 11, I will rebuild the sensing link to your AP's channel instead), or
   plug in a dedicated 2.4 GHz AP for the sensors (recommended longer-term).
2. Bring the laptop near the boards; plug each board in over USB once for:
   flashing the new app partition (0x20000 only), provisioning SSID/password and
   the collector address into NVS (one serial command each), and watching a
   10-minute bench soak on the serial console (integrity checklist step 3).
3. Place the nodes where you want them (power only; no data cables).
4. Nothing else changes on the laptop: the collector gains a UDP mode; serial
   stays as fallback. Rollback is one esptool command per node from
   `backups/bedroom-wireless-transition-20261130/manifest.json`.

## 5. Pre-flash verification plan (all before you are asked to touch hardware)

- Host: simulated wireless node (Python sender replaying recorded journals through
  phantom_wireless) drives the Phase 4 collector end-to-end; journals diff-clean
  against the serial original.
- Firmware: builds cleanly for both targets; `grep`-level invariant checklist
  (PHANTOM_CSI_INTEGRITY.md §6) passes; sizes/RAM budget reported.
- Only then: this document's section 4 goes out as the deployment notice.
