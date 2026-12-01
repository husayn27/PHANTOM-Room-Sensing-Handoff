# PHANTOM network decision — operating without router control (2026-11-30)

Constraint (user directive): PHANTOM must operate without any control over the
apartment Wi-Fi infrastructure. No admin access, no channel changes, no
isolation toggles, no DHCP reservations, no static IPs on the apartment
network. Goal: verified USB-free operation regardless of infrastructure
control, using hardware already owned.

Two paths, evaluated in order. Path A uses the apartment network read-only.
Path B is a private AP hosted by the TX node (user-proposed fallback). Both
preserve the 20 Hz sensing configuration, trained models, calibration,
firmware checkpoints, collector, PHW1 authentication, and Studio.

## 1. Path A — apartment network feasibility (verification matrix)

All tests use the already-built, review-passed STA firmware
(`firmware-experiments/wireless-telemetry-v1`, commit 2c039a7; images hashed
in `backups/wireless-deploy-20261130/manifest.json`). DHCP only — the NVS
CSVs deliberately omit `ip`/`gw`/`netmask`, so the firmware runs its DHCP
client path (code-reviewed in `wifi_link.c`). Every failure mode is safe:
sensing is never affected by association state; the nodes stay USB-attached
during the A/B so UART health is visible alongside UDP.

| # | Verification item | Known now (read-only) | Empirical test | Pass signal | Fail means |
|---|---|---|---|---|---|
| 1 | 2.4 GHz on channel 11 | **RESOLVED 2026-11-30 by authorized on-device scan** (temporary scanner on TX, checkpoint restored + `verify_flash` digest match after): the apartment is a WhiteSky managed multi-tenant plant; `WhiteSky-MonarchHeights` (WPA2-PSK) broadcasts on **2.4 GHz ch 11** at -53 and -61 dBm (also ch 1/6 from other APs; ch-11-restricted association locks to the ch-11 APs, preserving channel unity). OPEN `WhiteSky-PublicWiFi` also on ch 11 (-53) | TX boots; firmware scan is restricted to ch 11 | `PHANTOM_NODE_HEALTH` shows `rssi` + rising `assoc_uptime_s`; no `PHANTOM_LINK_FAULT` | Apartment 2.4 GHz is not on ch 11 → Path B |
| 2 | ESP32 association | Security is WPA2 Personal = firmware threshold `WIFI_AUTH_WPA2_PSK` | Same boot | `GOT_IP` + health | Auth/handshake failure → Path B |
| 3 | ESP32 ↔ MacBook across bands | Dual-band gateways bridge 2.4↔5 GHz at L2/L3 by default (measured facts in `PHANTOM_NETWORK_COMPATIBILITY.md`) | Collector receives PHW1 datagrams | `wireless_receipt` journal events at expected rates | Cross-band path broken → Path B |
| 4 | Client isolation | /26 subnet = ISP-managed gateway, and the scan confirms a **managed multi-tenant plant** (WhiteSky) — the environment where client isolation is most commonly enabled; this is the dominant Path A risk | Same UDP test, but decisive: nodes stay on USB, so UART health shows `associated, telemetry_drops=0` while the collector receives **nothing** | Datagrams arrive | Isolation confirmed (associated but silent) → Path B |
| 5 | DHCP instead of static | Firmware DHCP path code-reviewed; CSVs omit static keys; laptop itself is DHCP (.244) | Association boot | `GOT_IP` event, health beacons | No lease → Path B |
| 6 | Automatic reconnection | Watchdog implemented and reviewed: backoff 1/2/5/10/30 s capped, emits `PHANTOM_LINK_FAULT`, never reboots, never erases NVS | Power-cycle a node during the stability phase | Re-association + stream resumption with no collector restart | Path B or firmware fix |

Item 1 is the only real uncertainty and it resolves itself at first boot:
fail-closed, zero side effects. Items 3+4 are one single observation
(UDP arrives or not) with UART health as the discriminant.

## 1b. Path A bench results (2026-11-30, decisive)

Flashed TX with `wireless-telemetry-v1` (+ two bench-found fixes, commits
f7b709b / 4922f50) and observed 4+ minutes of operation:

| Item | Result |
|---|---|
| 2.4 GHz ch 11 | **PASS** — `wifi:connected with WhiteSky-MonarchHeights, aid=1, channel 11, BW20` on the first attempt, every boot |
| Association | **PASS** — stable, zero `PHANTOM_LINK_FAULT` after fixes |
| Sensing preserved | **PASS** — 0 ESP-NOW errors once associated; health beacons clean; 0 panics |
| DHCP | **FAIL** — no lease after 4+ minutes, with the custom sensing MAC *and* with the factory MAC (LAA-refusal hypothesis refuted by direct test). Network associates unregistered devices at L2 but never answers DHCP DISCOVER |
| Client isolation | Untestable — moot, no L3 at all |
| Reconnection | **PASS** — watchdog behaved; association stable |

Two firmware bugs were found and fixed by the bench process (the phased
deployment worked as designed): (1) default STA netif created after
`esp_wifi_start()` missed `STA_START` → lwIP never initialized → first RX
frame crashed the CPU (InstrFetchProhibited, symbolized) and DHCP could never
start — fixed by driving `esp_netif_action_start` manually at creation;
(2) `sta.channel=11` is a scan *hint*, not a restriction, and forcing
`esp_wifi_set_channel(11)` on a live link desynced the STA (flapping) and
killed every ESP-NOW send — fixed by refusing wrong-channel APs at CONNECTED
(disconnect + watchdog retry) instead of re-channeling a live link.

**Path A blocker**: WhiteSky requires per-device registration for L3 service.
This is not fixable firmware-side. Unblock options: (a) the resident
device-registration portal (if the user's WhiteSky account offers one — this
is a resident feature, not router admin); note the TX associates with the
custom LAA sensing MAC `1a:00:00:00:00:00`, so if the portal rejects LAA
addresses the sensing MAC must move to the TX factory MAC on both firmwares
(bounded change: filter constant only; channel/pacing/records/callback
untouched, A/B re-validates). Or (b) Path B, which needs nothing from
WhiteSky at all.

## 2. Path B — PHANTOM-LOCAL private AP (fallback architecture)

Topology: **TX hosts** a WPA2-PSK SoftAP `PHANTOM-LOCAL` on channel 11
(ESP32 SoftAP default: AP IP 192.168.4.1, DHCP pool from 192.168.4.2,
≥4 stations). RX associates as STA. Laptop joins the same SSID. Both nodes
send PHW1 UDP telemetry to the laptop. TX hosts (not RX) because the RX runs
the sensing-critical promiscuous CSI callback and the TX has the idle headroom.

### CSI-compatibility verification (required before implementation)

- **C1 — channel unity, TX.** The SoftAP fixes the radio on ch 11; ESP-NOW
  broadcast shares that channel (ESP-IDF supports ESP-NOW over the AP
  interface, `WIFI_MODE_APSTA`). Same channel the sensing link uses today,
  so the CSI RF path is unchanged.
- **C2 — channel unity, RX.** Identical to the current STA design
  (associate on ch 11, ESP-NOW on ch 11); RX firmware is the *same image*
  already built for Path A — only NVS credentials differ.
- **C3 — distinguishability.** CSI sensing frames are ESP-NOW action frames
  from the custom MAC `1a:00:00:00:00:00`, and the RX callback MAC-filters
  first (integrity invariant 1). AP beacons, UDP telemetry, and laptop
  traffic all fail that filter. **Implementation constraint:** the AP's BSSID
  must differ from the custom sensing MAC — the AP interface keeps the
  factory MAC; otherwise 10 Hz beacons would pass the CSI filter.
- **C4 — callback load.** Beacons (~10 Hz) plus AP data frames add callback
  firings on RX; the filter early-return is a 6-byte compare. Any overload is
  visible in the `csi_drops` health counter and the A/B gap threshold
  (≤1.5× control) catches degradation.
- **C5 — airtime.** Beacons ~10×100 B/s + telemetry ≤5×1.3 KB/s + ESP-NOW
  20×~250 B/s ≈ well under 2% of 54 Mbps — inside the 5% budget from
  `PHANTOM_WIRELESS_ARCHITECTURE.md`.
- **C6 — TX resources.** Static DRAM 18.3%, IRAM 76.7%; SoftAP + DHCP server
  add ~40 KB DRAM. Verified at build time; heap beacons confirm at runtime.
- **C7 — pacing/records.** TX pacing loop and RX callback sources are
  byte-identical to deployed (reviewed); AP mode is additive in `wifi_link`
  only. Same six-invariant review + independent rebuild gate before flash.
- **C8 — clock sync.** PHS1 probes target node IPs learned from received
  datagram source addresses — works on the AP subnet unchanged.
- **C9 — laptop IP determinism.** ESP32 DHCP assigns .2, .3… in join order,
  a race. Resolution: the laptop sets a **manual address 192.168.4.10/24 on
  the PHANTOM-LOCAL network only** — this is our own private subnet, so the
  "no arbitrary static IPs" rule (which protects the apartment network) does
  not apply; it is user-controlled and reversible. NVS `collector_ip` =
  192.168.4.10. (Subnet-broadcast telemetry is the no-laptop-config
  alternative; manual IP is deterministic and needs no firmware change.)
- **C10 — security.** WPA2-PSK AP passphrase (in TX NVS; also stored in the
  local-only `psk.env` for the user to join the laptop) plus the existing
  PHW1 HMAC-SHA256. Two layers, no internet exposure.

Firmware work: `wifi_link` gains an AP-host mode on the TX tree only
(NVS `ap_mode=1` + `ap_ssid`/`ap_pass`, DHCP server on). RX image is
unchanged. Recovery is the verified checkpoint restore; the deployed
firmware ignores the NVS `phantom` namespace, so rollback is byte-exact.

### The internet tradeoff (honest)

On PHANTOM-LOCAL the laptop has **no internet** — the sensing net is
routerless by design. Studio is localhost and unaffected; the Factory chat
session *is* affected while connected. Runbook sequencing puts the laptop
network switch **last**, with the verification steps printed in advance; the
user flips between networks to report. The Pi 5 path (below) removes this
tradeoff permanently.

**Update (deployed 2026-11-30):** the no-internet cost is *removed* when the
laptop's internet comes over a second interface — the deployment uses iPhone
USB tethering (`en7`), placed first in the macOS service order so the
default route never touches Wi-Fi. Internet + PHANTOM-LOCAL are simultaneous.

## 2b. Path B deployment verdict (2026-11-30, ACCEPT)

Deployed and validated end-to-end:

- TX hosts the AP (`wifi:mode sta+softAP`, AP MAC factory+1, sensing MAC
  `1a:00:...` unchanged); DHCPS at 192.168.4.1; RX leases 192.168.4.2, rssi
  -56..-61 dBm; laptop at manual 192.168.4.10. All five streams arrive over
  PHW1 UDP: radar1 ~10.0 Hz, radar2 ~10.0 Hz, CSI ~19.8-20 Hz (CSI_B64),
  accel+light ~10 Hz, health 5 s.
- Two firmware bugs found only at live bring-up, both fixed and committed:
  the netif-after-start replay must re-post the start *event* (the default
  handler's `wifi_start` also registers the rxcb and netstack buffer
  callbacks; calling `esp_netif_action_start` alone left the AP's DHCP
  server deaf — stations associated, no leases), and `telemetry_enqueue`'s
  2052-byte stack slot overflowed `csi_writer`'s 4096-byte stack on first
  activation (heap-allocated now; telemetry task buffers static).
- A/B harness vs the USB-serial baseline: **ACCEPT** — CSI 19.84 Hz, gap
  fraction 0.78% (control 1.05%), CRC failures 0, phase coherence 0.9958
  (control 0.9888), radar/aux 10.000 Hz, drops 0, latency p95 3.3 ms.
  UDP datagram loss 0 over the first soak; RX reboot recovery < 20 s.
- CSI integrity invariants hold: callback + pacing untouched, channel unity
  (AP, ESP-NOW peer, set_channel all 11), MAC filter unaffected (beacon
  BSSID is the factory+1 AP MAC), records schema stable (rssi honestly NA
  on the AP host).
- Deployment artifacts + collector command: `backups/wireless-pathb-20261130/manifest.json`.

## 3. Pi 5 evolution path (investigated, not built today)

- Pi 5 hosts PHANTOM-LOCAL with `hostapd` on its Wi-Fi (ch 11) and keeps
  internet via **Ethernet** (preferred) or a **USB Wi-Fi dongle** — the Pi's
  single radio cannot run AP on ch 11 while its STA side rides an arbitrary
  apartment channel (same channel-unity constraint), so a second interface
  is required for simultaneous internet.
- Pi runs the collector + Studio (bench: tick 180–290 ms estimated on Pi 5
  vs the 0.4 s budget, `ea428a3`); the laptop browses Studio over whichever
  network it likes and keeps internet throughout.
- ESP32s stay pure sensors with the *current* STA firmware, pointed at the
  Pi's AP — no further firmware work.
- This is the target topology for apartment-wide distribution
  (`PHANTOM_DISTRIBUTED_ARCHITECTURE.md`); the ESP32-AP of Path B is its
  zero-new-hardware bridge.

## 4. Recommendation

Run **Path A first**: it reuses the reviewed firmware unchanged, takes one
flash cycle, and empirically answers all six verification items. Any failure
auto-escalates to Path B, whose design is fully specified and
CSI-compatibility-verified above. Gate both on user confirmation.
