# PHANTOM wireless transition: laptop network compatibility (Phase 2 investigation)

Date: 2026-11-30. Status: MEASURED FACTS + DECISION TREE. Read-only inspection of the
laptop's network; no changes made; no credentials requested or stored.

## 1. Measured facts (this laptop, right now)

- Interface en0, Wi-Fi associated to the home network (SSID/BSSID redacted by macOS
  privacy) on **5 GHz channel 132, 802.11ac 40 MHz**, WPA2 Personal, signal −64 dBm.
- IPv4: DHCP `10.76.135.244`, netmask `255.255.255.192` (**/26, 64 addresses**),
  router `10.76.135.193`. Router ARP verification flag false.
- 2.4 GHz neighborhood scan: visible networks on channels **11 (×5), 8 (×2), 6 (×1)**,
  802.11b/g/n(/ax). Channel 11 is the most crowded; channel 1 was not observed in
  this scan.

## 2. Implications for the ESP32 nodes

1. **Band.** ESP32 is 2.4 GHz-only; the laptop's own association is 5 GHz. That is
   fine: a dual-band router bridges both bands into one LAN, so nodes on 2.4 GHz can
   reach the laptop on 5 GHz at Layer 3. The nodes never talk to the laptop at Layer 2.
2. **Channel compatibility with the CSI link.** The dedicated ESP-NOW sensing link is
   fixed on 2.4 GHz **channel 11**. When a node associates to an AP, its radio follows
   the AP's channel, so the AP's 2.4 GHz channel MUST equal the sensing channel:
   - If the home 2.4 GHz network is on **channel 11** (plausible — it is the most
     common channel in the scan): channel unity is free; sensing link unchanged.
   - If it is on another channel: the sensing link moves to that channel (one
     `#define` per node, both ends together; verified by the bench checklist). The
     ESP32 provisioning step scans and reports the SSID's actual channel, so this is
     measured, not guessed.
3. **Client isolation risk.** The /26 subnet with a .193 router is consistent with an
   apartment/building-managed or ISP-gateway network. Such networks sometimes enable
   **AP client isolation**, which would silently block ESP32→laptop UDP. This cannot
   be proven from the laptop side; it is tested empirically at deployment (one UDP
   round-trip from a node; 30 seconds, definitive). If isolation is present, the
   fallback is a private AP (§4).
4. **Laptop IP changes.** The laptop address is DHCP on a small subnet; it can change
   across leases. v1 design stores the collector IP in node NVS at provisioning; if
   the laptop IP changes, re-provisioning is one serial command per node. Upgrade
   path (post-v1): collector-side mDNS advertisement so nodes resolve
   `phantom-collector.local` regardless of IP (Bonjour is native on this Mac; no
   router admin needed). Router DHCP reservation needs router admin access, which may
   not exist here.
5. **Discovery/reconnection.** v1: static registry (MAC ↔ IP) + node-side association
   watchdog with backoff + collector-side freshness monitoring (all implemented).
   mDNS node discovery is a deliberate later upgrade; reliable static configuration
   comes first.

## 3. What the nodes need from the network (minimal)

- 2.4 GHz WPA2-PSK association (nodes support WPA2; WPA3-only or enterprise/802.1X
  would NOT work — the current network is WPA2 Personal, compatible).
- No client isolation between nodes and the laptop (tested empirically at deploy).
- UDP port 8790 reachable on the laptop (bind 0.0.0.0; macOS firewall may prompt —
  allow python3 once).
- Nothing else: no internet access, no cloud, no router configuration.

## 4. Private-AP fallback and the Pi 5 path

If the empirical test shows client isolation (or the home 2.4 GHz cannot coexist with
channel 11 and re-channeling is undesirable), the recommended architecture is a
**private sensor LAN**: a dedicated 2.4 GHz AP on channel 11 (travel router class,
~$20-30) or — the strategic option — the **Raspberry Pi 5 as hostapd AP + collector**
(channel 11 fixed, DHCP for nodes, collector co-located so no client-isolation or
laptop-IP issues ever arise; the laptop reaches Studio over the existing network).
This matches the stated goal of the Pi eventually replacing the laptop as the
acquisition host. Not required for the first deployment if the empirical tests pass.

## 5. Deployment-time empirical checks (built into the readiness report)

1. Provisioning sketch on each node scans for the SSID → prints RSSI and **channel**
   over USB serial (verifies 2.4 GHz presence and the channel-unity question).
2. Node associates, sends 30 s of PHW1 datagrams to the laptop collector →
   confirms UDP reachability (client-isolation test) and measures loss.
3. Only then does the A/B validation protocol (phantom_ab_validation) run.

## 6. Credential handling (unchanged policy)

Wi-Fi credentials are requested only at deployment, entered locally, provisioned to
node NVS over USB serial, and never committed to the repository or logged. The
collector's datagram PSK likewise comes from the environment, never the repo.
