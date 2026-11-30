# PHANTOM distributed apartment sensing: multi-node architecture design

Date: 2026-11-30. Status: DESIGN (Phase 6 of the wireless transition). No hardware
beyond the existing two ESP32s is assumed; everything here is validated first on two
nodes (Phase 5) and scales by configuration. Localization and multi-room claims are
explicitly EXPERIMENTAL until measured per `docs/PHANTOM_WIFI_SPATIAL.md` and the
validation protocol.

## 1. Node model

Every node is the same hardware class (ESP32 + optional LD2410C radar + optional
aux sensors) and runs one firmware image with two orthogonal roles:

- **SENSOR role (always on):** reads its radar/aux peripherals and emits telemetry
  (UDP `PHW1` datagrams, `phantom_wireless.py`) with node id, sequence numbers,
  device timestamps, and health records.
- **CSI roles (per link schedule):** a node can be a CSI transmitter (ESP-NOW
  broadcast counter, custom link MAC) and/or a CSI receiver (promiscuous + CSI
  callback, MAC-filtered per link). Roles are configuration, not hardware.

Node registry (collector config, v1): node id = factory MAC; fields: static IP,
roles, room/zone label (operator-assigned), radar present, aux present, cohort.
Discovery is optional mDNS later; explicit registry first (reliable configuration
over convenience, per the Phase 2 decision).

## 2. The key broadcast property: one TX gives N-1 links for free

ESP-NOW sensing frames are broadcast. Every RX-role node in range captures CSI from
the SAME transmissions, MAC-filtered to the link's custom MAC. Therefore:

- 1 TX + K receivers = K simultaneous CSI links at 20 Hz total TX airtime (0.1%
  duty). No scheduling needed for one TX.
- M transmitters share one channel by **time slots** (TDMA): the collector's sync
  beacons carry a slot map; each TX sends only in its slot (e.g., 20 Hz within its
  own 100 ms/M sub-window, or round-robin epochs). Custom per-TX link MACs
  (`1a:00:00:00:00:0X`) let each receiver attribute CSI to the right link.
- Alternative channels per TX were rejected: a receiver's single radio listens on
  one channel; multi-channel would sacrifice whole links at every receiver.

Links with the current two nodes: TX(radar1) → RX(radar2) is link L1 today. With
roles extended, radar2-as-TX → radar1-as-RX adds the reverse link L2 (same physical
path, different antenna direction — worth having, not a new room path). True
multi-path coverage needs ≥3 nodes.

## 3. What multiple propagation paths buy (honest version)

From `docs/PHANTOM_WIFI_SPATIAL.md`: link-crossing detection on one link is
PLAUSIBLE (H5); zone classification is EXPERIMENTAL per-room; coordinates and
multi-person are NOT FEASIBLE on one link. With K links:

- **Coverage:** a person affects links whose paths they disturb; union of links
  covers zones no single link sees (blind-cell mitigation, capability 2 in
  `docs/PHANTOM_WIFI_CAPABILITIES.md`).
- **Room-level occupancy:** per-link occupied/empty decisions fused per room
  (links assigned to rooms by the registry). Majority with quality weighting;
  disagreement surfaced, never hidden (fusionq-01 machinery generalizes).
- **Coarse zone classification:** the SET of disturbed links localizes to the
  intersection of their coverage zones — room-granular at best with 3-4 nodes.
- **Movement between rooms:** ordered link-disturbance events suggest a trajectory
  (A-links quiet → B-links disturbed). EXPERIMENTAL; requires the measured-crossing
  protocol (E4) per link first.
- **Not claimed:** coordinates, room-level accuracy numbers, multi-person counting.

## 4. Signal processing and fusion architecture

Per link, the existing single-link pipeline runs unchanged (phantom_csi_reps
representations → features → per-link CSI-only decision where validated). Fusion
layers:

1. **Per-link quality:** rate, gap fraction, phase coherence, environmental-change
   state (envintel-01 detectors per link). Degraded links degrade to UNKNOWN and
   drop out of fusion rather than voting badly (UNKNOWN-never-EMPTY preserved).
2. **Link fusion → room decision:** weighted by link quality; deployed radar fusion
   remains the decision source wherever radar coverage exists; CSI links extend
   coverage, they do not replace validated radar rooms.
3. **Cross-room consistency:** tracker (temporal-01's deployed tracker) operates on
   the fused apartment state; room-transition hysteresis per the temporal study
   (no fast paths — temporal-01 answered coexistence NO).

Trained models: current CSI experts are single-link models trained in one room.
Per-link/per-room adaptation uses the adapt-01 machinery (per-environment profiles,
operator-confirmed empty references per room). Multi-link learned fusion is future
work gated on labeled data (same adoption rule as everything else).

## 5. Calibration profiles

Per environment AND per link: empty-room references (adapt-01), per-link thresholds,
gain baselines. The Studio empty-room reference flow generalizes to "calibrate
room R": all links assigned to R capture reference windows simultaneously (the
operator empties one room, not the apartment). Drift monitoring per link from
envintel-01; recalibration triggers per link, never global resets.

## 6. Health and degradation

Per-node health records (PHANTOM_NODE_HEALTH): heap free/high-water, task
high-water marks, queue drops, Wi-Fi RSSI, association uptime, telemetry seq gaps,
per-link CSI gap fraction. Collector aggregates: node fresh/stale/disconnected,
link active/degraded/down. Graceful degradation: a dead node removes its links and
its radar from fusion; the rest of the apartment keeps deciding; Studio shows the
degraded topology (Phase 7). Automatic reconnection is node-side (association
watchdog) and collector-side (registry keepalive), mirroring today's serial
auto-reconnect segments.

## 7. Data and compute budget at N nodes

Telemetry: ~96 kbps CSI + ~3 kbps radar/aux per CSI-RX node; TX-only nodes ~1 kbps.
N=6 nodes ≈ 0.4 Mbps worst case — trivial for the LAN and for a Raspberry Pi 5
collector (pi5bench-01: full decision tick 36 ms Mac-measured, ESTIMATE 180-290 ms
Pi; per-link pipelines scale linearly, N=4 fits the 0.4 s hop with margin; N>6
needs a per-link cost re-measure). Journals stay per-node hash-chained
events.jsonl; acquisition budget monitoring (phantom_monitor) extends to per-node
directories.

## 8. Scaling steps (validated in order)

1. Two nodes wireless (Phase 5 acceptance, docs/PHANTOM_CSI_INTEGRITY.md §4).
2. Reverse link L2 on the same two nodes (TDMA not needed; separate link MACs).
3. Third node (first true multi-path link; $5-class hardware, not assumed today).
4. TDMA for ≥2 TX roles; zone classification experiment per PHANTOM_WIFI_SPATIAL.md.
5. Room-level fusion live in Studio (Phase 7 surfaces; decisions stay
   radar-anchored until CSI links pass the same pre-registered rules as always).
