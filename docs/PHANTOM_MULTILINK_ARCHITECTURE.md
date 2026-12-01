# PHANTOM multi-link architecture (four ESP32 nodes)

Date: 2026-12-01. Status: DESIGN + host-side implementation. No firmware from this
document is flashed; the deployed two-node builds stay on the boards until explicit
deployment approval. Hardware-dependent numbers (achievable rates, timing jitter,
collision rates) are marked MEASURE and are determined experimentally in the
Phase-10 protocol, never assumed.

Governing documents: `PHANTOM_WIRELESS_ARCHITECTURE.md`, `PHANTOM_CSI_INTEGRITY.md`,
`PHANTOM_WIRELESS_FIRMWARE.md` (invariant checklist this design extends).

## 1. Topologies

| ID | Name | Nodes | Directional links | Status |
|---|---|---|---|---|
| T1 | 1 TX + 3 RX | N1=TX, N2/N3/N4=RX | 3 (N1→N2, N1→N3, N1→N4) | **starting configuration** |
| T2 | 2 TX + 2 RX | N1/N2=TX, N3/N4=RX | 4 | after T1 acceptance |
| T3 | 4 coordinated transceivers | all TX+RX | 6 pairs × 2 directions = **12** | final investigation |

Node registry: N1..N4 bound to factory MACs at commission time (host-side
`nodes.json`, never compiled into firmware). Link ID = `(tx_node, rx_node)`;
the pair (N_i, N_j) with i<j gives 6 pairs, and each direction is an
independent CSI measurement because CSI is measured at the receiver.

Backward compatibility: T1 with N2 as the only active RX is byte-identical to
the current two-node system (same ESP-NOW payload layout, same CSI_B64 record
format, same collector). The current TX becomes N1; the current RX becomes N2.

## 2. Why ESP-NOW broadcast scales to 12 links

CSI is captured in the promiscuous RX callback for every ESP-NOW packet heard
from an accepted source MAC. One broadcast transmission therefore yields one
CSI sample *per receiving node*: with 4 transceivers, one packet from N1
produces links N1→N2, N1→N3, N1→N4 simultaneously. Twelve directional links
need only 4 scheduled transmitters, each heard by 3 receivers.

Consequences:

- **Cross-link time alignment is physical, not estimated**: samples from the
  same transmission share the TX sequence number; residual inter-RX skew is
  propagation + capture latency (sub-µs propagation, RX-side timestamping
  jitter MEASURE) — far tighter than any software sync.
- **Phase coherence across devices is NOT assumed** (directive): each RX has
  an independent oscillator/PLL. Cross-link *amplitude* relations are
  meaningful; cross-link *phase* relations are not, unless a future
  hardware-synchronized build proves otherwise. Same-device inter-carrier
  phase references (the existing `phase_adj` family) remain valid per link.

## 3. Coordinated transmission schedule (TDMA)

Goal: no two sensing nodes transmit simultaneously (collision avoidance on
the single sensing channel), while holding per-link rates.

- **Superframe**: 40 ms (25 Hz), divided into 4 slots of 10 ms. Node N_i owns
  slot i (i = 1..4). A node transmits only inside its own slot.
- **Epoch**: slots are derived from each node's free-running µs timer
  (`epoch_us = floor(device_us / 40000)`), seeded by the sync plane: the
  collector's PHS1 probe/reply (existing `sync.c`) gives host↔device offset;
  the collector distributes a **schedule epoch anchor** (host time of
  superframe zero) once at commission; nodes convert with their PHS1 offset.
  Residual inter-node schedule error ≈ PHS1 error (target ≤5 ms, §5 of
  CSI_INTEGRITY) < slot width 10 ms. MEASURE drift; the anchor is re-issued
  every 60 s if |drift| > 1 ms (EWMA drift from `ClockOffset`).
- **Packets per slot**: at HT20 MCS0_LGI a 250-byte ESP-NOW packet is ~0.4 ms
  on air (MEASURE). A 10 ms slot holds one sensing packet plus margin.
  Steady rate per TX = 25 pkt/s → **25 Hz per directional link** (all RX hear
  every slot). T1 (single TX) may use all 4 slots → 100 Hz for the N1→N*
  links, or stay at the historical 20 Hz (50 ms period) for byte-compatible
  pacing — configuration, not code.
- **Rate targets** (directive): 20 / 50 / 100 Hz per link are investigated by
  the rate-study protocol (MEASURE): slot width, packets-per-slot and
  superframe length are the knobs; the schedule table below covers them
  without code changes.

| Config | Superframe | Slots | Pkts/slot | Per-link rate |
|---|---|---|---|---|
| T1-compat | 50 ms | N1 uses all | 1 per 2.5 slot-equiv | 20 Hz (current) |
| T1-fast | 40 ms | N1 all 4 | 1 | 100 Hz (MEASURE max) |
| T2 | 40 ms | N1:1-2, N2:3-4 | 1 | 50 Hz |
| T3 | 40 ms | 1 each | 1 | 25 Hz × 12 links |
| T3-slow | 80 ms | 1 each | 1 | 12.5 Hz × 12 (fallback) |

## 4. Packet and record formats

**ESP-NOW sensing payload** (TX): keep `tx_seq` at byte offset 15 (the RX
firmware reads it there). Add at fixed offsets: byte 19 = node_id (1..4),
byte 20 = schedule epoch parity bit (detects schedule skew), bytes 21+ =
unchanged payload/random padding. Old RX firmware ignores the new bytes; new
firmware accepts payloads missing them as node_id=1 (legacy default).

**CSI record (RX → host)**: new `CSI_B64V2` line appends three columns to the
v1 layout: `tx_node,rx_node,link_id` (link_id = `N{tx}->N{rx}`), then the
same `crc32,data_b64` trailer (CRC covers all preceding text + payload, same
construction). The collector parses V1 lines as `(N1, that node's id)` — mixed
fleets work during migration.

**Quality indicators** (directive): per record we already carry rssi,
noise_floor, rate/mcs, first_word_invalid, CRC validity; per link the host
computes: achieved rate, sequence-gap histogram, duplicate count, RSSI
distribution, CSI amplitude sanity (zero/saturated carrier fraction), AGC/FFT
gain state where available. Missing-data mask conventions follow the Ph2
streams dataset (gaps > 0.5 s invalidated, never interpolated into measured
high-frequency content).

## 5. Clock alignment and packet matching

- Per-node `ClockOffset` (existing `phantom_wireless.ClockOffset`): EWMA
  host_ns − device_us plus drift; PHS1 probes tighten it on demand.
- **Packet matching**: the matcher keys on `(tx_node, tx_seq)`; each key
  collects up to one record per RX node. A match group is *complete* at 3
  records (T3) and *closed* after a timeout (default 500 ms) or when the next
  epoch starts. Output: matched groups (with per-link records) + orphan
  records (link heard only by a subset — normal under loss).
- Matching tolerance is not time-based at all (sequence-keyed), so clock
  error affects only the *display* timeline, not correctness of grouping.
- Link-loss accounting per TX sequence: expected RX set minus observed set,
  per epoch; reported in link-health records.

## 6. Fault tolerance (design commitments, exercised in tests with mock data)

- Missing node: schedule unchanged; its slot stays silent (no dynamic
  reallocation in v1 — determinism over utilization).
- Node rejoin: PHS1 resync, epoch anchor re-issue, health record marks the
  gap; acquisition keeps partial groups.
- Link dropout in models: inference accepts a link-mask vector; training uses
  link-dropout augmentation (NEW-G) so any subset of links is a valid input.
- Reposition detection: per-link background amplitude profile drift alarm
  (same statistic as the empty-room alignment study, Ph11) flags a moved
  node; calibration re-run is a guided action, not automatic.

## 7. Acceptance gates before any four-node claim

1. T1 byte-compat regression: current collector + current models unchanged
   on a 1 TX + 1 RX subset (test suite green).
2. Packet-matcher integration tests (mock nodes) green: grouping, loss
   accounting, orphan handling, clock-offset convergence.
3. Firmware pre-flash checklist from PHANTOM_WIRELESS_FIRMWARE.md §5,
   extended with the TDMA slot audit (logic analyzer on one TX's GPIO or
   ESP-NOW tx-callback timestamps) — physical, scheduled in the Phase-10
   protocol.
4. Rate study results recorded (MEASURE items closed) before per-link rate
   claims appear anywhere.

## 8. What this design deliberately does not do

- No ESP-NOW unicast per link (broadcast + promiscuous is strictly more
  efficient for one-to-many CSI).
- No clock discipline beyond PHS1 + EWMA (insufficient evidence that tighter
  sync changes any current feature; revisit if cross-link timing features
  prove useful in the offline cross-link study).
- No simultaneous transmissions "for capacity" (collisions destroy CSI
  integrity; the TDMA superframe is the whole point).
- No cross-device phase features (see §2).
