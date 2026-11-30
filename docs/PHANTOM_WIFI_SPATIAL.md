# PHANTOM Wi-Fi spatial sensing feasibility (single link, and what more hardware would buy)

Status: FEASIBILITY ASSESSMENT, 2026-11-30 (cycle 3, Phase 11). No new measurements
here; this document reasons from the deployed hardware geometry and the measured
signal properties in `experiments/wifi-research/20261130-csi20-01/REPORT.md` and
`20261130-adapt-01/REPORT.md`. Nothing below is a localization claim; no
coordinates are generated, and radar-derived positions are never relabeled as
Wi-Fi localization.

## 1. The hardware geometry (what we actually measure)

- One fixed TX-RX Wi-Fi link: TX "radar1" node, RX "radar2" node, single antenna
  each side, 2.4 GHz HT20 (wavelength ~12.5 cm).
- Per packet: 56 logged HT-LTF subcarrier amplitudes + full signed I/Q (usable
  sanitized phase, coherence 0.999 measured), 20 Hz, RSSI pinned (~constant).
- One link produces one scalar time series per subcarrier. There is no antenna
  array (no AoA), no second link (no multilateration), and 20 MHz bandwidth
  limits direct time-of-flight resolution to ~15 m — useless for ranging in a
  bedroom.

## 2. What a single link can physically support

**Transverse motion near the link line (link crossing).** A person crossing the
TX-RX line perturbs the dominant propagation paths most strongly near the link
midpoint, where successive Fresnel zones alternate constructive/destructive
interference over decimeter-scale displacements. This produces a characteristic
burst in amplitude variance, subcarrier correlation change, and phase activity.
Assessment: PLAUSIBLE with current hardware; the natural product is a binary
"link crossed" event, not a position. Requires a short labeled crossing trial
(see `PHANTOM_WIFI_VALIDATION_PROTOCOL.md`, experiment 8) — currently NOT
MEASURED.

**Coarse zone classification (2-3 zones, same room).** Position-dependent CSI
signatures exist (the full multipath pattern depends on where the person is),
and per-room training is the same methodology as the deployed CSI expert. But a
single link's signature is an integral over all paths: many positions map to
similar signatures, separability degrades far from the link line, and
adapt-01's evidence (room-absolute var/phase shifts, threshold non-transfer)
says per-room retraining would be mandatory and cross-day stability unproven.
Assessment: EXPERIMENTAL at best, per-room labels required, no evidence yet.
NOT MEASURED.

**Direction of motion (along vs across the link).** A single scalar link cannot
sign sense or separate radial from transverse displacement robustly; both move
energy into the same low-Doppler band that csi20-01 found dominant. Assessment:
NOT FEASIBLE to a defensible standard on one link.

**Localization / coordinates / multi-person.** NOT FEASIBLE on this hardware.
One scalar link with no array and 20 MHz bandwidth provides none of the
geometric constraints localization requires. Any system showing coordinates
needs either an antenna array (AoA) or >=3-4 spatially separated links. We will
not display inferred coordinates.

## 3. What additional inexpensive hardware would buy

The cheapest spatial upgrade exploits a CSI fact we already use: CSI is a
property of a TX-RX pair, so **one TX can be heard by many RX nodes, each
forming an independent link**. Proposed architecture (NOT currently available):

- 3 additional ESP32 RX nodes (~$10-15 each, USB power) running the existing
  esp-csi receiver component with the compact b64 format (no TX firmware change;
  RX firmware identical to the deployed RX).
- Placement: RX nodes arranged so the three new links cross the bedroom at
  different angles and heights (e.g., door diagonal, bed line, window line),
  complementing the existing radar1-radar2 line.
- Host: collector demultiplexes by receiver MAC; per-link streams are
  independent (no RF synchronization needed; host timestamps align within the
  ~50 ms packet quantum).
- What 4 links enable that 1 cannot: per-link crossing events (which link, in
  what order) give gross movement direction; per-link motion signatures give a
  4-feature spatial fingerprint per window — enough for coarse zone
  classification (4-6 zones) and for detecting motion in radar blind spots
  (behind furniture, outside the mmWave FOV) with per-link coverage maps.
- Cost estimate: $30-45 hardware + one evening of placement/calibration per
  room. This is the documented upgrade path; nothing in cycle 3 assumes it.

## 4. Near-term plan

1. Validate single-link crossing detection (labeled, minutes; protocol
   experiment 8) — the only spatial capability the current hardware plausibly
   supports.
2. If crossing validates, a 2-zone (bed side vs door side) exploratory trial
   with per-room labels; reported honestly against the adapt-01 caveats.
3. Multi-link only if (1)-(2) show signal and the user approves ~$40 of nodes.
