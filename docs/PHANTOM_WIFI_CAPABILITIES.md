# PHANTOM Wi-Fi capabilities: feasibility on the current hardware

Status: ASSESSMENT ONLY. No new measurements were taken for this document. Every number
quoted is from an existing artifact (path cited); everything else is labeled ESTIMATE,
UNMEASURED, or NOT FEASIBLE. Nothing here changes deployed firmware, models, or thresholds.

Last updated: 2026-11-30.

## Current setup (facts)

- Hardware: 2x ESP32. TX node (radar1, mmWave + Wi-Fi CSI transmitter, MAC `30:76:f5:94:40:f8`);
  RX node (radar2, mmWave + CSI log + ADXL345 + TEMT6000, MAC `e0:8c:fe:e6:79:d0`).
  Both single-antenna boards.
- Adopted CSI configuration (Phase 2 rate study decision, 2026-11-29): **20 Hz compact
  base64 @ 115200 baud**, adopted after a 30.6 min sustained soak with 0.13–0.37% loss,
  0 corruption, 0 firmware queue drops, serial utilization 0.82, p99 excess latency
  3.1–7.6 ms (`experiments/wifi-research/rate-study-04-sustained-20hz/results.json`).
  Documented fallback: 10 Hz (same RX firmware), because 18% link headroom is thin.
- Wire format carries the **full 256-byte signed I/Q payload** (`csi_packet.py`,
  `compact_row()`): base64 of the raw interleaved I/Q bytes with CRC32. `decode()`
  derives a 4-carrier amplitude set (carriers -20, -10, 10, 20) plus the 56-subcarrier
  amplitude spectrum (`csi_metrics.spectrum`). **Raw I/Q therefore survives the link at
  20 Hz** — the earlier "amplitude-only" concern is resolved at the transport level.
  Caveat: phase is single-antenna (no shared phase reference), sanitized only per-packet
  (linear slope + offset removed), and **no deployed or candidate model currently uses
  phase**; run-03's phase feature group (rf_only_phase) scored 0.657 macro F1, below the
  deployed RF (`experiments/wifi-research/20261129-run-03/REPORT.md`).
- Deployed inference: sklearn RandomForest experts (csi1, radar1, radar2,
  `experiments/phase8-adaptive-20261128/run-01/models/final/*.joblib`, 48–56 KB each) plus
  rule-based adaptive fusion in `phantom_adaptive.py`. Deployed fused macro F1 1.000
  within-session (54 windows, 9 trials, one room/participant; degenerate CIs at ceiling);
  CSI-only 0.773 [0.489, 0.923]
  (`experiments/wifi-research/20261129-ablation-01/REPORT.md`).
- Live CSI expert input is decimated to the 5 Hz training rate
  (`phantom_adaptive.at_training_rate()`); the 20 Hz stream feeds live metrics/displays.
- Class set today: EMPTY / STATIONARY / WALKING. Windows: 4 s causal, 0.4 s hop.

## Verdict summary

| # | Capability | Verdict (current setup) |
|---|---|---|
| 1 | Independent Wi-Fi occupancy/motion | EXPERIMENTAL (measured, not adopted) |
| 2 | Motion outside radar coverage | EXPERIMENTAL (mechanism exists; direct evidence not yet collected) |
| 3 | NLOS motion within an authorized room | FEASIBLE to demonstrate (single link, in-room NLOS only) |
| 4 | Environmental change detection | EXPERIMENTAL (metric exists; pooled reference is drift-dominated) |
| 5 | Coarse spatial zone classification | NOT FEASIBLE from Wi-Fi alone on this hardware |
| 6 | Multi-person detection | NOT FEASIBLE today; NOT MEASURED |
| 7 | Fine-grained activity recognition | EXPERIMENTAL (more classes need more labeled data, not new hardware) |
| 8 | Gesture recognition | EXPERIMENTAL, weak; 20 Hz Nyquist admits it, amplitude features and windowing argue against it |
| 9 | Contactless breathing detection | UNVERIFIED / EXPERIMENTAL; in-Nyquist but SNR unmeasured |
| 10 | Multiple independent Wi-Fi links | FEASIBLE with more hardware (est. $10–15 per added node); not supported by current decoder/firmware |

---

## 1. Independent Wi-Fi occupancy/motion detection

- Required hardware: current (one TX-RX link). Required rate: 5 Hz suffices for the
  deployed feature set (trained at 5 Hz); 20 Hz adopted stream is a superset.
- Available data: 56-subcarrier amplitude spectrum at 20 Hz; CSI expert features at 5 Hz.
- Signal processing: deployed RF on amplitude/variance/correlation/FFT feature groups.
- AI architecture: RandomForest (deployed); 21 candidates evaluated in run-03, none beat
  the deployed RF under the pre-registered rule (KEEP_DEPLOYED_RF).
- Measured evidence: CSI-only macro F1 0.773 [0.489, 0.923] within-session; WALKING
  precision/recall 0.90/1.00; STATIONARY recall only 0.67; EMPTY false-occupied rate
  0.333. On the external Nov-18 cohort the unadapted model is ≈ chance (F1 0.187);
  unsupervised per-session normalization recovers occupancy accuracy 0.911 at FPR 0.10
  (post-hoc, not adopted). Bedroom: distribution shift measured (median 3.41 std) and
  empty-room thresholds do NOT transfer (crossroom-01).
- Verdict: **EXPERIMENTAL**. Demonstrable live, but must be presented with the
  external-cohort and cross-room caveats. This is the strongest Wi-Fi demo item.

## 2. Detection of motion outside radar coverage

- Mechanism (analysis): the mmWave radars are directional cone sensors (LD2410C datasheet
  coverage 0.75–6 m, ±60°, per `phantom_spatial.py`). The CSI link is a room-scale
  TX→RX propagation path: a person moving anywhere that perturbs multipath along that
  path can move the CSI motion index, including positions inside the room but outside
  both radar cones. The ablation already shows the structural version of this: radar1
  alone is perfect (F1 1.000) and radar2 alone is not (0.943), and the CSI expert fires
  "occupied" on windows the radars call empty — though on clean data that mostly imports
  CSI's 33% empty-room false-occupied rate, so disagreement alone is not yet evidence of
  extended coverage.
- Existing instrumentation: the fusion engine records per-decision disagreement flags
  (`radars`, `csi_vs_radar`) into the JSONL journal for every decision
  (`phantom_adaptive.py`, decision `disagreement` field), and Studio surfaces them —
  so a live disagreement log exists and can be harvested from any new acquisition.
- Experiment that would demonstrate it: scripted motion at marked floor positions inside
  the room but outside both radar cones (use `phantom_spatial.py`'s coverage model to
  pick blind cells), with radar output recorded as the negative reference. Positive
  result = CSI motion index above its empty-room p95 at blind-cell positions while both
  radars stay silent, repeated over ≥3 positions and ≥5 repetitions each. This has NOT
  been run.
- Verdict: **EXPERIMENTAL** — physically motivated, instrumented, not yet evidenced.

## 3. Non-line-of-sight motion within an authorized room

- What NLOS means for a single link: the direct TX→RX path is blocked (by furniture or a
  person) or the mover never crosses the direct path, and detection relies on reflected
  multipath. For one link, "NLOS" is only meaningful inside the room the link spans.
- Placement: TX and RX on opposite sides of the room maximize path diversity; the current
  bedroom placement was not chosen for NLOS and has not been characterized for it.
- Available data: same 20 Hz stream. Required processing: existing motion index /
  background-change features; likely needs the same-block (not pooled) reference, because
  run-03 showed the pooled reference is dominated by between-block drift.
- Required validation: motion behind an occluder placed between TX and RX, mover off the
  direct path, within the same room; compare CSI motion index against the radar reference
  (radar has its own LOS limits). No wall-penetration claim is made or supported: 2.4 GHz
  through-wall detection is a different regime, our walls, materials, and link margin are
  uncharacterized, and no through-wall measurement exists.
- Verdict: **FEASIBLE to demonstrate** (in-room NLOS only), cheap to run, good final-project
  candidate paired with capability 2.

## 4. Environmental change detection

- Existing metric: `environmental_change_db` in `phantom_wifi.py` (background change in dB
  against a stored reference, with `reference_kind`), exposed on the live `/wifi` page.
- What the data says: run-03 measured static-trial drift — the pooled EMPTY reference
  produced 0.11–3.77 dB change scores on EMPTY trials and was dominated by between-block
  drift; the same-block EMPTY reference is the usable comparator (median 0.05–0.12 dB on
  same-block EMPTY trials vs 1.30–3.79 dB on some non-EMPTY trials, n too small for any
  accuracy claim). Thresholds (95th percentile, qualitative only): motion index 0.0134,
  same-block change threshold varies per block (0.066–0.163 dB).
- What validates it: a dedicated trial with a declared environmental change (furniture
  moved, door opened, large object added) while the room is confirmed empty by the
  operator, scored against same-block references, with per-trial thresholds frozen
  beforehand. Not yet run; current numbers are within-session and qualitative.
- Verdict: **EXPERIMENTAL**. The metric exists and is displayed; it is not validated and
  its pooled-reference form is known to be drift-dominated.

## 5. Coarse spatial zone classification (Wi-Fi)

- What would be needed: spatial discrimination from CSI requires either multiple
  links/antennas (each link integrates motion along its own path), or per-subcarrier
  spatial sensitivity combined with multiple antennas (AoA/spotfi-style) — neither is
  available: both boards are single-antenna, and there is exactly one TX-RX link. A
  single amplitude spectrum over 56 subcarriers at one link has no spatial degrees of
  freedom; the honest verdict is that zone classification from Wi-Fi alone is not
  achievable on this hardware.
- Note: radar-based coarse zone estimation exists separately (Phase 9/10,
  `phantom_spatial.py`, `phantom_spatial10.py`, range-only, stabilized in Phase 10) and
  does not depend on Wi-Fi.
- Verdict: **NOT FEASIBLE** (Wi-Fi, current hardware). Would need capability 10 first.

## 6. Multi-person detection

- Status in repo: explicitly NOT MEASURED (run-03; TWO_PEOPLE deferred). Radar targets
  are not person counts (Phase 9/10 disclaimers).
- What the literature needs vs what we have: published multi-person CSI counting uses
  multiple links or antenna arrays, phase or full I/Q, and typically ≥100 Hz sampling.
  We have one link, one antenna per node, 56 amplitude subcarriers, and a 20 Hz stream
  (deployed features at 5 Hz). There is no mechanism on this hardware to separate two
  superimposed movers; at best a coarse "one vs more-than-one" signal might exist in
  motion-index saturation, which is unmeasured.
- Verdict: **NOT FEASIBLE** today. Any claim here would be fabricated.

## 7. Fine-grained activity recognition (beyond 3 classes)

- Today: EMPTY / STATIONARY / WALKING, with WALKING essentially solved within-session and
  STATIONARY the weak class (recall 0.67).
- What more classes need: not new hardware — new labeled trials per class (the
  `experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md` protocol, ~2.5 h, is the
  template), then retraining of the RF experts. The binding constraint is data volume and
  between-session generalization, not features: run-03's post-hoc feature-group ablations
  (correlation-only RF 0.886, FFT-only 0.833 within-session) suggest headroom, but
  external-cohort collapse (F1 0.167–0.262 unadapted) shows added classes will not
  transfer without per-session normalization or per-room training.
- Verdict: **EXPERIMENTAL**. Feasible to add classes within one room/session; generalization
  unproven.

## 8. Gesture recognition

- Sampling budget: 20 Hz → Nyquist 10 Hz. Hand-gesture Doppler content is roughly 1–5 Hz,
  so the rate does not exclude it.
- Arguments against: (a) the deployed feature set is amplitude-based and windowed at 4 s —
  gestures are 0.3–1 s events, so the current windowing cannot resolve them; (b) amplitude
  noise floor for a hand at 1–3 m on a single link is unmeasured; (c) no labeled gesture
  data exists.
- What would be required: short-window (0.25–0.5 s) spectrogram features at the full
  20 Hz rate, a scripted gesture set with ≥30 repetitions per gesture, and a temporal
  model (the run-03 TCN/GRU/CNN machinery exists offline but scored below RF on the
  3-class task). Validation must measure per-gesture precision/recall against a
  video timestamp log.
- Verdict: **EXPERIMENTAL, weak**. Not recommended for the final project over items 1–4.

## 9. Contactless breathing detection

- Frequency budget: breathing 0.1–0.5 Hz is comfortably inside the 10 Hz Nyquist of the
  20 Hz stream; rate is not the blocker.
- Blockers, all unmeasured on this hardware: (a) amplitude noise floor on a stationary
  person at bedroom distances — chest displacement of a few mm at 2.4 GHz produces a very
  small amplitude modulation; (b) published Wi-Fi breathing systems rely on phase or
  ratio methods across antennas — our phase is single-antenna, per-packet sanitized, and
  unused by any model (raw I/Q does survive the wire, so a phase experiment is possible);
  (c) STATIONARY-person SNR is exactly where the current system is weakest (STATIONARY
  recall 0.67; radar2 keeps a ~2.9 m motionless return even in the empty room).
- The exact experiment that could validate it: participant lies still at a marked
  position, breathes normally for 60 s then holds breath for 15 s, repeated ≥5 times at
  2–3 distances, with a reference (chest belt or the ADXL345 on the mattress as a weak
  reference). Compute the 0.1–0.5 Hz band power of the per-subcarrier amplitude (and raw
  I/Q phase) series at the full 20 Hz rate; success = band power during breathing
  exceeds breath-hold by a pre-registered margin in ≥80% of segments. NOT yet run.
- Verdict: **UNVERIFIED / EXPERIMENTAL**. Do not demonstrate as a capability; present the
  validation protocol.

## 10. Multiple independent Wi-Fi links

- Hardware: each added link needs one more TX ESP32 (and optionally one more RX; a single
  RX can in principle log CSI from frames of several transmitters). ESP32 dev boards are
  an ESTIMATE of $10–15 each; no purchase has been made.
- Firmware/software gaps (facts from the code): `csi_packet.py` restricts decoding to a
  single implied transmitter MAC (`TX = '1a:00:00:00:00:00'`) and rejects anything else;
  the RX firmware emits CSI only for that peer. ESP-NOW frames do trigger CSI collection
  in the esp-csi pipeline, so one RX could tag CSI per transmitter MAC — but the decoder,
  routing, and per-link bookkeeping would all need to be built. Serial bandwidth is
  already at 0.82 utilization for one 20 Hz link; a second link on the same UART does not
  fit (would need a second RX or a lower per-link rate).
- What it unlocks: capability 5 (zone classification) and a credible shot at capability 6.
- Verdict: **FEASIBLE with added hardware and non-trivial firmware/host work; NOT supported
  by the current decoder/firmware.**

## Recommended final-project priority

1. Capability 1 (CSI-only occupancy) — measured, live-demoable, with honest caveats.
2. Capability 2 (motion outside radar coverage) — run the blind-cell experiment; highest
   novelty per hour.
3. Capability 3 (in-room NLOS) — same experiment session as 2.
4. Capability 4 (environmental change) — demonstrate the metric with the declared-change
   protocol; keep the drift caveat on screen.
Avoid leading with 5, 6, 8, 9; present 9 and 10 as future work with written protocols.

## Live workspace panels (cycle 3, phase 13)

The Wi-Fi workspace now renders two additional live panels, both labeled
EXPERIMENTAL and neither feeding any deployed decision:

- **Sanitized phase heatmap** — carrier-referenced phase (wrapped to ±π) decoded
  on demand from the journal's raw CSI payloads (`phantom_csi20.iq_from_line` +
  `sanitize_phase_iq`), with a 1-second phase-coherence stability indicator
  (0.998 measured on the 20 Hz soak, matching the offline csi20-01 result).
  Display diagnostic only; unwrapped phase never leaves the process.
- **Candidate periodic-component analysis** — the offline-validated
  `phantom_periodic.analyze_window` pipeline runs on the live 30-second window
  (~32 ms on real data). Verdicts are shown as CANDIDATE / NO CANDIDATE /
  UNAVAILABLE with machine-readable reasons, and a candidate is always labeled
  as a research detection of a periodic signal component, never a breathing
  measurement. Consistent with the phase-4 soak result, the live panel reports
  no candidate on real recordings.
