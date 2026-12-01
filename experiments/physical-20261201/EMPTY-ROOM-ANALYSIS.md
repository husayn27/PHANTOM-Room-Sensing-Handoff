# Empty-Room Experiment — Phase 1 Analysis (2026-12-01)

Ground truth: `markers.jsonl` 01-empty-room (user left the sensing area)
15:03:28Z → 15:04:51Z (83.1 s). Method: exact replay of the engine's 4 s
causal windows from the raw acquisition at all 62 live-scored ticks, using
the live module's own decoder/gridding/row builders
(`experiments/physical-20261201/analyze_empty_room.py`, results in
`empty-room-analysis.json`).

## 1. Predictions during the empty room (all 62 ticks, ground truth VACANT)

| View | Occupancy | Count | cls3 | Movement | False-occupied rate |
|---|---|---|---|---|---|
| Wi-Fi-only (CSI) | OCCUPIED 62/62 | 2 (59), 1 (3) | STATIONARY 62/62 | moderate 62/62 | **100%** |
| Radar-only | OCCUPIED 62/62 | 1 (62) | STATIONARY 62/62 | moderate 62/62 | **100%** |
| Fused (logged live) | OCCUPIED 62/62 | 2 (62) | STATIONARY 62/62 | moderate 62/62 | **100%** |

- Novelty: **false-novel rate 100%** — LOF score median 3.35, p90 3.41,
  max 3.58 vs threshold 1.397. Status POSSIBLE_NOVEL on all 62 ticks.
- Classic engine (hand-crafted CSI rules): **VACANT/EMPTY on 62/62 — the
  only correct stack.**
- Raw radar hardware (from acquisition, not the model): presence = 0 on
  both boards for the whole window. The `radar1`/`radar2` booleans in
  `live-predictions.jsonl` are stream-liveness flags, NOT presence.
  The LD2410s themselves correctly saw an empty room.

## 2. Sensor quality is exonerated

- CSI decode: **38,061/38,061 packets CRC-verified**, zero undecodable.
- CSI rate 19.2–20.8 Hz (median 20.0), 75–81 packets per 4 s window.
- crc_fail max 0, engine errors 0, tick gap median 1.29 s / max 2.24 s.
- Timestamp alignment: replay reconstructed all 62 windows with full
  coverage (zero skipped). Packet loss/rate/alignment are NOT the cause.

## 3. Root cause: environment/configuration shift, NOT novel movement

LOF ablation on the exact live fused vectors (mean vector):

| Intervention | LOF score |
|---|---|
| Real bedroom empty-room fused vector | **3.33** |
| CSI block replaced with classroom-EMPTY CSI | 3.33 (no change) |
| CSI block replaced with fused train mean | 3.33 (no change) |
| **Radar+aux replaced with fused train mean** | **1.46** (≈ threshold 1.397) |

Group-mean standardized shift vs the fused training distribution:
**aux 4.89σ, radar 2.93σ, CSI 1.05σ.**

Top shifted features:

| Feature | z | Interpretation |
|---|---|---|
| radar2 presence_mean | −19.2 | bedroom presence = 0; **training mean 0.996** — the training distribution almost never contains an empty room (36/451 EMPTY windows, 8%) |
| aux_0 (accel magnitude mean) | −18.7 | mounting/orientation shift of the RX board |
| radar2 stFlag_mean | −14.0 | bedroom static-target flag 0 vs train 0.982 |
| aux_2 (accel magnitude max) | −10.0 | same mounting shift |
| radar2 stE_max / stE_mean | −6.8 / −5.0 | bedroom stationary energy 5.4 vs train 93.1 |
| radar1 presence_mean | −4.2 | bedroom 0 vs train 0.945 |
| radar1 stFlag_mean | −4.0 | bedroom 0 vs train 0.922 |
| radar1 stE_max | −2.9 | bedroom 8.5 vs train 82.5 |
| csi_pca_6 | −2.5 | mild CSI component |

Aux reference from the bundle scaler: classroom training aux = accel
magnitude 9.75 and **light channels all-zero (no light sensor wired)** —
the bedroom RX board has the TEMT6000 wired, so aux carries a pure
hardware-configuration difference that LOF cannot distinguish from
novelty.

### CSI domain shift (real but modest, and it does NOT drive LOF)

Per-block standardized shift vs classroom EMPTY: common_mode 0.641,
pca 1.008, norm_amp 0.577 (total 0.635). Concentrated in carriers 14–21
(1.6–2.0σ) — consistent with different room geometry/multipath, not
movement (mvE = 0, accelerometer still, cls3 STATIONARY everywhere).

Control experiment: the CSI occupancy head predicts EMPTY on 36/36
classroom EMPTY training windows (conf 0.996). The same head predicts
OCCUPIED on 62/62 bedroom empty-room windows: the ~0.6σ uniform CSI
shift (12.9 units from the EMPTY centroid in 240-dim standardized
space) crosses its decision boundary. So CSI shift flips the occ head
but is invisible to LOF once radar/aux are present.

## 4. Why POSSIBLE_NOVEL instead of ENV_SHIFT

`phantom_activity_live.py:271`:
`env_shift = novel and (csi_rate < 60% FS or radar stale)` — ENV_SHIFT is
wired to *signal-degradation* proxies. A genuine room/placement change at
full signal quality can only ever surface as POSSIBLE_NOVEL. The status
taxonomy has the right bucket; its trigger is wrong.

## 5. Conclusions for Phases 2–4

1. The novelty storm is fully explained by (a) training-distribution
   poverty — the fused LOF has essentially never seen presence=0, low
   radar energies, or a wired light sensor — plus (b) radar/aux
   placement and wiring differences between classroom and bedroom, plus
   (c) a modest CSI amplitude shift that alone flips the CSI occ head.
2. Nothing in the recording indicates unfamiliar human movement:
   cls3=STATIONARY, movement=moderate (mislabeled), radar mvE=0,
   accelerometer still, novelty score stable (3.3–3.6, not spiking).
3. Adaptation must normalize **per-channel baselines** (CSI amplitudes,
   radar energies/flags, accel orientation, light ADC) — a CSI-only fix
   cannot resolve this (ablation proof).
4. The classic engine's 62/62 VACANT verdict and the radar presence=0
   hardware reading are trustworthy environment anchors for gating
   background adaptation and for separating ENV_SHIFT from POSSIBLE_NOVEL.
5. Occupancy/count heads and the fused LOF need an explicit
   empty-room-aware operating point per room; confidence 1.0
   false-occupied outputs must be treated as miscalibration evidence,
   not detections.
