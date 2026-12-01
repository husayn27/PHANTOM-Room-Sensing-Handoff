# PH17 — Final report: fine-grained Wi-Fi sensing + four-ESP32 readiness

Date: 2026-12-01 · Branch: `codex/wifi-first-bedroom`
Discipline: grouped-by-trial CV throughout; Ph13 paired-seed protocol was the
dev arbiter; the frozen test was reserved for a single pre-registered
validation, executed once at mission close (below). No metric here comes from
mock or simulated data (simulated data appears only in mechanics tests).

## 0. Frozen-test validation (single, pre-registered, `eval/frozen-test-results.json`)

The frozen test set (T005,T008,T011,T014,T020,T023,T026,T029,T032,T038) was
evaluated exactly once, after all modeling decisions were final. Candidate:
1s/shipped/logreg + win_l2 (the only Ph13-supported improvement). Control:
identical pipeline, raw amplitude. Train-fit ctx/scaler; 1271 test windows
covering 5 classes (the frozen set contains no transition-class trials).

| Model | BA | macro F1 |
|---|---|---|
| candidate (win_l2) | **.4339** | **.2111** |
| control (raw) | .3900 | .1905 |
| **delta** | **+.0439** | +.0206 |

The dev-estimated improvement (+.034 paired-seed) **held on the frozen test**
(+.044). Per-class: win_l2 lifts walking (.128→.500) and standing (.500→.544),
costs fast_walking (.519→.378); sitting and hand_waving unchanged. Absolute
BA is higher than the 11-class dev numbers because the frozen set is 5-class
(statics + gaits + hand_waving only) — composition, not generalization.
The frozen set is now **spent**; Phase-10 declares its own split at
acquisition time and this report's test numbers must not be optimized against.

## 1. What was asked

Two-part directive: (a) complete the running single-link experiments, preserve
data/checkpoints/history, identify **supported** improvements, keep the app
stable; (b) prepare the four-ESP32 future — architecture, acquisition, DSP,
models, spatial intelligence, teacher-student, fault tolerance, protocol,
benchmarking, studio — always in service of Wi-Fi CSI information extraction,
never more radar reliance.

## 2. Single-link program (Ph1–Ph14): honest verdicts

| Phase | Question | Verdict |
|---|---|---|
| Ph1-3 | Audit, streams dataset, signatures | 64 trials, 12 activities, per-class signatures mapped; separability quantified |
| Ph4 | Feature ablation (10 families × 6 scales) | shipped family (P6 parity) strongest; window scale dominates deterministic fold |
| Ph5 | Adaptive segmentation | Negative: cannot isolate transitions; multi-scale windows are the remedy |
| Ph6 | Dedicated models | Deterministic winner 6s/SVM-RBF .4295 — **later shown to be fold luck (Ph13)** |
| Ph7 | Architectures | Flat logreg ≥ hierarchical ≥ multi-task at 2-5 trials/class |
| Ph8 | Multi-person | Count IS learnable (1v2 walking .912); two-person fine data-floored |
| Ph9 | Fusion | Radar view beats CSI on fine via statics; gestures are CSI-driven; position confound recorded |
| Ph10 | Data efficiency | Core5 trial-saturated at 3/class; augmentation ±.01 (noise) |
| Ph11 | Normalization | **win_l2 wins**: +.02 both scales, 143× lower cross-trial drift |
| Ph12 | Unknown detection | LOF best everywhere; **deployed 4s LOF gate stays best (.858 mean AUC)** |
| Ph13 | De-biased evaluation | **Deterministic winners were fold luck; only win_l2@1s supported (weak)** |
| Ph14 | Failure iteration (statics) | Rejected: gain/micro-motion dims hurt; single-link space exhausted |

### The supported-improvements table (directive Phase 1 answer)

| Candidate | Paired Δ vs scale-matched control | Seeds better | Verdict |
|---|---|---|---|
| win_l2 normalization @1s | **+.0343 ± .027** | 4/5 | **SUPPORTED (weak)** — adopted as default for multi-link |
| 6s SVM-RBF | −.004 | 2/5 | NOT supported (was deterministic-fold luck) |
| win_l2 @6s | −.003 | 1/5 | NOT supported |
| 1s full feature library | −.029 | 1/5 | NOT supported |
| jitter augmentation | −.026 | 1/5 | NOT supported |
| statics gain dims (Ph14) | −.019 | 1/5 | NOT supported |

Absolute fine-task performance at 2-5 trials/class: ~.20–.27 BA for every
configuration under honest (shuffled, paired) CV. The two-node hardware's
single-link information envelope is mapped; **the binding constraint is
spatial diversity, not features** — which is exactly what four nodes add.

## 3. Four-ESP32 readiness (NEW-A–NEW-I)

| Item | Deliverable | State |
|---|---|---|
| NEW-A architecture | `docs/PHANTOM_MULTILINK_ARCHITECTURE.md`: T1/T2/T3, TDMA superframe, ESP-NOW broadcast links, payload ext (byte19/20), fault tolerance, MEASURE flags | done |
| NEW-B acquisition | `phantom_multilink.py`: registry, LinkRecord, sequence-keyed PacketMatcher, LinkHealth, LinkGrid, quality_score | done, tested |
| NEW-C DSP | `multilink_dsp.py`: per-link win_l2, grid windows, cross-link alignment, CrossLinkAssembler (variable links → fixed 4D+3L) | done, tested |
| NEW-D models | `multilink_models.py`: SetMLP / LinkTransformer / FrameGRU + MultiTask heads + link dropout; `docs/MULTILINK_MODELS.md` binds the eval protocol | code done, **unevaluated by design** |
| NEW-E spatial | `room_geometry.py` + `docs/SPATIAL_INTELLIGENCE.md`: zone×link incidence prior, zone arms pre-registered | done |
| NEW-F teacher-student | `teacher_student.py` + `docs/TEACHER_STUDENT.md`: distillation loss, frozen teacher soft labels, leakage guard, drop-if-null clause | done |
| NEW-G faults | `reposition.py` (gain-invariant drift alarm) + `docs/FAULT_TOLERANCE.md` mechanism map | done, thresholds MEASURE-flagged |
| NEW-H protocol | `docs/PHASE10_ACQUISITION_PROTOCOL.md`: MEASURE gates, ≥5 trials/class, position-varied confound breakers, pre-inspection split, fault-injection runs | ready for hardware gate |
| NEW-I studio | `/multilink` panel on port 8777: topology canvas, per-link health, LIVE/REPLAY/SIMULATED banner, honest "Phase-10 pending" state | live |

## 4. Studio state (port 8777, stable)

- REPLAY mode serving (PID 59544), main app untouched except additive routes.
- `/multilink` — four-node panel (NEW-I).
- `--activity-bundle` — experimental selector; default remains the stable
  checkpoint-verified `models/activity-v1` (Ph15).
- `--blind-replay` — truth-redacted replay with logged reveal (Ph16).
- `models/finegrained-v1` — research bundle of the supported configuration
  (checkpoint tracked, weights local; NOT wired into live inference — task
  schemas differ).

## 5. Hardware activation instructions (when the user approves the gate)

1. **Firmware**: flash all four nodes with the multi-link payload extension
   (byte19 node_id, byte20 epoch parity; tx_seq untouched at offset 15 so
   legacy RX keeps working). Reflash requires the explicit user gate.
2. **Commission**: create the NodeRegistry (`phantom_multilink.NodeRegistry`)
   and measure the room into a `RoomGeometry` file (±5 cm).
3. **Studio**: restart with `--multilink-registry <registry.json>`; the
   /multilink panel leaves "Phase-10 pending" and shows live link health.
4. **Run Phase-10** exactly per `docs/PHASE10_ACQUISITION_PROTOCOL.md`:
   T1→T2→T3 ladder with MEASURE gates, then the trial matrix with
   position-varied repeats, fault-injection runs, pre-inspection split.
5. **Evaluate** NEW-D candidates and zone/teacher arms under the bound
   paired-seed protocol before claiming anything.

## 6. Caveats carried forward

- Position–activity confound (Ph9): activities were recorded at protocol
  spots; grouped CV cannot remove it; all fine-task numbers are upper bounds.
- Deterministic-fold numbers anywhere in the repo (Ph4–Ph12 tables) are
  fold-composition-dependent; quote only alongside Ph13 paired-seed values.
- entering/sit_to_stand/stand_to_sit are data-floored on two-node data.
- The deployed system (app + activity-v1 bundle + 4s LOF novelty gate) was
  never modified by this mission's experimental findings.

## 7. Checkpoint inventory

- Results: `experiments/finegrained-20261201/{models,eval}/*-results.json` +
  per-phase MD reports (ABLATION, SEGMENTATION, ARCHITECTURES, MULTIPERSON,
  FUSION, DATA_EFFICIENCY, ADAPTATION, SCIENTIFIC_EVALUATION, FAILURE_ITERATION).
- Bundles: `models/activity-v1` (stable, untouched), `models/finegrained-v1`
  (research, Ph15).
- Four-node code: `phantom_multilink.py`, `multilink_dsp.py`,
  `multilink_models.py`, `room_geometry.py`, `teacher_student.py`,
  `reposition.py`, `phantom_multilink_ui.py`, `phantom_blind_replay.py`
  (+8 test files, all simulated-data mechanics tests).
- Test suite: 690 passed + 8 subtests at this commit.
