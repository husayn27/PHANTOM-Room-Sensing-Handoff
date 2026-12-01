# P15: embedded deployment analysis (overnight-20261201)

Analysis only. No firmware was built or flashed overnight (hardware gate). All
numbers are measured from the fitted classroom pipeline artifacts
(`experiments/overnight-20261201/replay/model.pkl`) plus the Phase 3 rate study.

## What runs where (recommended split)

| Component | Footprint (measured) | On ESP32-S3? |
|---|---|---|
| CSI window features (common_mode + norm_amp stats) | ~300 FLOPs/packet, <2 KB streaming accumulators | Yes, trivial |
| pca projection (8 x 56 GEMV per window) | 448 MACs/decision | Yes, trivial |
| Occupancy head (logreg, 1x266) | 2,128 B float64 / ~1.1 KB float32 | Yes |
| Counting head (logreg, 3x266) | 6,384 B float64 / ~3.2 KB float32 | Yes |
| cls3 head (SVM-RBF, 96 support vectors x 266) | 200 KB float64 / ~50 KB float16 | Feasible with quantization; simplest kept host-side |
| Movement head (histgb, 100 boosting iters) | ~60-100 KB exported C arrays | Feasible, host-side is simpler |
| LOF novelty gate (keeps 881x266 train matrix) | 937 KB float64 | No. Use k-centroid distance on-device (P6 runner-up, 266 floats/class) or run LOF on the host |
| Radar fusion features | 26 floats/window | Yes (UART parse already on-device) |

## Compute budget (ESP32-S3 @ 240 MHz)

- Per CSI packet at 20 Hz: ~300 FLOPs (running mean/var per subcarrier,
  common-mode removal, L2 norm) = 6 kFLOPs/s. <0.01% of one core.
- Per decision (2 s hop): feature finalize ~10 kFLOPs + logreg heads ~1.3 kMACs
  + pca 448 MACs. Microseconds.
- Total pipeline: <0.05% CPU at 20 Hz. The bottleneck remains CSI transport
  (ESP-NOW + UDP telemetry), not inference.

## Rate finding that relaxes everything

Phase 3 rate comparison: 5 Hz CSI keeps ~95% of 20 Hz accuracy
(cls3 common_mode .838 vs .878; occ pca .678 vs .719; cls3 pca .865 = .865).
On-device decimate-by-4 cuts feature compute 4x and window buffers 4x.
Keep 20 Hz on the link when recording; decimate before featurizing.

## Export path

1. occ + count: export logreg weights as C arrays (float32), one GEMV each.
   No TFLM needed; ~200 lines of C total. INT8 quantization viable if ever
   needed (266-dim dot products tolerate it; validate against the frozen
   replay metrics first).
2. cls3 + movement: host-side (collector) in v1. If they must move on-device:
   SVM-RBF with float16 SVs (~50 KB) and histgb exported as static C trees.
3. Novelty: on-device centroid-distance gate (diagonal Mahalanobis), with the
   full LOF gate on the host as the high-quality path. LOF at 0.72 mean AUROC
   (P6) vs centroid 0.58: document the trade, do not hide it.

## Regression gate for any embedded port

Re-run `phantom_replay_engine.py` with the ported feature/head code against
the classroom acquisition and require: occ >= .95, cls3 >= .95,
count >= .85 on the held-out test split (current: .9716 / .9961 / .8770),
novelty FPR on train <= 6% (current: 5%).
