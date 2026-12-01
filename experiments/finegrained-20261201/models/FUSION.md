# PH9 — Sensor fusion study: what do radar/aux add over improved CSI?

Generated: 2026-12-01 · Data: `ph9-results.json` · Code: `ph9_fusion.py`
Discipline: train split, grouped-by-trial CV (pooled OOF BA), one-shot views per scale.
Views: `csi` (shipped@6s / ALL@1s), `rad_aux` (18-dim shipped-style radar+aux window stats),
`early` (concat), `late` (OOF probability averaging).

## Headline (pooled BA)

| Scale | Task | csi | rad_aux | early | Best view |
|---|---|---|---|---|---|
| 6 s | fine | .361/.429 (lr/svm) | **.450/.459** | .412/.397 | rad_aux alone |
| 6 s | core5 | .397/.323 | .383/.346 | .368/.303 | csi |
| 6 s | macro4 | .636/.649 | .602/.635 | **.666/.688** | early |
| 6 s | count3 | **.642/.601** | .548/.579 | .631/.588 | csi |
| 1 s | fine | **.319**/.286 (lr) | .264/.297 | .325/.303 | csi ≈ early |
| 1 s | core5 | .508/.550 | .538/.566 | **.597**/.560 | early |
| 1 s | macro4 | **.527**/.497 | .441/.488 | .518/.516 | csi |

`late` fusion is reported as defective at n_splits=2 (Platt-probability averaging
over class-missing folds produced .09-.33 artifacts); it is not a viable strategy
at this fold count and is dropped.

## Wi-Fi contribution per activity (recall deltas, fused − csi, svm_rbf)

- **Radar/aux help statics**: standing +.110, sitting +.056 (6 s); standing +.038,
  sitting +.035 (1 s). Radar presence/distance stats carry static-pose information.
- **Radar/aux hurt gestures**: squatting −.379 (6 s), bending −.087, raising_hand −.050.
  Gesture classes are CSI-driven: raising_hand R=.850, bending R=.957, exiting R=.833
  are achieved by CSI features alone.
- Transitions (entering, sit_to_stand at 6 s) gain nothing from either view — data floor.

## Interpretation (and a necessary caution)

1. At 6 s, 18-dim radar/aux stats beat 1171-dim CSI features on fine (.459 vs .429 svm).
   Small, stable, presence/distance statistics generalize better than high-dim CSI at
   365 windows. This is evidence FOR the mission's multi-link direction: Wi-Fi needs
   more spatial diversity (links), not more per-link statistics.
2. **Position–activity confound (recorded limitation)**: activities were recorded at
   protocol spots, not at multiple positions per class. Radar distance and CSI both
   partially decode *position*, which correlates with the label. Grouped CV cannot
   remove this confound because the same activity shares its spot across its trials.
   Current numbers therefore upper-bound activity physics and include position
   information. Separating the two requires the Phase-10 protocol's position-varied
   recordings.
3. Fusion today: keep CSI-primary heads; radar/aux remain valuable for statics and
   count support, but early-fusion gains are task-specific (+.047 core5@1s, +.039
   macro4@6s) and negative elsewhere. No unified fusion gain is supported by dev data.
4. Teacher-student (NEW-F) is the promising direction: train the Wi-Fi student to
   match radar-informed structure without radar at inference.
