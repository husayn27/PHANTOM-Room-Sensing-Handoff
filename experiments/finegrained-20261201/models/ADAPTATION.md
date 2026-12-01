# PH11 — Environment adaptation / normalization study

Generated: 2026-12-01 · Data: `ph11-results.json` · Code: `ph11_adaptation.py`
Discipline: train split only, same grouped folds for every variant, shipped family, one shot per cell.

## Recognition (pooled BA, fine unless noted)

| Variant | 1 s fine | 1 s core5 | 6 s fine |
|---|---|---|---|
| none | .3503 | **.4923** | .4295 |
| trial_z | .2315 | .4902 | .2281 |
| bg_align | .3101 | .4449 | .3652 |
| first2s | .2505 | .4310 | .2365 |
| **win_l2** | **.3709** | .4859 | **.4493** |

Cross-trial feature drift (same-activity centroid L2, lower = more invariant):
none ≈ 40 → **win_l2 ≈ 0.28** (143× lower). trial_z/bg_align/first2s explode drift
(1e8-2e10 in feature units) — per-trial scaling invents per-trial units.

## Findings

1. **win_l2 (per-packet L2 normalization of the 56-carrier vector) is the recommended
   normalization**: it removes per-packet gain (AGC state, distance attenuation) while
   preserving the multipath shape; +.02 fine BA at both scales (small, consistent
   direction) with a 143× invariance gain. It becomes the default for multi-link
   processing (NEW-C) where per-link gain differences would otherwise dominate.
2. Per-trial z-scoring is actively harmful: each trial gets its own units, so
   cross-trial generalization collapses (fine .23 vs .35).
3. Empty-room background subtraction (bg_align) does not help recognition on this
   dev set — the background is stable enough that subtraction mostly adds noise.
   It stays useful for drift ALARMS (reposition detection, NEW-G), not features.
4. core5 (coarse classes) prefers raw amplitude (.4923): gain/level information is
   partly class information for coarse poses (position confound, see FUSION.md §2).

## PH12 — Unknown-movement detection (leave-one-activity-out)

Mean AUC per detector: **LOF wins** on every feature set:
6s/shipped **.805** · 1s/ALL .697 · 4s/shipped (deployed path) **.858**.
maxprob .52-.70, mahalanobis .53-.66.

1. **The deployed 4 s/shipped LOF gate remains the best novelty configuration**;
   recognition-motivated feature changes do NOT transfer to novelty detection
   (refutes audit hypothesis R5's "better embeddings improve both").
2. Per-class detectability is complementary: raising_hand .98 LOF (would be caught
   as unknown); fast_walking .32-.39 LOF / .05 maxprob — reads as known walking;
   walking/sitting best via Mahalanobis (.91-.97). A two-detector cascade
   (LOF ∨ Mahalanobis) is the documented upgrade path if novel-class coverage
   becomes a requirement.
3. Recognition and novelty are separate optimizations: keep the deployed LOF gate
   unchanged while upgrading the recognition features (Ph13).
