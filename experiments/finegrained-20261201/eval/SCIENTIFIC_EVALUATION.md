# PH13 — Scientific evaluation: which improvements are actually supported

Generated: 2026-12-01 · Data: `ph13-results.json` · Code: `ph13_evaluation.py`
Discipline: train split only (frozen test untouched); grouped-by-trial CV throughout.

## Why this phase exists

Ph4-Ph12 reported winners using one deterministic fold composition (unshuffled
GroupKFold, pooled OOF). With 2-5 trials per class, fold composition is a major
source of variance: which trials land in test vs train can swing BA by ±.1.
This phase re-tests every winner under **seed-replicated shuffled grouped CV** and
**pairs each candidate against a scale-matched control by seed** (same trials, same
folds) so the fold-noise cancels in the difference.

## The headline correction

| Candidate | deterministic BA (Ph4-12) | shuffled 5-seed mean ± std | paired Δ vs scale-matched shipped/logreg control | seeds better |
|---|---|---|---|---|
| A 6s/shipped/svm_rbf | .4295 | .2664 ± .057 | **−.0041** | 2/5 |
| B 6s/shipped/svm_rbf + win_l2 | .4493 | .2673 ± .052 | **−.0031** | 1/5 |
| C 1s/ALL/logreg | .3188 | .1969 ± .093 | **−.0287** | 1/5 |
| D 1s/shipped/logreg (= control) | .3431 | .2251 ± .107 | −.0005 | 3/5 |
| E C + jitter aug | .3313 | .1997 ± .097 | **−.0259** | 1/5 |
| F 1s/shipped/logreg + win_l2 | .3709 | .2599 ± .116 | **+.0343** | **4/5** |
| CTRL@6s shipped/logreg | — | .2704 ± .083 | — | — |
| CTRL@1s shipped/logreg | — | .2256 ± .107 | — | — |

**The deterministic-fold winners were substantially fold luck.** The Ph6 headline
("6 s SVM-RBF .4295, +92% vs CSI control") does not survive randomized fold
composition: candidate A pairs at −.004 ± .038 against its own-scale control.
The shuffled-CV mean is the better estimator of expected performance; absolute
performance of every configuration on the fine 11-class task at 2-5 trials/class
sits around .20-.27 BA.

## Supported improvements (final verdict)

1. **SUPPORTED (weak): win_l2 normalization at 1 s** — per-packet L2 normalization
   of the carrier vector before feature extraction. Paired +.034 ± .027 BA,
   better in 4/5 seeds, plus a 143× cross-trial drift reduction (Ph11). Adopted
   as the default normalization for all new multi-link work (NEW-C). Honest
   magnitude: small; do not claim a large gain.
2. **NOT SUPPORTED: 6 s SVM-RBF switch** — the apparent +.10 was fold luck
   (paired −.004). The deployed architecture need not change on this evidence.
3. **NOT SUPPORTED: 1s full-library features (ALL)** — −.029 paired; the extra
   947 dims hurt at this data volume (consistent with family ablation).
4. **NOT SUPPORTED: jitter/mixup augmentation** — −.026 paired (Ph10's +.01 was
   also fold noise).
5. **SUPPORTED (from Ph12): keep the deployed 4 s/shipped LOF novelty gate** —
   best mean LAO AUC .858; recognition feature changes do not transfer to
   novelty detection.

## Paired per-class deltas vs the historical FUSED control

Deterministic-fold per-class recalls (5-6 classes up, 3-5 down per candidate)
mirror the fused control: wins on dynamic gestures (raising_hand, exiting,
bending), losses on position-confounded statics. Given the fold-luck finding,
per-class deltas are reported descriptively, not as evidence.

## Methodological record

- H1/H2 nested selection was attempted and **rejected as unsound** at 2-5
  trials/class (halves produce 1-trial classes; nested 2-fold CV degenerates).
- Scale-matched controls are required for seed pairing (trial sets differ across
  window scales due to edge trimming).
- Rows are canonically reordered by group before CV so fold assignment depends
  only on the trial set.
- All numbers above are development-set estimates. The frozen test set remains
  for the single end-of-mission validation (Ph17).
