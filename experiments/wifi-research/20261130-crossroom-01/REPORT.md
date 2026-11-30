# Cross-room generalization analysis: original room -> bedroom, crossroom-01

Status: UNSUPERVISED_WEAK_LABEL_ONLY. Bedroom data is unlabeled. Labeled cross-room accuracy is NOT MEASURED. Bedroom baseline is operator-reported empty/sealed; that is an assumption, not a measurement. No deployment change.

## 1. Headline: labeled cross-room accuracy

**NOT_MEASURED** — The bedroom recordings have no activity labels. Measuring cross-room accuracy requires labeled bedroom trials (section 5). All analyses below are unsupervised or use radar weak labels.

What is needed to measure it: the minimal labeled bedroom trial plan in section 5 (see also TRIAL_PLAN.md). Until those labels exist, every number below is unsupervised or weak-label only.

## 2. CSI feature distribution shift (original-room EMPTY vs bedroom baseline)

- Same windowed features as run-03 (amp, norm, var, corr, fft, pca, bg, phase; 70 features); 69 original-room EMPTY windows (1 s hop, overlapping) vs 437 bedroom windows (1 s hop).
- Bedroom CSI rate: 4.93 Hz text (deployed firmware); window length kept at 4 s in seconds, so each bedroom window holds ~20 packets (minimum accepted 14). No other parameter adaptation.
- FoldTransform (PCA basis + background reference) fit on original-room windows only; bedroom windows are only transformed. Unlabeled/unsupervised; bedroom baseline assumed empty (operator-reported).

Top shifted features (|standardized mean shift| in units of original-room EMPTY-window std; KS = two-sample Kolmogorov-Smirnov statistic):

| feature | KS | standardized shift | original median | bedroom median |
|---|---|---|---|---|
| var:sd_band_5 | 0.817 | +28.32 | 0.02316 | 0.05117 |
| corr:motion_index | 0.757 | +28.07 | 0.01004 | 0.03031 |
| var:sd_band_4 | 0.831 | +25.27 | 0.02268 | 0.04387 |
| phase:circular_std_band_4 | 0.570 | +21.70 | 0.0352 | 0.05825 |
| phase:circular_std_median | 0.778 | +21.29 | 0.02669 | 0.05485 |
| phase:circular_std_band_5 | 0.714 | +18.50 | 0.0339 | 0.07057 |
| phase:circular_std_band_2 | 0.842 | +18.39 | 0.02092 | 0.04287 |
| var:sd_mean | 0.858 | +16.84 | 0.02838 | 0.05871 |
| var:sd_band_3 | 0.668 | +16.75 | 0.02564 | 0.04906 |
| var:sd_band_7 | 0.851 | +16.32 | 0.02807 | 0.07275 |
| phase:circular_std_band_7 | 0.753 | +14.94 | 0.02342 | 0.07316 |
| var:sd_band_6 | 0.835 | +14.61 | 0.02674 | 0.06045 |
| var:sd_band_2 | 0.716 | +13.67 | 0.02611 | 0.05661 |
| phase:circular_std_band_3 | 0.580 | +13.29 | 0.02521 | 0.04792 |
| var:sd_band_8 | 0.826 | +12.17 | 0.03431 | 0.07926 |

Summary: median |standardized shift| 3.41, p90 16.99, max 28.32; median KS 0.67, max KS 0.92. Interpretation: large shifts are expected (new room, new placement, absolute amplitude/RSSI levels differ); this quantifies how far the bedroom is from the training distribution, not whether the deployed model still works there.

PCA (fit on original-room EMPTY windows): PC1+PC2 explain 72.1% of original-room variance; see figures/pca-shift.png and figures/feature-shift.png.

## 3. Empty-room consistency check (bedroom baseline)

Mirrors run-03's unsupervised per-session approach: the bedroom session is normalized against its own reference (median window of the bedroom session itself, labels unused), and original-room EMPTY p95 thresholds are applied without any bedroom labels.

- Windows analyzed: 437 (1 s hop, overlapping).
- Motion index above original-room EMPTY p95 (0.0134): **0.801** of windows.
- Background change (vs bedroom's own median window, unsupervised) above median original-room same-block EMPTY p95 (0.08 dB, in-sample): **1.000** of windows.
- Median bedroom motion index 0.0303; median bedroom background change 2.30 dB.

The baseline was operator-reported empty/sealed, so a well-behaved proxy should flag a low fraction. This is a consistency check, NOT an accuracy measurement: a high fraction would not prove error (the room could have been disturbed, or the threshold may not transfer), and a low fraction would not prove accuracy (no labels).

**Observed:** the flagged fractions are high, i.e. original-room EMPTY thresholds do NOT transfer to the bedroom. This is consistent with the large distribution shift measured in section 2 (the thresholds are within-session statistics; the change threshold is additionally in-sample and optimistic). It is NOT evidence that the bedroom was occupied: the radar weak reference (section 4) reports zero moving energy for most windows.

Post-hoc time split (Post-hoc split after the timeline showed elevated motion and radar energy in the first ~90 s (operator egress/setup suspected, not verified). The elevated fraction persists after it, so the high overall fraction is dominated by threshold non-transfer, not only by the early segment.): first 90 s fraction 0.900 (median motion 0.1394); after 90 s fraction 0.775 (median motion 0.0271).

## 4. CSI motion index vs radar weak labels (bedroom)

Radar moving energy is a weak label from a different sensor, not ground truth: it detects motion, not the presence of a stationary person, and has its own error modes. The room was operator-reported empty, so low energies are expected but not verified.

| pair | Spearman | windows |
|---|---|---|
| radar1:motion_index | 0.436 | 437 |
| radar2:motion_index | 0.654 | 437 |

Radar weak-label levels (window-mean moving energy): radar1 median 0.0, 0.327 of windows above 0 ; radar2 median 0.7, 0.522 of windows above 0. Nonzero episodes in an operator-reported empty room are expected from this sensor (sensitivity through walls, false triggers) and are one more reason radar is a weak label.

See figures/motion-vs-radar.png and figures/bedroom-timeline.png.

## 5. Minimal labeled bedroom trial plan

Written standalone to TRIAL_PLAN.md in this directory. Summary:

- empty 10 min x2; seated-still 5 min x2; standing-still 5 min x2; slow walking on a fixed path 5 min x2; lying in bed 10 min x2; entry/exit transitions x3.
- Labels from a participant-kept timestamped log (clock photo-synced to host); radar weak labels as cross-check.
- CSI rate: adopted rate per Phase 2 decision, constant within the cohort.

## Assumptions and limitations

- Bedroom baseline room state is operator-reported empty/sealed; not independently verified.
- Radar moving energy is a weak label (motion, not stationary presence), not ground truth.
- Original-room EMPTY p95 thresholds are within-session statistics and may not transfer across rooms.
- Windows overlap (1 s hop), so fractions and correlations are of overlapping windows.
- FoldTransform (PCA + background reference) is fit on original-room windows only; bedroom is transformed, never fit.
- Same-block original-room thresholds are in-sample and therefore optimistic (mirrors run-03).
- Bedroom CSI is the deployed 5 Hz text format; the newer CSI_B64 compact format is not exercised here.
