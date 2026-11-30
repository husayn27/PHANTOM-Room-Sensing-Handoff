# Cross-room adaptation analysis: what per-room calibration removes, adapt-01

Status: UNSUPERVISED_WEAK_LABEL_ONLY. Bedroom data is unlabeled; labeled cross-room accuracy is NOT MEASURED. Per-room normalization is evaluated only as distribution shift / threshold transfer, never as accuracy.

## 1. Headline

- Labeled cross-room accuracy: **NOT_MEASURED** — Bedroom recordings have no activity labels; measuring accuracy requires TRIAL_PLAN.md (20261130-crossroom-01). All numbers here are unsupervised or radar weak-label.
- Per-room normalization (FoldTransform fit on the bedroom baseline, the offline analog of the live EmptyReference hook) collapses the room-relative part of the shift (bg group median |shift| 1.34 -> 0.56 std) but cannot touch the fold-independent groups (var 14.61, phase 13.29, corr 1.44 std, unchanged), which stay room-absolute.

## 2. Per-feature-group shift, before vs after per-room normalization

Before = crossroom-01 condition (FoldTransform fit on original-room windows; bedroom only transformed). After = FoldTransform (PCA basis + EMPTY background reference) fit on the bedroom baseline itself. Shift is measured against the same labeled original-room EMPTY windows in both conditions.

| group | n | median |shift| before | median |shift| after | median KS before | median KS after | fold-dependent |
|---|---|---|---|---|---|---|---|
| amp | 6 | 6.101 | 6.101 | 0.632 | 0.632 | no |
| norm | 8 | 0.866 | 0.866 | 0.558 | 0.558 | no |
| var | 11 | 14.612 | 14.612 | 0.817 | 0.817 | no |
| corr | 7 | 1.440 | 1.440 | 0.535 | 0.535 | no |
| fft | 8 | 2.405 | 2.405 | 0.518 | 0.518 | no |
| pca | 7 | 3.299 | 3.415 | 0.663 | 0.709 | yes |
| bg | 12 | 1.337 | 0.559 | 0.667 | 0.600 | yes |
| phase | 11 | 13.294 | 13.294 | 0.714 | 0.714 | no |

All features: median |shift| 3.41 before vs 2.85 after; median KS 0.67 vs 0.62.

The only groups that move are the fold-dependent ones: bg (background reference) collapses to ~room-relative, and pca changes because the basis itself is refit (its after-shift is in different coordinates and is not directly comparable). amp, norm, var, corr, fft and phase are fold-independent window statistics and are numerically identical before/after; their large shifts are room-absolute and no amount of reference normalization removes them. What per-room calibration removes is therefore exactly the reference/basis component; what it cannot remove is the room's absolute variability and phase scale.

See figures/group-shift-before-after.png.

## 3. Threshold transfer, before vs after (mirrors crossroom-01 section 3)

Original-room EMPTY p95 thresholds applied to the unlabeled bedroom baseline (operator-reported empty; consistency check, NOT an accuracy measurement):

- Motion index above original-room EMPTY p95 (0.0134): **0.801**. The motion index is a fold-independent window statistic, so per-room FoldTransform refit cannot change this number; only a per-room threshold can.
- Background change with the ORIGINAL-room reference above median original-room same-block EMPTY p95 (0.08 dB, in-sample): **1.000** (median 3.29 dB).
- Background change with the BEDROOM's own reference (per-room normalization) above the same original-room threshold: **1.000** (median 2.30 dB). Re-referencing makes most windows sit near zero change, but the spread of bedroom-window deviations around their own reference is far wider than the original room's within-block empty spread, so an original-room dB threshold still flags nearly everything: the threshold's dB scale is room-absolute even when the reference is room-relative.
- Median fraction of bedroom windows outside the original-room EMPTY [p5, p95] band, across all 70 features: **0.699** before vs **0.653** after per-room normalization.

### Per-room thresholds (the deployed answer) and their in-sample optimism

Fit p95 thresholds on the bedroom baseline itself (first temporal half), then flag fractions in-sample (first half) and held-out (second half). In-sample is optimistic by construction (~5%); the held-out gap is the measured cost of within-session drift for a per-room threshold.

| statistic | threshold (p95 of first half) | in-sample flag (first half) | held-out flag (second half) | optimism gap |
|---|---|---|---|---|
| motion_index | 0.5515 | 0.050 | 0.000 | -0.050 |
| bg_change_bedroom_reference_db | 3.477 | 0.050 | 0.292 | +0.242 |

Per-room thresholds are the deployed answer: they convert an untransferable absolute level into a room-relative tail statistic. Their honesty requires the empty capture to actually be empty (operator-confirmed) and periodic re-checks, because the held-out gap shows the tail fraction drifts within a single session.

See figures/threshold-fractions.png.

## 4. Radar weak-label cross-check, before vs after

Radar moving energy is a weak label (motion, not stationary presence), not ground truth. Spearman is rank-based, so any monotone per-room renormalization of the motion index leaves it unchanged; the 'after' condition therefore reports the room-relative background change (the quantity per-room calibration actually modifies) alongside the fold-independent motion index.

| pair | Spearman | windows |
|---|---|---|
| radar1:motion_index (fold-independent) | 0.436 | 437 |
| radar1:bg_change_bedroom_reference_db (after) | -0.141 | 437 |
| radar2:motion_index (fold-independent) | 0.654 | 437 |
| radar2:bg_change_bedroom_reference_db (after) | -0.300 | 437 |

The motion-index correlations reproduce crossroom-01 exactly (fold-independent). Observed after-condition result: the self-referenced background change does NOT correlate with radar moving energy (near zero / negative Spearman for both radars), while the raw motion index does. Interpretation: re-referencing to the bedroom's own median window makes the dB change a stable-empty-room diagnostic, not a motion proxy — the motion-correlated variance lives in fold-independent statistics (motion index, var group). So per-room calibration keeps the motion signal only where it always lived; operators should not read the room-relative change channel as an activity indicator.

See figures/change-vs-radar.png.

## 5. Adaptation protocol

### What transfers across rooms

- Feature definitions and windowing: the 70 windowed features (amp/norm/var/corr/fft/pca/bg/phase), the 4 s window, 1 s hop, and the minimum-packets rule transfer unchanged; they are definitions, not fitted quantities.
- The model family and training procedure (RF / fold-wise evaluation) transfer as code.
- The radar weak-label cross-check transfers (it is a different sensor).

### What does NOT transfer

- Absolute p95 thresholds: 80-100% of bedroom windows flag under original-room EMPTY thresholds (crossroom-01 section 3; reproduced here).
- Amplitude/RSSI levels and variability scales: the var and phase groups keep double-digit standardized shifts after every normalization available offline (section 2); they are room-absolute.
- The PCA basis and the EMPTY background reference: refit per room, they become room-relative (bg group shift collapses, section 2), which is exactly why they must be refit and not carried over.

### Minimal per-room recalibration sequence (maps to existing live hooks only)

1. Create/select the per-environment profile (environments/<id>/profile.json; phantom_app.py `--environment-profile`). Non-original rooms start with history cleared and the original model preserved (phantom_app.py lines 206-207; bedroom profile.json: calibration_status ORIGINAL_MODEL_UNCALIBRATED_IN_NEW_ROOM).
2. Operator-confirmed empty-room capture via the existing EmptyReference hook (phantom_wifi.py EmptyReference; Studio button "I can leave the room empty — start countdown"): 15 s countdown to leave, then a 10 s recording (~25 s total; this analysis shows 10 s is a floor, not an optimum — the split-half check in section 3 shows within-session drift, so 2-3 repeats spaced over the first hour are the honest minimum). The reference is stored per environment (<data-dir>/wifi-calibration/empty-*.json tagged with the environment id, phantom_app.py line 535) and is OPERATOR_CONFIRMED_EMPTY by construction; it never retrains the classifier.
3. Set per-room thresholds from the room's own empty capture (section 3: per-room p95 is the deployed answer; budget the measured in-sample optimism from the split-half gap when choosing the quantile).
4. CSI expert retraining triggers (phantom_adaptive.py): if labeled windows in the new room become available and the CSI expert's data-sufficiency gate passes, retrain the csi1 expert for that environment rather than shipping original-room weights; keep the deployed radar fusion untouched meanwhile.
5. Re-verify: empty-room consistency check (flag fraction near the threshold's tail) plus the radar weak-label correlation (section 4) before trusting the room.

### What evidence would upgrade cross-room accuracy from NOT_MEASURED

- The labeled bedroom trial plan in experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md (empty/seated/standing/walking/lying + entry/exit, participant timestamped log, radar cross-check, ~2.5 h). Only labeled trials can turn every number in this report into an accuracy statement.

### Explicit limits

- Per-room normalization re-centers references and thresholds; it CANNOT fix a room where the RF's decision boundary itself is wrong (e.g. a geometry in which an occupied window looks like the original room's empty windows). Detecting that failure requires labels, not distribution statistics.
- A low flag fraction after per-room calibration does NOT prove the room is read correctly: the calibration assumes the capture was empty, so a contaminated capture would simply redefine 'empty' wrongly.

## Assumptions and limitations

- Bedroom baseline room state is operator-reported empty/sealed; not independently verified; unlabeled.
- Radar moving energy is a weak label (motion, not stationary presence), not ground truth.
- Per-room FoldTransform refit only changes the pca (basis) and bg (reference) groups; the other six groups are fold-independent window statistics and are numerically identical before/after.
- After-condition pca features live in a bedroom-fit basis, so their 'shift vs original-room EMPTY' is reported for completeness but is not directly comparable to the before condition (different coordinates).
- Windows overlap (1 s hop); fractions and correlations are of overlapping windows.
- Split-half thresholds use a temporal split; within-session drift makes held-out fractions worse than a shuffled split would, which is the honest direction for a deployed system.
- Same recordings and windowing as crossroom-01; the live acquisition (live20) was not read.
- No deployment change; this analysis is read-only.
