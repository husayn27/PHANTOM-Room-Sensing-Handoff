# Phase 10: Wi-Fi environmental intelligence (envintel-01)

Date: 2026-11-30. Scope: SIGNAL-LEVEL, LABEL-FREE. Every detection in this
experiment is an **environmental change candidate** — a mechanism-agnostic
statement that the wireless channel statistics changed. Nothing here detects,
labels, or implies a person, presence, or activity. No radar data was used for
labeling. The live acquisition (`...T102440Z-live20`) was not read. Detection
quality is characterized on SYNTHETIC injections and internal consistency, not
verified events, because the soak is unlabeled.

## A. What was built

`phantom_env_intel.py` (new, numpy/scipy):

1. **Adaptive per-channel thresholds** (`AdaptiveChannelMonitor`): EWMA
   mean/variance baseline that freezes during alarms; thresholds calibrated on
   a quiet baseline as `max(empirical quantile, mean + (z+1.5)·std)` with z from
   a target false-alarm budget (default 1/hour). Channels: motion index
   (background-subtracted fluctuation, 1 s) and room-relative level change
   (|median dB| vs 120 s EWMA reference, 2 s).
2. **Covariance change** (`covariance_change_scores`): sliding 10 s test window
   vs rolling 60 s reference, every 5 s. Two scores: Frobenius distance of
   correlation matrices of gain-normalized log amplitudes (level-INVARIANT by
   construction) and affine-invariant geodesic distance of raw-amplitude SPD
   covariances (level-sensitive). Rolling reference ⇒ onset detector.
3. **PCA reconstruction error** (`PCAReconScorer`): k=3 subspace fit on a
   reference segment; per-4 s-window normalized reconstruction error of
   gain-normalized spectra (level-invariant).
4. **CUSUM** (`cusum`): one-sided, fixed reference from calibration
   (mu, drift = 0.5σ, threshold = 6σ), with an absolute confirmation level tied
   to the channel alarm threshold so slow wander cannot accumulate into a
   declaration; reset after each declaration. Runs on the level and covariance
   scores.
5. **Event segmentation** (`segment_events`): contiguous alarms (2 s gap merge,
   2 s minimum duration on sub-5 s channels) → candidate events with
   onset/peak/offset/duration/magnitude.
6. **Signature-only typing** (`classify_event`): persistence
   (transient/persistent, judged on the worst subcarrier so single-carrier
   changes are not averaged away), change kind (level-shift vs shape-change vs
   variance-change; variance measured on background-subtracted residuals),
   scope (common-mode vs subcarrier-specific; log-domain spread for variance
   events). Types describe signal behavior only, never causes.

## B. Synthetic validation (SYNTHETIC injections into synthetic soak-like CSI)

Calibration: one 10 min quiet synthetic baseline, 1 FA/hour budget. Latency =
first post-onset alarm (the motion channel's centered slow-median background
leaks up to ~15 s pre-onset; pre-onset events are reported, not counted as
detections). Measured FA: three independent 10 min quiet realizations.

### Method comparison (recommended thresholds, in-scope injections only)

| method | detects (scope) | latency (s) | measured FA/hr (budget 1) |
|---|---|---|---|
| motion | gain step, drift, multipath, broadband transient, variance doubling | 0.5 (all) | 2.0 |
| level (EWMA dB) | gain step, multipath (level component) | 1.0 | 0.0 |
| level — slow drift | 0.5 dB / 120 s ramp | 83.0 | — |
| PCA recon (k=3) | subcarrier failure, multipath, broadband, variance | 2.0 (all) | 6.0 |
| covariance (corr, rolling) | subcarrier failure, multipath, broadband, variance | 0–10 (window grid) | 0.0 |
| geodesic (raw cov) | gain step (15 s), failure/transient/multipath/variance (0–10 s) | 0–15 | 0.0 |
| CUSUM level | gain step 1 s, drift 83 s, multipath 1 s | 1–83 | 0.0 |
| CUSUM covariance | failure, multipath, broadband, variance | 0 | 0.0 |

Documented blind spots (scope, not failure): correlation-based scores (cov,
PCA) are gain-normalized, so common-mode gain steps/drift are invisible to
them; the level channel cannot see a single-subcarrier failure (median over
56); geodesic cannot resolve a 0.5 dB common-mode drift below covariance
sampling noise; the motion channel sees steps only transiently (its 30 s
background adapts).

Measured FA vs budget: the 1/hr budget is calibrated on ONE 10 min quiet
baseline; on independent realizations motion and PCA run at 2/hr and 6/hr —
tail extrapolation from a single baseline under-covers. Level, covariance,
geodesic, and both CUSUMs measured 0/hr. Honest recommendation: for a hard
1/hr budget, calibrate on ≥3 quiet captures or take the max threshold across
them.

### Typing correctness (ground-truth windows)

6/6 injections typed correctly on all three fields
(persistence / change-kind / scope): gain step → persistent/level-shift/
common-mode; slow drift → persistent/level-shift/common-mode; subcarrier
failure → persistent/shape-change/subcarrier-specific; broadband transient →
transient/variance-change/common-mode; multipath change → persistent/
shape-change/common-mode; variance doubling → persistent/variance-change/
common-mode.

## C. Real-data characterization (soak, exploratory, UNLABELED)

Soak: `acquisition-20261130T032309Z-sustained-20hz/radar2` (30.6 min, 20 Hz,
36,693 gridded samples). Calibration: self-referenced on the soak's QUIETEST
600 s (motion-median scan → window starting at 1080 s), because the soak's
strongest structured episode sits in its opening minutes (motion max 0.230 in
the first 600 s; see csi20-01) and calibrating there would hide everything.

### Event inventory (environmental change candidates; room state unknown)

| method | count | detail |
|---|---|---|
| motion | 1 | 2–6 s, mag 0.230 (opening episode; typing unknown — no pre-window) |
| level | 1 | 445–447 s, transient level-shift, common-mode, mag 1.18 |
| PCA | 7 | 6–586 s cluster: one 416 s persistent variance-change/common-mode (6–422 s), one 48 s persistent level-shift/subcarrier-specific, five short (4–12 s) level-shift events (3 subcarrier-specific, 2 transient) |
| covariance / geodesic / CUSUMs | 0 | nothing above the 1/hr-calibrated thresholds |

Counts by signature: persistent level-shift 5 (3 subcarrier-specific,
2 common-mode), transient level-shift 3 (2 subcarrier-specific), persistent
variance-change 1, unknown 1. **All candidates fall in the first ~10 min** —
the same structured episode csi20-01 documented; the final two-thirds are
stable at the 1/hr budget on every method (events per session third: [9,0,0]).
False-alarm plausibility: with room state unknown these cannot be confirmed or
denied; they are consistent with the known episode, and the detector stability
after t≈600 s matches the csi20-01 finding of ≤0.22 dB environmental drift.
No cause attribution is made.

## D. Practical value for camera-free smart buildings

Actionable event types (mechanism-agnostic operator semantics):

- **Persistent common-mode level-shift** → gain/path change: furniture moved,
  door state, link geometry. Actionable as "recalibrate or verify placement";
  maps directly onto the deployed `CSI_SHIFT` anomaly in `phantom_anomaly.py`
  (same z-score-vs-baseline convention, hold/clear times apply unchanged).
- **Persistent subcarrier-specific shape-change** → hardware fault candidate
  (single-carrier collapse = receiver/chain fault) or narrowband interferer.
  Actionable: flag for hardware check; relates to `CSI_FROZEN`.
- **Transient broadband variance-change** → short disturbance of the link.
  Actionable only in aggregate (rate per hour), never per-instance.
- **Slow drift (CUSUM level)** → slow environmental trend (HVAC, daylight RF,
  building settling). Actionable as a recalibration trigger.
- **Not actionable:** single-sample motion-index excursions (background
  adaptation artifacts) and anything below the FA budget thresholds — noise.

Operator UI (ties to `phantom_anomaly` conventions): show per-channel score
sparklines with the calibrated threshold line; an event list with
onset/duration/magnitude and the three signature tags
(persistence/change-kind/scope); a "candidates this week" counter per
signature type; and hold/clear hysteresis exactly as `Monitor.hold_for` does.
The UI must label every entry "environmental change candidate" — never
occupancy or activity.

## Reproduction

- Library: `phantom_env_intel.py`; tests: `test_phantom_env_intel.py`
  (53 passed; synthetic-injection scope/latency per method, segmentation,
  typing rules, FA on noise, CUSUM quiet, mechanism-agnostic event schema).
- Outputs: `results.json`, `figures/` (synthetic_multipath_response.png,
  soak_detectors.png, soak_event_inventory.png).

## Limitations

- Detection quality is verified on SYNTHETIC injections into synthetic
  soak-like CSI, not on verified real events (soak is unlabeled).
- The synthetic baseline is a model (common-mode + per-carrier wander +
  white noise); absolute thresholds will shift on real quiet captures —
  calibrate per room, per installation.
- Soak calibration is self-referenced (quietest-window heuristic); a
  contaminated "quiet" window would bias thresholds, exactly the
  calibration-contamination caveat from adapt-01.
- Covariance windows quantize latency to 5–10 s; motion's centered background
  leaks ~15 s pre-onset (latency was therefore measured post-onset only).
