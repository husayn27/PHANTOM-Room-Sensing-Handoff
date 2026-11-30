# Phase 4: EXPERIMENTAL periodic-motion pipeline (20261130-periodic-01)

Date: 2026-11-30. Status: **EXPERIMENTAL**. This experiment builds and validates a
pipeline that looks for CANDIDATE periodic components in the 0.1-0.6 Hz band of
20 Hz Wi-Fi CSI (amplitude and sanitized phase). That band overlaps the human
breathing range; nothing here is a breathing measurement.

## Ethics (absolute)

No inference of respiratory rate of a real person, sleep stage, medical
condition, or health status is made or permitted from unattended recordings.
Unlabeled-data findings are CANDIDATE periodic components only, never breathing
measurements. Breathing-specific physical experiments wait for explicit user
participation with an independent reference (protocol in
`docs/PHANTOM_WIFI_CAPABILITIES.md` §9). The live recording
`acquisition-20261130T102440Z-live20` was not touched; only the unlabeled soak
`acquisition-20261130T032309Z-sustained-20hz` was characterized.

## A. Pipeline (`phantom_periodic.py`, numpy/scipy only)

Per 30 s window (600 samples at 20 Hz), in order, with an explicit REJECTION
path (`status="unreliable"` + machine-readable `reasons`):

1. **Quality gates**: window length >= 12 s (bandpass edge safety), max sample
   gap <= 0.5 s, gap fraction <= 5 %, slow-signal/difference-noise SNR >= -6 dB.
2. **Subcarrier selection**: score = candidate-band power fraction x
   log(1 + band power) x correlation-to-leader; top 12 kept.
3. **Channels**: detrended amplitude and sanitized phase (per-packet referenced
   to carrier +1, unwrapped; from `phantom_csi20.sanitize_phase_iq`).
4. **Bandpass**: 4th-order Butterworth filtfilt, 0.08-0.7 Hz (skirt widened
   around the 0.1-0.6 Hz candidate band). Edge-effect budget at 20 Hz: the
   0.08 Hz cutoff has a 12.5 s period, so a 15 s window holds ~1.2 cycles of
   the lowest candidate frequency; filtfilt is zero-phase but pad transients
   dominate below ~12 s, hence the 12 s quality gate. Window-length dependence
   is measured, below.
5. **PCA combining**: first PC of the 12 selected subcarriers per channel
   (sign-fixed). Combining 12 subcarriers gives up to ~10.8 dB array gain over
   the per-subcarrier SNR.
6. **Spectral peak**: full-window tapered periodogram (resolution = 1/window_s,
   the quantity that bounds frequency RMSE); a peak must exceed **8x the local
   in-band median** (band neighborhood excluding +/-3 bins), which suppresses
   pink-noise leakage piling up at the band edge.
7. **Autocorrelation corroboration**: a peak is only kept if the biased
   autocorrelation has a peak (strength >= 0.5) at the spectral period
   (fundamental or one octave, harmonic-checked). Pink noise and short bursts
   fail this; true tones pass with strength ~0.9.
8. **Motion-artifact gate**: burstiness = max/median of 2 s sub-window RMS in
   the 0.6-2 Hz band; reject if > 4. NOTE: an absolute 0.6-2/0.1-0.6 energy
   ratio does NOT transfer to gating on this hardware — Phase 3 measured ~7x
   more 0.5-2 Hz than 0.05-0.5 Hz power even in quiet periods — so the gate is
   relative to each window's own motion baseline.
9. **Multi-subcarrier agreement**: fraction of the 12 selected subcarriers whose
   dominant in-band period is within 12 % of the PC1 period; require >= 0.5.
10. **Confidence**: 0.45 x prominence term + 0.35 x (1 - normalized spectral
    entropy) + 0.20 x agreement; require >= 0.35.

## B. Synthetic validation (the core)

CSI-like synthetic: 56 subcarriers, 20 Hz, correlated noise (AR(1) common-mode
+ per-subcarrier white), injected tones at 0.15/0.25/0.4/0.55 Hz with
log-normal per-subcarrier coupling, at per-subcarrier in-band SNRs of
+6 / -3 / -9 dB, plus motion-burst and gain-drift variants. **Caveat: this
noise model is NOT RF noise; all synthetic numbers are an upper bound.**

Operating curve (64 windows per SNR, 60 s windows):

| per-subcarrier SNR | detection rate | freq RMSE (Hz, when detected) |
|---|---|---|
| +6 dB (high) | 1.000 | 0.000 |
| -3 dB (medium) | 0.641 | 0.000 |
| -9 dB (low) | 0.016 | 0.000 |

The detection cliff sits between 0 and -6 dB per-subcarrier SNR after the
~10.8 dB combining gain. RMSE is 0.000 because detections land on the exact
periodogram bin (resolution 1/60 s = 0.0167 Hz) — the resolution floor, not
accuracy beyond it.

False-alarm controls (60 windows each): **pure noise 0.000, motion-only
bursts 0.000.**

Window-length dependence (0.25 Hz, -3 dB, 24 windows each): **15 s: 0.208,
30 s: 0.458, 60 s: 0.875.** Longer windows dominate both via frequency
resolution and autocorrelation corroboration; 15 s windows are marginal at
medium SNR, consistent with the edge-effect budget above.

Channel sensitivity (-3 dB, 24 windows each): **amplitude 0.750, phase
0.667** — comparable; the pipeline evaluates both channels per window and
keeps the higher-confidence one.

Gain drift (3 % slow sinusoidal gain) does not prevent detection at high SNR
(test `test_gain_drift_still_detected`).

## C. Unlabeled soak characterization

Soak: `recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz`
(30.6 min, 36,611 packets; UNLABELED, room state unknown, no reference
sensor). 121 sliding windows (30 s window, 15 s hop):

* **Quality gates passed: 121/121** (0 rejected — the 20 Hz stream is regular;
  median window SNR estimate well above the -6 dB floor).
* **Candidate components: 0/121.** All 121 windows rejected with "no spectral
  peak clearing prominence floor in 0.1-0.6 Hz" (the local-8x-median periodogram
  floor plus autocorrelation corroboration). The soak's low-frequency content
  is slow drift (PC1 autocorrelation peak ~8 s lag, strength ~0.23), not a
  stable periodic component in 0.1-0.6 Hz.
* **Sanity check that the pipeline CAN fire on this data**: injecting a
  synthetic 0.25 Hz tone (0.15 x window std) into the first soak window yields
  a candidate at 0.267 Hz (nearest 1/30 s bin), confidence 0.86, agreement
  1.00 — so the zero count is a property of the soak, not a dead pipeline.

This is reported plainly: on this unlabeled soak the pipeline finds **no
candidate periodic components**. No conclusion about room occupancy or any
person follows; the room state is unknown and there is no reference.

## D. Figures (`figures/`)

* `candidate_timeline.png` — confidence and candidate-period timeline across
  the soak; all 121 windows rejected (confidence ~0), zero candidates.
* `candidate_window.png` — research figure layout (PC1 time series, spectrum
  with candidate-band shading, autocorrelation, per-subcarrier agreement,
  quality flags). Because the soak yielded zero candidates, this panel is
  rendered on the **synthetic-tone-injected** soak window and is watermarked
  as such; it is a validation demo, NOT a detection. Both figures carry
  EXPERIMENTAL watermarks.

## E. Compute cost / Pi 5 feasibility (estimates)

Measured on this Mac (arm64): **median 16.1 ms, p95 32.1 ms per 30 s window**;
window memory ~0.54 MB (amplitude + phase, float64). A 30 s window every 15 s
uses <0.1 % of one core. A Pi 5 (roughly 3-6x slower per core for NumPy
SVD/FFT at this size) remains comfortably real-time at 20 Hz BY THIS ESTIMATE —
Pi 5 timing was not measured; these are estimates.

## F. Tests

`python3 -m pytest -q test_phantom_periodic.py` -> **15 passed**: known-
frequency recovery within 0.02 Hz at high SNR (0.15/0.25/0.4/0.55 Hz),
pure-noise and motion-burst rejection, short-window and gap quality-gate
rejection, agreement-score behavior (coherent >> incoherent), bandpass edge
attenuation, autocorrelation period/harmonic handling, spectral-entropy
confidence, gain-drift robustness.

## Caveats

* Synthetic noise is a correlated-Gaussian model, NOT RF noise; operating
  curves are upper bounds.
* Frequency accuracy is bounded by 1/window_s bin resolution (0.0167 Hz at
  60 s); finer estimation would need a sub-bin estimator and is future work.
* The motion gate threshold (burstiness > 4) is tuned on synthetic bursts;
  labeled fast-motion trials are required before trusting it on real motion.
* The soak is unlabeled; zero candidates says nothing about whether the room
  contained a stationary person, and a nonzero count would not have either.

## Reproduction

* Module: `phantom_periodic.py` (pipeline + synthetic generator + driver;
  `python3 phantom_periodic.py` regenerates `results.json` and `figures/`).
* Tests: `test_phantom_periodic.py` — 15 passed.
* Inputs: `phantom_csi20.py` (loader, `sanitize_phase_iq`), Phase 3 report
  `experiments/wifi-research/20261130-csi20-01/REPORT.md`.
