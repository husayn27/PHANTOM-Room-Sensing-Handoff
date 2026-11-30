# Phase 2 (sigproc-01): CSI signal-representation screen

Date: 2026-11-30. Module: `phantom_csi_reps.py` (pure numpy/scipy). Tests:
`test_phantom_csi_reps.py` — 34 passed. Reproduce: `python3 phantom_csi_reps.py`
(writes `results.json` + `figures/`). No commits made; no serial access; the live
acquisition `20261130T102440Z-live20` was NOT touched. Soak
(`20261130T032309Z-sustained-20hz`) remains UNLABELED — all real-data content here
is exploratory stability characterization, not occupancy.

## 1. What was screened, and why

Every representation maps a window (amplitudes [80,56], I/Q [80,56], 20 Hz) to one
scalar MOTION INDEX, so a single table can compare motion retention vs
environmental sensitivity. Motion band 0.25-2 Hz (csi20-01: meaningful motion
energy lives below ~2 Hz on this link; 2.5-10 Hz is noise). Windows 4 s, hop 2 s.

Included (physically/statistically justified for a single TX-RX pair, 56 HT20
L-LTF subcarriers, 20 Hz, indoor bedroom): raw amplitude (baseline),
gain-normalized amplitude (AGC rejection; mirrors deployed features), common-mode
removal and PCA residual (the soak's top PCA mode is 97.1% common-mode),
complex I/Q (information upper bound), sanitized phase + adjacent/reference
phase differences (I/Q verified preserved; coherence 0.999; CFO-canceling),
median/low-pass adaptive filtering, Haar wavelet motion-band reconstruction
(pywt NOT installed — numpy Haar DWT implemented in-module), STFT band ratio,
lag autocorrelation, spectral entropy, multi-scale fine variance (0.5/1/4 s,
csi20 conventions), adaptive background subtraction (csi20 semantics), the
deployed subcarrier-correlation metric, and two-sided CUSUM on the motion index.

Excluded, with reasons:
- ICA: 56 subcarriers are frequency samples of ONE SISO channel, not a sensor
  array; there is no mixture to unmix. Also iterative/nondeterministic.
- Full BOCPD: the decision needed is "did a step occur"; CUSUM answers that at
  ~50x lower cost with no uncalibratable run-length prior on unlabeled data.
- Deep/autoencoder representations: no labeled data.

## 2. Synthetic perturbation screen (the core measurement)

Synthetic CSI (per-subcarrier Rician, levels 5-31 and 8% noise matching the
soak), injected Doppler 0.3-2 Hz (walking-scale: 20% amplitude + 0.4 rad phase
on 40% of subcarriers, active in the middle half of each 120 s run), 4 seeds.
Detectability d' (motion vs no-motion windows). Retention = 20*log10(d'_perturbed
/ d'_clean); 0 = unaffected, negative = motion lost. Inflation = std ratio of the
no-motion control index under perturbation (>1 = false-motion risk).

### Retention (dB) and false-motion inflation

| representation | d' clean | gain drift | gain step | common mode | multipath drift | inflation max (which) |
|---|---|---|---|---|---|---|
| raw_amplitude | 11.09 | -0.7 | **-11.8** | -4.2 | -0.0 | **54.1** (gain step); 19.4 common mode |
| amp_gain_normalized | 11.05 | +0.0 | +0.0 | -4.3 | +0.0 | 2.8 (common mode) |
| common_mode_removed | 11.05 | +0.0 | -0.0 | -4.3 | -0.0 | 2.8 |
| pca_residual | 10.76 | +0.0 | -0.0 | -4.4 | +0.0 | 1.4 |
| complex_iq | 11.26 | -0.6 | **-10.6** | -1.3 | -1.0 | **39.9** (step); 24.8 CM; 22.2 drift |
| sanitized_phase | 11.49 | +0.0 | +0.0 | -6.6 | -3.2 | **21.6** (CM); 13.6 drift |
| phase_diff_adjacent | 11.30 | +0.0 | +0.0 | -2.2 | -1.7 | **40.6** (drift); 33.9 CM |
| phase_diff_reference | 11.49 | +0.0 | +0.0 | -6.6 | -3.2 | 21.6 (CM); 13.6 drift |
| median_residual | 10.71 | -0.9 | **-11.1** | -2.8 | +0.0 | 10.1 (step) |
| lowpass_smooth | 11.02 | -0.0 | +0.0 | -5.2 | -0.0 | 4.7 (CM) |
| wavelet_haar_motion | 10.85 | -0.0 | +0.0 | -3.9 | -0.0 | 3.4 (CM) |
| stft_band_ratio | 7.54 | +0.0 | -0.0 | -1.3 | -0.0 | 3.1 (CM) |
| autocorr_lag | 5.67 | -0.0 | -0.0 | **-9.7** | -0.0 | 2.5 (CM) |
| spectral_entropy | 9.02 | +0.0 | +0.0 | -0.9 | +0.0 | 3.8 (CM) |
| fine_variance | 10.42 | -0.0 | -0.0 | -5.0 | -0.0 | 2.2 (CM) |
| adaptive_background | 10.75 | -0.0 | +0.0 | -4.9 | +0.0 | 2.6 (CM) |
| subcarrier_correlation | **2.76** | -0.0 | +0.0 | -0.4 | +0.0 | **1.02** |
| cusum | **-0.22** | +0.0 | +0.0 | **+121.3** | +0.0 | 1.0 |

### Honest negative results

1. **CUSUM is not a motion detector.** d' ≈ 0 on oscillatory Doppler (by design:
   a zero-mean oscillation does not accumulate), and it fires on the common-mode
   interferer (+121 dB "retention" = false detection). Keep CUSUM only as a
   step/change-point layer on a stabilized index, never as the motion feature.
2. **Phase representations inflate badly under environmental perturbation**
   (13-40x false-motion std under common-mode/multipath drift). Phase retains
   motion (d' 11.3-11.5, immune to gain) but drifting multipath IS phase motion;
   phase cannot separate the two without further structure.
3. **Raw amplitude and raw complex I/Q are gain-hostage**: a 1.5x gain step costs
   ~11 dB of detectability and inflates the quiet-room index up to 54x. Any
   amplitude rep must be gain-normalized first (confirms the deployed design).
4. **subcarrier_correlation is robust but weak**: lowest inflation (1.02) but d'
   only 2.76 — consistent with improve-01's finding that the deployed correlation
   family drifts/fails on whole blocks; robustness here is partly insensitivity.
5. **autocorr_lag and common-mode interference don't mix** (-9.7 dB): a
   low-frequency common oscillation is exactly what lag-autocorrelation detects.
6. No representation beat ~11.5 d' — the injected-motion ceiling is set by the
   40%-of-subcarriers dilution, not by the transform; transforms trade
   robustness, not peak sensitivity.

## 3. Unlabeled soak characterization (exploratory, no occupancy claims)

30.6 min, 0% gaps, 20 Hz regular grid. Windowed-index stability:

- Gain-normalized reps are ~1000x more stable in absolute drift than raw
  amplitude (drift/h -8.9e-6 vs -0.073); raw amplitude and median_residual carry
  the soak's slow level drift (median_residual drift -0.93/h — it re-injects
  whatever the median removes, so it tracks gain: avoid for env-invariance).
- PCA top-mode concentration: raw amplitude 0.97 (reproduces csi20-01's 97.1%
  common-mode), gain-normalized drops it to 0.27, pca_residual to 0.16.
- Common-mode fraction: raw 0.88, gain-normalized/common-mode-removed/
  pca_residual/wavelet ≈ 0.00, complex_iq 0.44, phase 0.01-0.21.
- Spectral entropy of transformed streams: all ≈ 0.84-0.95 (noise-dominated on
  the unlabeled soak; consistent with csi20-01's surrogate finding).
- Index CV over the soak: pca_residual 0.10, adaptive_background 0.10,
  amp_gain_normalized 0.12, autocorr_lag 0.13 — the most temporally stable;
  sanitized_phase CV 0.74 (phase wanders even when "empty" — matches the
  synthetic inflation result).

## 4. Compute cost (Mac, measured; Pi 5 = ESTIMATE via the 4-8x convention in
`docs/PHANTOM_PI5_COMPATIBILITY.md` — no Pi hardware has run any of this)

Budget: 0.4 s decision hop (2.5 Hz). All representations pass on Mac; all pass
the Pi-5 estimate with >15x margin. Memory peaks 0.2-277 KiB per call — trivial.

| representation | Mac ms/4s-window | Pi 5 est ms | peak KiB | Pi verdict |
|---|---|---|---|---|
| raw_amplitude | 0.000 | 0.00 | 0.2 | FITS |
| amp_gain_normalized | 0.021 | 0.08-0.17 | 72 | FITS |
| common_mode_removed | 0.040 | 0.16-0.32 | 107 | FITS |
| complex_iq | 0.008 | 0.03-0.07 | 71 | FITS |
| fine_variance | 0.070 | 0.28-0.56 | 110 | FITS |
| subcarrier_correlation | 0.079 | 0.32-0.63 | 107 | FITS |
| autocorr_lag | 0.087 | 0.35-0.70 | 107 | FITS |
| spectral_entropy | 0.120 | 0.48-0.96 | 108 | FITS |
| phase_diff_adjacent | 0.175 | 0.70-1.40 | 240 | FITS |
| sanitized_phase | 0.195 | 0.78-1.56 | 246 | FITS |
| phase_diff_reference | 0.201 | 0.80-1.61 | 245 | FITS |
| wavelet_haar_motion | 0.237 | 0.95-1.89 | 277 | FITS |
| stft_band_ratio | 0.325 | 1.30-2.60 | 180 | FITS |
| pca_residual | 0.459 | 1.84-3.67 | 238 | FITS |
| lowpass_smooth | 0.470 | 1.88-3.76 | 75 | FITS |
| median_residual | 1.583 | 6.3-12.7 | 71 | FITS |
| adaptive_background | 2.579 | 10.3-20.6 | 176 | FITS |
| cusum | 2.613 | 10.5-20.9 | 178 | FITS |

Compute is a non-issue at this scale (80x56); even 20 Hz per-packet streaming
(50 ms budget) fits everything on the Pi estimate except possibly nothing.
Representation choice should be driven by robustness, not cost.

## 5. Recommendations

| Phase | Carry forward | Why | Leave behind |
|---|---|---|---|
| 3 (stationary presence) | pca_residual, adaptive_background, fine_variance, stft_band_ratio, spectral_entropy | high d' (7.5-10.8), gain-immune, low inflation (1.4-3.8), most stable on soak (CV 0.10-0.20) | cusum (d' 0; use only as step layer), subcarrier_correlation alone (d' 2.8) |
| 4 (periodic motion / breathing) | sanitized_phase + phase_diff_adjacent AS SECONDARY features, stft_band_ratio, spectral_entropy | phase retains motion best (d' 11.3-11.5) and is gain-immune; entropy/band-ratio are the most CM-robust amplitude features | phase as a PRIMARY occupancy feature (13-40x environmental inflation — honest negative) |
| 5 (environment invariance) | gain normalization as a mandatory front-end; pca_residual; subcarrier_correlation as a robustness anchor; wavelet_haar_motion | gain step destroyed raw reps (-11 dB, 54x inflation); normalized reps exactly 0.0 dB under gain drift/step; pca_residual has lowest soak drift and PCA concentration | raw_amplitude, raw complex_iq, median_residual (gain-hostage), autocorr_lag (CM-fragile) |

Stacking suggestion for Phase 3+: gain-normalize -> pca_residual (structure) +
spectral_entropy or stft_band_ratio (tonality) + CUSUM on the stabilized index
(step events only). Phase reps enter only when a labeled breathing/fast-motion
protocol exists to calibrate their environmental inflation.

## 6. Caveats

Synthetic perturbations are models, not measurements: gain step (1.5x), common
mode (0.13/0.4 Hz, 15% of mean level), multipath drift (correlated phase random
walk) are plausible but uncalibrated to labeled bedroom events. d' uses 4 s
windows and pooled std; 4 seeds (indicative). Injected-motion depth (20%)
approximates soak residuals but the soak is unlabeled. Pi numbers are estimates.
ICA/BOCPD exclusions are argued a priori, not measured.
