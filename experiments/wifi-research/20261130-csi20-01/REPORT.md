# Phase 3: Native 20 Hz CSI Analysis (20261130-csi20-01)

Date: 2026-11-30. Scope: SIGNAL-LEVEL only. The 30.6 min 20 Hz soak
(`acquisition-20261130T032309Z-sustained-20hz`) is UNLABELED; nothing here is an
occupancy or activity claim.

## 1. Format audit

* Format: `CSI_B64,` compact base64 rows (`type_b64` header), 115200 baud console.
* 56 logged subcarrier amplitudes (carriers -28..-1, +1..+28, HT20 L-LTF set, matching
  `csi_metrics.CARRIERS`).
* **I/Q: PRESERVED.** The compact format base64-encodes the same 256 signed bytes the
  legacy text `CSI_DATA` rows carried (128 interleaved I/Q pairs = 64 carriers,
  k = -32..31). Every `csi_packet` journal event stores the full raw line in
  `raw_hex`, so per-carrier complex I/Q (and therefore phase) is fully recoverable
  offline. Verified by `phantom_csi20.iq56_from_payload` reproducing the logged
  amplitudes exactly (hypot(I,Q), test `test_iq56_matches_logged_amplitudes`).
* RSSI: pinned at -60 dBm (min -60, max -59) — effectively constant; TX-RX geometry
  fixed for the whole soak.
* Rate/gaps (from the unwrapped radio clock over 1834.6 s, 36,611 packets):
  mean rate 19.955 Hz, median dt 50.0 ms, p99 dt 52.7 ms, max dt 101.9 ms,
  83 lost TX packets (0.23 % loss), inter-packet jitter 2.46 ms.
  The 20 Hz stream is regular enough that uniform-grid resampling is a mild
  interpolation, not a reconstruction.

## 2. 20 Hz vs decimated 5 Hz on the same soak

Decimation: every k-th packet by TX sequence counter, k from the radio clock
(mirrors `phantom_adaptive.at_training_rate`; k = 4, kept 9,147 of 36,611).

### Is there real signal energy above 2.5 Hz?

Doppler band energies (full soak, 4 s STFT windows, all 56 subcarriers):

| band | mean energy | fraction of 0.05-10 Hz power |
|---|---|---|
| 0.05-0.5 Hz | 0.0845 | 3.1 % |
| 0.5-2 Hz | 0.5981 | 22.0 % |
| 2-6 Hz | 1.1855 | 43.6 % |
| 6-10 Hz | 0.8575 | 31.5 % |

The raw fraction above 2.5 Hz is 0.7496 — but the controls decide what that means:

* white-noise (flat spectrum) expectation: 0.775
* time-shuffled surrogate (destroys temporal structure, keeps amplitude statistics):
  0.8238 mean, 0.8259 p95
* **excess of real over surrogate: -0.074 (negative)**

The 2.5-10 Hz band contains NO detectable structured energy: it is consistent with
white amplitude noise, and actually carries *less* power than the shuffled surrogate
(the real signal's energy is concentrated at low Doppler). See
`figures/spectrogram_comparison.png` — the 20 Hz panel shows no features above 2.5 Hz
that the 5 Hz panel does not alias into its own band, and `figures/doppler_band_energy.png`.

### Timing resolution

* Timing quantum: 50 ms at 20 Hz vs 200 ms at 5 Hz (4x gain).
* Transient rise times (strongest isolated residual events; small sample, n = 7):
  median rise-to-peak 0.65 s measured natively vs 0.4 s when decimated — decimation
  both quantizes (0.2 s steps) and biases short rises. Treat as indicative, not
  precise, given the small unlabeled sample.
* `figures/transient_detail.png`: the 5 Hz trace visibly clips the onset and peak
  shape of the strongest transient.

### Feature deltas (rate-dependent by construction — noted honestly)

* Consecutive-frame subcarrier-shape correlation: 0.99854 (20 Hz, 50 ms spacing) vs
  0.99793 (5 Hz, 200 ms spacing). Motion metric (1 - corr): 0.00146 vs 0.00207.
  The 5 Hz value is ~1.4x higher purely because packets are farther apart; this
  confirms why `at_training_rate` decimation is required before feeding 5 Hz-trained
  experts.
* Fine temporal variance (mean over subcarriers): 0.5 s window 3.23 (20 Hz) vs
  2.15 (5 Hz — only 2-3 samples per window, biased low); 4 s window 3.68 vs 4.28
  (drift leaks in at the wider window). Sub-second windows are only meaningful at
  20 Hz: the 0.5 s scale is where the rate adds genuinely new feature resolution
  (window-to-window CV 0.42 at 0.5 s vs 0.25 at 4 s).

## 3. Native 20 Hz feature summary over the full soak (UNLABELED)

`figures/soak_summary.png`:

* Motion intensity index (30 s slow-median background, 1 s windows): mean 0.072,
  p95 0.0996, max 0.230 (arbitrary units). There are clear structured episodes in
  the timeline — the soak was NOT static — but they are unlabeled.
* Environmental change (60 s windows vs first-5 % reference, dB): |level| max 0.22 dB,
  end drift -0.19 dB, shape RMS max 0.18 dB. The RF environment was very stable;
  no gain/environment confound of consequence.
* PCA: first temporal mode explains 97.1 % of variance (common-mode breathing of the
  whole amplitude matrix); modes 2-4 are 0.8 %, 0.18 %, 0.10 %.
* Sanitized phase (referenced to carrier +1 per packet, unwrapped in time): mean
  1-second phase coherence 0.999 — the sanitized phase is stable and therefore usable;
  I/Q availability is confirmed in practice, not just in format.

## 4. Honest conclusion

What 20 Hz actually adds for THIS hardware/format:

1. **Timing, not spectrum.** The 2.5-10 Hz Doppler band is noise on this soak
   (negative excess vs shuffled surrogate). No evidence of fast human-motion Doppler
   that 5 Hz would miss. Doppler separation of motion *types* above 2.5 Hz is not
   supported by this data.
2. **4x timing quantum (50 ms)** for transient onset/peak localization, and unbiased
   sub-second (0.5 s / 1 s) variance features — real gains for latency and
   responsiveness of any downstream detector.
3. **Rate-matched features.** Consecutive-packet correlation/motion metrics shift
   ~1.4x between rates by construction; native 20 Hz experts (or `at_training_rate`
   decimation) are mandatory before mixing rates.
4. **Phase is available.** I/Q survives the compact format, so phase sanitization
   (implemented: `sanitize_phase_iq`) and phase-difference features are on the table
   for future work — this was the main risk the format audit needed to clear.

What 20 Hz cannot add:

* No phase-derived features were lost (I/Q preserved), so nothing is blocked there.
* It cannot manufacture Doppler content the RF link does not produce: with the
  current link geometry and 20 MHz HT L-LTF CSI, meaningful motion energy lives
  below ~2 Hz in this room, so the extra Nyquist headroom is presently headroom for
  noise. If faster motion (falls, gestures) matters, validate with LABELED fast-motion
  trials before claiming the 2.5-10 Hz band is useful.

Caveats: soak is unlabeled (room state unknown); transient sample is small;
band-energy fractions depend on STFT window (4 s) and noise-floor conventions;
surrogate count is 8 (indicative, not a tight p-value).

## Reproduction

* Module: `phantom_csi20.py` (streaming loader, decimation, STFT, bands, PCA,
  background/motion index, covariance, fine variance, environmental change,
  sanitized phase). Tests: `test_phantom_csi20.py` — 14 passed.
* Analysis driver: `csi20_phase3_analysis.py`; outputs: `results.json`, `figures/`
  (spectrogram_comparison.png, doppler_band_energy.png, transient_detail.png,
  soak_summary.png; total dir < 1 MB).
