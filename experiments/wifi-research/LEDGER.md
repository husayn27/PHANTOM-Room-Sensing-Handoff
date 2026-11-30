# PHANTOM experimental ledger — cycle 3 (2026-11-30)

Running record of hypotheses, configurations, results, failures, and limitations.
One entry per study, newest at the bottom. Cycle-2 studies are summarized in
`experiments/wifi-research/20261130-eval-01/REPORT.md`; this ledger continues
from commit 8db7731 (cycle-3 checkpoint).

## Registered hypotheses carried into cycle 3 (from eval-01)

- H1: correlation-structure features fix the empty-room false-occupied mode
  (+0.112 F1, FPR 0.333->0.056 observed; CI includes 0; fold B03 -0.06).
- H2: confidence-weighted/learned fusion repairs single-radar failure
  (0.868/0.886 -> 0.981/1.000 observed; CI includes 0).
- H3: native 20 Hz buys latency via sub-second windows, not spectrum.
- H4: I/Q phase (coherence 0.999) enables a phase-domain breathing experiment.
- H5 (new, cycle 3): single-link Fresnel-zone crossing detection is feasible
  on the current hardware (docs/PHANTOM_WIFI_SPATIAL.md).

## Standing constraints (cycle 3)

- Live acquisition `recordings/bedroom/acquisition-20261130T102440Z-live20`:
  OFF LIMITS to analysis (room may be occupied; unlabeled by policy).
- Permitted unlabeled data: `acquisition-20261130T032309Z-sustained-20hz` soak.
- No auto-labeling, no empty-room calibration, no health inference, no audio.
- Adoption rule for any model change: gain >= +0.05 macro F1, CI excluding 0,
  positive in all folds (run-03 rule); deployed models stay default otherwise.

## Entries

### 2026-11-30 dataset-01 — public CSI dataset assessment (Phase 6, DONE)

- Config: web survey of 10+ public CSI datasets; one download (ESP32 Strohmayer
  & Kampel 2023, Zenodo 8021099, ~34 MB, gitignored datasets/public/,
  md5-verified, non-commercial research license).
- Result: no public dataset matches PHANTOM's configuration (ESP32 1x1, 56
  HT-LTF bins, 20 Hz, complex I/Q). Intel 5300/Atheros datasets differ in
  antennas, subcarrier mapping, rate (1.5-50x), and amplitude units; all
  multi-antenna feature families are unreproducible on our link. Pretrain ->
  adapt verdict WEAK TO NEGATIVE; defensible only as feature-level transfer
  with hardware-invariant window features decimated to 20 Hz, and cannot
  replace the labeled bedroom trials or unlock H4.
- Verdicts: ESP32 Strohmayer USE (amplitude-only rasters, tiny); WiMANS
  USE_WITH_CAVEATS (0-user + multi-person labels we lack; Kaggle registration
  blocker); WiAR USE_WITH_CAVEATS (no license, 918 MB); SignFi/Widar3.0/WiHF
  SKIP. NIST breathing-manikin dataset noted as method reference for H4.
- Artifact: docs/PHANTOM_PUBLIC_CSI_DATASETS.md.
- Limitation: registration-gated datasets were assessed from papers/metadata
  only, not inspected.

### 2026-11-30 periodic-01 — candidate periodic-motion pipeline (Phase 4, DONE)

- Config: quality-gated 0.1-0.6 Hz candidate-component detector on amplitude +
  sanitized phase; synthetic validation (56 carriers, correlated noise, known
  frequencies/SNRs, motion bursts) + unlabeled soak characterization.
- Result: synthetic detection 1.000/0.641/0.016 @ +6/-3/-9 dB in-band SNR;
  RMSE 0.000 Hz when detected; 0/120 false alarms on noise/motion controls;
  15 s/30 s/60 s windows: 0.21/0.46/0.88 @ -3 dB. Soak: 0/121 candidates (slow
  drift, not periodic; injection sanity check confirms pipeline sensitivity).
- Verdict: pipeline ready for E7 paced-breathing validation; soak provides no
  evidence of periodic content (reported as absence, not as empty room).
- Caveat: synthetic correlated-Gaussian noise is not RF noise — operating curve
  is an upper bound.
- Compute: 16.1 ms median per 30 s window (Mac); Pi 5 estimate favorable.
- Artifacts: phantom_periodic.py (15 tests), experiments/wifi-research/20261130-periodic-01/.

### 2026-11-30 corr-01 — corr-only mechanism study (Phase 8, DONE)

- Config: identical 54 windows/folds as improve-01; mechanism + calibration on
  training folds; ONE pre-declared held-out pass (corr_only, corr+phase,
  corr+temporal_cv, corr+fft; conditional architecture rules did not trigger).
- Result: corr protection is directional, not drift-freedom — B01 drift pushes
  motion_index down (calmer), away from occupied; corr omits the band variance
  levels the deployed RF leans on; group is exactly gain-invariant, 6/7
  permutation-invariant. Calibration: ECE 0.053 vs deployed 0.103.
- Held-out: corr_plus_fft_rf 0.926 (+0.152 [-0.017, +0.460], FPR 0.056) — best
  CSI-only to date, still fails adoption rule (CI touches 0, B03 -0.06).
  corr+phase hurts (-0.040). KEEP_DEPLOYED_RF stands.
- Blocker: session stability needs a second labeled session (protocol E1).
- Artifacts: phantom_corr_study.py (8 tests), experiments/wifi-research/20261130-corr-01/.

### 2026-11-30 temporal-01 — entry/exit temporal reasoning (Phase 9, DONE)

- Config: end-to-end latency decomposition + four candidate families
  (dual-timescale, SPR, 3-state HMM, CUSUM fast path), single pre-declared
  held-out pass, tuning on training folds (n=1 transition sequence per fold).
- Result: 4 s causal window + slow posterior decay dominate (13.6 s exits;
  tracker dwell 0.0 s; inference/cadence/acquisition negligible). Coexistence:
  fast CSI paths inherit B01 drift (EMPTY occupied fraction 0.31-0.35 vs 0.005
  deployed) and add false transitions; the stable CUSUM path detects 0/2
  exits. Fast and stable coexist in no family.
- Verdict: KEEP_DEPLOYED_TRACKER. Blocker: n=2 planned-cue trials; E4 in the
  validation protocol updated with the measured-crossing design (>= 5 trials,
  >= 2 sessions, native 20 Hz, drifted-empty condition scored).
- Artifacts: phantom_temporal_study.py (15 tests),
  experiments/wifi-research/20261130-temporal-01/.

### 2026-11-30 sigproc-01 — representation screen (Phase 2, DONE)

- Config: 18 representations -> scalar motion index; synthetic Rician CSI
  matched to the soak; perturbations: gain drift/step, common mode, multipath
  drift; motion retention d' vs false-alarm inflation. Soak characterization
  exploratory only.
- Result: gain normalization mandatory (raw amp/IQ -11 dB under gain step,
  40-54x inflation); pca_residual best compromise (d' 10.8, inflation 1.4x);
  phase reps best retention (11.3-11.5) but 13-40x inflation (secondary only);
  subcarrier_correlation robust but weak (d' 2.76); CUSUM not a motion
  detector. ICA/BOCPD excluded with reasons.
- Compute: all fit the 0.4 s budget with >15x margin at Pi 5 estimates.
- Carry-forward: Phase 3 candidates = pca_residual, adaptive_background,
  fine_variance, stft_band_ratio, spectral_entropy; Phase 5 front-end = gain
  norm + pca_residual + corr anchor.
- Artifacts: phantom_csi_reps.py (34 tests),
  experiments/wifi-research/20261130-sigproc-01/.

## 20261130-phase13-01 — live workspace panels (sanitized phase + periodic candidate)
- Question: can the Studio workspace surface the new phase/periodic capability
  live, honestly labeled, without touching the deployed decision path?
- Design: server-side additions to phantom_wifi.diagnostics (phase decode from
  journal raw_hex via phantom_csi20.iq_from_line + sanitize_phase_iq, wrapped
  ±π for display, 1 s coherence scalar; phantom_periodic.analyze_window on the
  live 30 s window), canvas panels in phantom_wifi_ui.js reusing existing
  heatmap conventions; EXPERIMENTAL tags; candidate labeled research-detection-
  only. No model or decision changes.
- Verified: 30/30 tests in test_phantom_wifi.py + test_phantom_csi20.py
  (5 new: iq_from_line roundtrip, phase decode/stability from synthetic
  payloads, unavailable-without-payloads, synthetic periodic candidate
  integration, JSON-safety). Real 30 s soak window: phase 599/599 packets,
  coherence 0.998; periodic correctly NO CANDIDATE (no spectral peak), 32 ms;
  full diagnostics 331 ms per tick.
- Artifacts: phantom_wifi.py, phantom_wifi_ui.js, phantom_app.html,
  phantom_csi20.py (public iq_from_line), test_phantom_wifi.py.

## 20261130-novelty-01 — literature comparison + defensible contributions (Phase 16)
- Question: what does the published Wi-Fi sensing / fusion literature already do,
  and what can PHANTOM defensibly claim as contribution?
- Design: desk research only (web sources; no recordings re-analyzed); honesty
  frame ESTABLISHED / PHANTOM VALIDATED / EXPERIMENTAL / GAP matching the handoff;
  13-capability comparison table vs foundational, respiration, localization and
  ESP32-ecosystem columns; 48 references (one flagged unverified, re-verify before
  external use).
- Headline: defensible today = 20 Hz complex-CSI ESP32 transport engineering with
  measured reliability envelope; live cross-modal disagreement monitoring; open
  evidence-linked Studio; honest pre-registered methodology incl. rejected
  variants; quantified cross-environment failure instance. Cannot claim: novel
  algorithm, SOTA accuracy, validated breathing, cross-room, localization,
  multi-person. Top gap: disagreement-as-sensor-health.
- Artifacts: docs/PHANTOM_RESEARCH_COMPARISON.md.

## 20261130-pi5bench-01 — cycle-3 Pi 5 readiness benchmarks (Phase 15)
- Question: do the cycle-3 Wi-Fi additions (csi representations, live phase
  decode, periodic analysis) still fit the Pi 5 real-time budgets, quantified
  with MAC-MEASURED timings on a real 30 s soak window?
- Design: phantom_pi5_bench.py (stdlib+numpy+scipy, deterministic, median of 9)
  on the last contiguous 30 s (599 csi_packet events) of the sustained-20 Hz
  soak; per-representation series cost, diagnostics total/per-component,
  analyze_window standalone; Pi 5 figures ESTIMATE at the doc's 5-8x convention.
- Headline: worst rep cusum 3.26 ms/4 s window (Pi 5 EST 16-26 ms) — verifies
  sigproc-01's >15x-margin claim; diagnostics total 123 ms incl. 84 ms phase
  decode (599 pkts) + 9 ms periodic; full live tick with additions ~36 ms
  MAC-MEASURED -> EST 180-290 ms on Pi 5, 0.4 s hop budget holds (ESTIMATE,
  ~1.4-2.2x margin); diagnostics refresh (EST 615-985 ms) must stay off the
  per-hop path.
- Artifacts: phantom_pi5_bench.py, test_phantom_pi5_bench.py (5 tests),
  experiments/wifi-research/20261130-pi5bench-01/,
  docs/PHANTOM_PI5_COMPATIBILITY.md section 6.

## 20261130-fusionq-01 — deployed CSI probability calibrator + advisory fusion quality (Phase 12)
- Question: can the deployed CSI model's raw p_occupied be calibrated on training
  folds only, and surfaced live as advisory fusion-quality indicators, without
  touching any decision path?
- Design: isotonic calibrator (Platt fallback if degenerate) fitted ONLY on
  out-of-fold inner leave-one-block-out training-fold predictions of the
  deployed-features RF (identical protocol to corr-01's calibration study;
  held-out windows never scored); phantom_app loads calibrator.json gracefully,
  adds p_occupied_calibrated to the Wi-Fi comparison path and decision_history
  (wifi only) plus a fusion_quality state block (calibrator status, training-fold
  ECE raw vs calibrated, corr-01 reference ECEs, trailing 30-min disagreement
  stats, fraction of disagreements with CSI raw confidence < 0.5); one
  ADVISORY / EXPERIMENTAL card on the Wi-Fi page.
- Result: isotonic, n=414 training-fold predictions; training-fold ECE raw
  0.103 -> calibrated 0.016 (in-sample on fitting predictions, optimistic sanity
  check, not an honest generalization estimate). corr-01 reference ECEs:
  corr_only_rf 0.053, deployed_features_rf 0.103. Deployed fusion, labels,
  occupancy and fusion weights bit-identical with and without the artifact
  (tested).
- Verdict: ADVISORY ONLY. Calibrated display values and monitoring indicators
  live; deployed adaptive fusion stays the default (CI rule) and is unchanged.
- Artifacts: phantom_fusionq.py, experiments/wifi-research/20261130-fusionq-01/
  (calibrator.json, results.json, REPORT.md), phantom_app.py, phantom_app.html,
  phantom_wifi_ui.js, test_phantom_fusionq.py (10 tests).

## 20261130-invariant-01 — environment-invariant representations (Phase 5)
- Question: can any label-free transform reduce the 3.41-std cross-room feature
  shift while retaining motion sensitivity?
- Design: UNSUPERVISED_FEATURE_SHIFT_ONLY (bedroom unlabeled); 12 transforms
  (rank/robust/CORAL source-only and per-room, corr_only, temporal_diff,
  subcarrier_norm, ratio, pca_residual) x shift/KS/dispersion/retention
  (Spearman vs radar moving energy, weak label) + perturbation battery
  (gain step/drift/common-mode).
- Headline: ratio == deployed gain norm exactly (1e-16); rank_source strongest
  source-only reducer (3.41->1.19) but saturates motion (ties, retention
  0.65->0.44) — rejected; temporal_diff best source-only motion-preserving
  reducer (3.41->1.51, KS 0.36) with inverted sign convention; pca_residual
  best perturbation citizen, halves var shift only; coral_source EXPLODES shift
  (18.5) — honest negative; per-room variants are recalibration, not
  invariance. Phase-group shift IRREDUCIBLE without labels (physical multipath
  difference). Self-supervised/DANN rejected: ~50 effective samples, no
  label-free motion-retention check.
- Artifacts: phantom_invariant.py, test_phantom_invariant.py,
  experiments/wifi-research/20261130-invariant-01/.

## 20261130-stationary-01 — stationary presence vs empty, CSI-only (Phase 3)
- Question: can presence-evidence channels (fine variance, slow-band ratio,
  spectral entropy, PCA residual, bg deviation, autocorrelation; gain-immune,
  causal) separate stationary presence from empty better than deployed?
- Design: 5 pre-declared candidates (subtle-channel RFs, Bayesian presence
  filter, 2-state HMM, adaptive threshold) vs deployed and corr_only on the
  identical 54 held-out windows scored exactly once; inner-LOBO tuning;
  UNKNOWN degradation |llr|<log(3); improve-01 adoption rule.
- Headline: ALL candidates FAIL the adoption rule vs deployed (gains negative
  or CI includes 0; Bayes/HMM significantly worse -0.129). Deployed stays
  default. B01 whole-block EMPTY failure persists in every variant except
  adaptive_threshold (which pays with 0.111 STATIONARY recall and worse F1);
  B01 error windows show subtle channels 3.4-4.3 robust-z BELOW training empty
  — the drift moves features away from occupied, consistent with corr-01's
  directional-protection mechanism. corr_only_rf remains best CSI-only
  (F1 0.886, B01 EMPTY recall 1.000) but still fails CI.
- Artifacts: phantom_stationary.py, test_phantom_stationary.py,
  experiments/wifi-research/20261130-stationary-01/.

## 20261130-phase7-decision — self-supervised representation learning: REJECTED
- Decision input: invariant-01 Section 6. With 437 overlapping bedroom windows
  (~50 effective independent samples), a learned encoder's capacity dwarfs the
  data; domain-adversarial/contrastive/masked-reconstruction training would fit
  room idiosyncrasies, and on unlabeled target data there is no way to detect
  that motion information was discarded. Simple auditable transforms already
  bound what invariance is achievable (invariant-01). Phase 7 NOT implemented;
  revisit only with labeled bedroom data (TRIAL_PLAN).

## 20261130-envintel-01 — label-free environmental change intelligence (Phase 10)
- Question: which environmental changes are detectable from CSI without any
  labels, at a controlled false-alarm budget, and which are actionable?
- Design: 7 detectors (motion EWMA, level EWMA, PCA reconstruction k=3, rolling
  covariance, geodesic SPD, CUSUM level, CUSUM covariance), thresholds
  calibrated for 1 FA/hr on one 10 min quiet baseline; synthetic injection
  battery (gain step/drift, multipath, broadband, variance, subcarrier
  failure); event segmentation + typing by signature only (persistence x
  change-kind x scope); soak inventory fully self-referenced (quietest 600 s
  window), NEVER person claims.
- Headline: typing 6/6 injections correct; CUSUM-covariance fastest (0 s) with
  0 FA/hr on independent quiet runs; motion/PCA extrapolate 2-6 FA/hr
  (recommend >=3 calibration captures for a hard budget). Documented blind
  spots by construction (gain-invariance of corr/PCA channels, level blind to
  1-of-56 failure, geodesic blind to 0.5 dB common-mode drift). Soak: 9
  candidates, ALL in the opening ~10 min structured episode; stable thereafter.
  Actionable types mapped to deployed CSI_SHIFT / hardware-fault /
  recalibration-trigger semantics.
- Artifacts: phantom_env_intel.py, test_phantom_env_intel.py (53 tests),
  experiments/wifi-research/20261130-envintel-01/.
