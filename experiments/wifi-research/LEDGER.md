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
