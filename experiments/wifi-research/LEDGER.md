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

(none yet — wave-1 studies in flight: sigproc-01, corr-01, periodic-01,
temporal-01, dataset assessment, novelty assessment)
