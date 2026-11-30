# fusionq-01 — deployed CSI probability calibrator + advisory fusion quality indicators

Status: ADVISORY_EXPERIMENTAL. ADVISORY / EXPERIMENTAL: the deployed adaptive fusion and all decision paths are unchanged. The calibrated probability and these quality indicators never re-route decisions, labels, occupancy or fusion weights; they are calibration and monitoring displays only.

## Protocol

- Source probabilities: deployed-features Random Forest (`I.inner_lobo_probs`), pooled
  out-of-fold inner leave-one-block-out predictions on TRAINING folds only, identical
  protocol to corr-01's calibration study. Held-out windows were never scored.
- Calibrator: isotonic mapping raw p_occupied -> calibrated p, n=414
  training-fold predictions from the legacy labeled 5 Hz session.

## Calibration on training folds (ECE, 5 uniform bins)

| model | ECE |
| --- | --- |
| deployed raw p_occupied | 0.1031 |
| deployed calibrated (this calibrator) | 0.0164 |
| corr-01 reference: corr_only_rf | 0.0534 |
| corr-01 reference: deployed_features_rf | 0.1031 |

The calibrated ECE is in-sample on the fitting predictions (optimistic); treat it as a
sanity check that the map is learnable, not as an honest generalization estimate.

### Raw reliability table
| bin | n | mean pred | frac occupied |
| --- | --- | --- | --- |
| [0.0, 0.2] | 42 | 0.076 | 0.095 |
| [0.2, 0.4] | 39 | 0.294 | 0.641 |
| [0.4, 0.6] | 85 | 0.523 | 0.600 |
| [0.6, 0.8] | 80 | 0.672 | 0.400 |
| [0.8, 1.0] | 168 | 0.976 | 0.976 |

### Calibrated reliability table
| bin | n | mean pred | frac occupied |
| --- | --- | --- | --- |
| [0.0, 0.2] | 38 | 0.008 | 0.079 |
| [0.2, 0.4] | 4 | 0.286 | 0.250 |
| [0.4, 0.6] | 197 | 0.510 | 0.518 |
| [0.6, 0.8] | 15 | 0.730 | 0.867 |
| [0.8, 1.0] | 160 | 0.984 | 0.981 |

## Deployment (advisory only)

- `calibrator.json` is loaded by `phantom_app.py` if present (graceful absence otherwise).
- The Wi-Fi comparison path gains `p_occupied_calibrated`; decisions, labels, occupancy
  and fusion weights are bit-identical with and without the artifact.
- The workspace gains a `fusion_quality` state block (calibrator status, corr-01
  reference ECEs, trailing 30-minute disagreement stats) labeled ADVISORY / EXPERIMENTAL.

## Caveats

Same within-session limits as corr-01: one labeled session (legacy 5 Hz Phase 7, 414 inner-LOBO training-fold windows from 9 trials, one room, one participant). Calibrator fitted only on out-of-fold training-fold predictions; held-out windows never scored. The calibrated ECE is in-sample on the fitting predictions (optimistic); the deployed fusion is unchanged.
