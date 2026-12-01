# Overnight mission results - classroom dataset (2026-12-01)

Autonomous analysis of the classroom collection (65 done trials, 2,575 s labeled,
49,888 CRC-verified CSI packets in-window) against the frozen baseline. All model
development used the train split (54 trials) with GroupKFold-by-trial CV; the
frozen test partition (10 trials) was touched exactly once, at final evaluation
of a fully frozen pipeline. Tag `overnight-20261201-start`, ledger
`experiments/overnight-20261201/ledger.jsonl`.

## Headline: deployed baseline vs new pipeline

| Metric (window/decision level) | Deployed combined (baseline) | New pipeline (held-out test) |
|---|---|---|
| Occupancy accuracy | .929 tick / .938 trial | **.9716** (317 test decisions) |
| Empty-room false-occupied | .055 (wifi expert: 1.000) | **.0256** (train-CV .026; test has no empty trials) |
| 3-class (empty/stationary/walking) | .843 | **.9961** |
| Occupant count 0/1/2 | not supported | **.8770** test / .955 train-CV |
| Movement state (3-class: moderate/rapid/stationary) | not supported | .737 train-CV |
| Unknown-activity rejection | not supported | LOF gate, mean AUROC .723 (two-person family .94) |

Test-set occupancy agrees with the train-CV estimate (.973 vs .9716) - the
evaluation protocol predicted held-out performance, no tuning on test.

## What was learned (ranked by consequence)

1. **The wifi empty-room blindness is solved offline and was a training-data
   problem, not a physics problem.** Deployed wifi never saw the classroom
   empty (false-occupied 1.0). PCA-amplitude features + logreg reach AUROC
   .9994 for empty-vs-occupied; a calibrated threshold, not more accuracy, is
   the missing operational piece.
2. **CSI carries occupant count; radar does not.** Counting 0/1/2: fused
   logreg .955 (empty 36/36, 1-person 551/573, 2-person 256/272). Radar-only
   collapses to .63-.67 (predicts "1" for nearly everything). Two-person
   presence is a CSI capability.
3. **Softmax confidence is anti-informative for novelty.** RF max-probability
   scores AUROC .267 (worse than chance) on unseen activities; LOF .723,
   centroid .580, IsoForest .577. The live engine must gate on density, not
   probability.
4. **Common-mode amplitude is the best cheap representation; phase loses on
   this hardware.** common_mode wins cls3 (.878) and movement (.734);
   sanitized-phase reps sit near chance (single-chain ESP32 phase noise).
   PCA residual wins occupancy. These confirm the sigproc-01 soak findings
   (97% common-mode dominance) on labeled data.
5. **5 Hz CSI keeps ~95% of 20 Hz accuracy** (cls3 .838 vs .878; one rep
   ties at .865). On-device decimate-by-4 is safe.
6. **Linear models beat random forests in this regime** (small trials,
   high-dim features). The best occupancy and counting heads are 2-6 KB
   logistic regressions - trivially ESP32-deployable (see P15 doc).
7. **The 3-class head is session-drift stable**: temporal-split transfer
   .84 (early to late) and .97 (late to early). The mid-session repositioning
   happened before any labeled trial (measured: outage minutes 32-52, first
   trial at 62.8), so pre/post-repositioning transfer could not be measured.

## New capabilities (matrix)

| Capability | Status | Evidence | Metric |
|---|---|---|---|
| Empty-room detection (classroom) | ready (offline) | P3/P4 reports | AUROC .9994, false-occ .026 |
| Occupant counting 0/1/2 | ready (fused) | P4 counting head | .955 CV / .877 test |
| 3-class state | ready | P4 + replay test | .882 CV / .9961 test |
| Movement state (3-class) | prototype | P4 | .737 CV |
| Fine activity (5-way) | research | P3 | .475 CV (hard at 20 Hz/4 s) |
| Unknown-activity gate | ready (host) | P6 | LOF AUROC .72-.94 |
| Replay engine + playground | ready | P12-14 | 50x replay, port 8777 |
| Novelty archive for next labeling | ready | P7/P8 | 1,177 windows, k=2 |
| On-device occ+count port | specced | P15 | <5 KB models, <0.05% CPU |

## Pipeline (what the live engine should become)

CRC-verified CSI -> 4 s windows / 2 s hop -> common_mode + pca + norm_amp
(+ radar fusion) -> logreg occupancy + logreg count + SVM-RBF cls3 +
histgb movement -> LOF novelty gate (calibrated 5% train FPR). Reference
implementation: `phantom_replay_engine.py` (trains on train split, replays
the acquisition, serves the playground).

## Limitations (do not overclaim)

- Only 3 empty-room trials; empty-room metrics have wide uncertainty
  (grouped CV std ~.20 on occ). Collect more empties.
- Single RX link, 20 Hz, 56 subcarriers; fine 5-way activity (.475) needs
  longer windows or more links.
- Two-person/spatial groups exist only in the train split; their metrics
  are CV, not held-out.
- Replay "train" rows are in-sample (plumbing validation); only the test
  rows and CV numbers are generalization evidence.
- LOF gate keeps a 937 KB training matrix: host-side only; on-device
  fallback is the centroid gate (weaker, .58 AUROC).

## Immediate next steps

1. Threshold-calibrate the occupancy head on empty-room trials and deploy
   the new occupancy/count heads into the live engine (host-side first).
2. Collect 10+ empty-room trials and 3+ two-person repeats per group.
3. Port occ+count logreg to firmware per `docs/embedded/P15_EMBEDDED.md`
   behind the replay regression gate.
4. Use the novelty archive to pick the next labeling round.
