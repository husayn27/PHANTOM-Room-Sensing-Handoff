# PH10 — Data efficiency + trial-safe augmentation

Generated: 2026-12-01 · Data: `ph10-results.json` · Code: `ph10_data.py`
Discipline: train split, grouped-by-trial CV (augmentation inside train folds only;
augmented samples derive from one trial and never leave its partition). One shot per cell.

## Learning curve (core5, 1 s/ALL/logreg, capped train trials per class)

| Train trials/class | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|
| Pooled BA | .5547 | .5113 | .5079 | .5079 | .5079 |

Flat beyond k=3: **more trials of the same kind would not move core5** — the model
is representation/confound-limited, not trial-count-limited (for these coarse classes).
The k=2 point sits above k=3 (fold-composition noise, n_splits=3; ±.05 differences are
noise at this scale).

## Trial-safe augmentation (deltas vs no augmentation)

| Config | none | jitter | mixup | both |
|---|---|---|---|---|
| core5/1s/ALL/logreg | .5079 | .4958 | .4910 | .4963 |
| fine/1s/ALL/logreg | .3185 | .3308 | .3273 | .3267 |
| fine/6s/shipped/svm_rbf | .4295 | **.4440** | .4418 | .4199 |

Reading: augmentation hurts core5 slightly; on the fine task, jitter and mixup each
add +.01-.015 consistently across two very different configs (direction consistent,
magnitude within fold noise). Combining them negates the gain.

## Verdict

- Not supported: augmentation as a reliable improvement at current data scale.
- Supported: trial-count ceiling for coarse classes; the marginal value of new
  recordings is in NEW classes and position-varied repeats (confound breakers),
  not more repetitions of existing protocol spots.
- Cheap +.01 candidate: jitter augmentation for the fine head may be carried into
  Ph13 as a tie-breaker variant, flagged as noise-level.
