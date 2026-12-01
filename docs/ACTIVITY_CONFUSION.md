# P6 — Fine-Activity Confusion Analysis (train split, grouped CV only)

Generated: 2026-12-01 · Data: `experiments/overnight-20261201/activity-confusion/activity-confusion.json`
Discipline: GroupKFold-by-trial on the 54 train trials only. The frozen test partition was never loaded. Every variant below was evaluated exactly once; no tuning loops.

## Headline numbers (balanced accuracy)

| Task | Best arch | bal-acc | Reading |
|---|---|---|---|
| 11-class fine activity | logreg | **.424** | research-grade only |
| Core 5-class (stand/sit/walk/fast-walk/hand-wave) | logreg | **.584** | still not deployable |
| Macro 4-class (static / locomotion / gesture / transition) | logreg | **.666** | best honest granularity today |
| Hierarchical (cls3 gate → fine within gate) | svm_rbf | .37 / .33 | no gain — confusions are inside gates |
| 6 s windows | — | infeasible | starves short trials below fold support |
| CSI-only vs fused (svm_rbf) | .368 vs .370 | radar/aux add nothing for fine activity |

Conclusion: the deployable heads stay cls3 (E/STAT/WALK, .882 CV / .996 frozen). Fine activity is exposed only as novelty + closest-known, never as a label.

## Where the errors live (logreg, out-of-fold)

| Confusion | Rate | Physical reading |
|---|---|---|
| walking → fast_walking (and back, .39) | .54 | same gait family, speed is a continuum |
| standing → bending (and back, .49) | .51 | both are static torso with intermittent vertical motion |
| sitting → raising_hand | .48 | seated arm raise reads as gesture |
| squatting → bending | .44 | same vertical-dip signature |

Per-class recall extremes: `standing` .115 and `squatting` .000 collapse into their confusion partners; `exiting` 1.000 and `raising_hand` .677 are the most separable. `entering` support is 5 windows (recall 0) — transitions are under-recorded by construction.

## Recommendations

Record next (likely separable, and useful novelty probes):
1. **jumping jacks** — cyclic vertical whole-body Doppler, orthogonal to every trained class; clean LOF-novelty test case.
2. **arm circles** — periodic gesture in a different plane/radius than hand_waving.
3. **lunges** — slow vertical translation without locomotion; probes the static/transition boundary where errors concentrate.

Do NOT add yet:
- More sitting/standing micro-variants (static macro recall is .13 — they will confuse, not extend).
- slow_walking (lands between walking and standing, already a top confusion pair).

Protocol: ≥3 trials × ≥45 s per new activity (grouped-CV fold support), labels assigned at recording time, never from predictions. Merge guidance: treat walking/fast_walking as one `locomotion` class until per-speed recordings exist.

## What this means for the product

- Panel displays keep the CV badges: macro-level fine activity would show EXPERIMENTAL everywhere; cls3 remains the validated head.
- Free Movement candidates targeting a new fine class need ≥8 windows/event and the non-regression gate; with current separability, candidates should target macro-novel activities (the three above), not micro-variants.
