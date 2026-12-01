# PH8 — Multi-person activity recognition

Generated: 2026-12-01 · Data: `ph8-results.json` · Code: `ph8_multiperson.py`
Discipline: train split only, grouped-by-trial CV (pooled OOF BA primary, per-fold BA secondary), one-shot pre-declared tasks. Primary config ALL families @ 1 s logreg; control shipped reps @ 4 s (deployment parity).

## Results

| Task | 1 s ALL pooled | 4 s shipped pooled | Reading |
|---|---|---|---|
| count3 (0/1/2) | .929 | .958 | count head is solid; deployment config slightly better |
| n_stationary (0/1/2) | .802 | .691 | **+0.11 from Ph4 features** — static-body counting improves |
| n_moving (0/1/2) | .601 | .652 | hardest derived head; ~2/3 correct |
| two-person fine (9 classes after drop) | .281 | .224 | 19 trials total, 2 per class — data floor |
| 1 vs 2 people walking | **.912** | .870 | count signal IS in CSI (see below) |
| multi-label exact match | .164 | .142 | per-person attribution not solvable at this data scale |

## Findings

1. **Count is learnable from CSI alone** — supervised 1-vs-2 walking separates at .912 pooled (n=659 windows, 2 folds), against the Ph3 unsupervised 23-d signature probe that read chance (.525). Resolution: the signature probe measured unsupervised cluster separation; discriminative training on the full feature set finds the count subspace (more scatterers → richer multi-path). Ph3's "count lives elsewhere" is hereby narrowed: count does not live in the 23-d signature space, but it does live in the full window feature space.
2. **Count (how many) is much easier than composition (who moves).** n_moving .60-.65 vs count3 .93-.96: distinguishing "one moves one sits" from "both move" needs person-level attribution the trial-level labels barely support.
3. **Two-person fine activity is data-floored**: 9 classes x 2 trials. .281 pooled is above chance (1/9 = .11) but far from usable; it needs more two-person trials, not better features.
4. **Multi-label attribution (per-person activity sets) fails** except `walking` (F1 .69-.73) and gestures (.36 at 1 s). Rare labels (2 trials) score 0. With 19 two-person trials, per-person ground truth cannot be learned; it should be recorded with within-trial role labels if it becomes a product requirement.

## Implications for integration (Ph15)

- Keep the deployed count head; consider the Ph4 feature upgrade for `n_stationary`-style outputs (+0.11).
- Do NOT ship two-person fine or per-person multi-label labels; surface count + n_moving-style descriptors as experimental badges at most.
