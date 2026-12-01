# PH7 — Flat vs hierarchical vs multi-task architectures

Generated: 2026-12-01 · Data: `ph7-results.json` · Code: `ph7_architectures.py`
Discipline: train split, grouped-by-trial CV (pooled OOF BA), ALL families @ 1 s, one-shot variants.

## Results (fine 11-class)

| Architecture | Fine pooled BA | Notes |
|---|---|---|
| **Flat logreg** | **.3185** | reference |
| Hierarchical (macro4 gate → fine within gate) | .2932 | gate BA .527; gate errors propagate (consistent with P6's cls3-gate finding at 4 s: no gain) |
| Multi-task MLP (shared 64×32, joint macro+fine one-hots) | .2670 | macro .453; MLP overfits at 2-5 trials/class |
| Stacked (OOF macro preds as features) | .3185 | no change (macro information already linearly available) |

Coherence: flat fine predictions imply the same macro group as the macro head only 74.1% of the time — the two tasks genuinely disagree, so forcing agreement (hierarchy) costs accuracy.

## Conclusion

Flat logistic regression on the full multi-scale feature set remains the architecture of record at the current data scale (2-5 independent trials per fine class). Hierarchical, stacked, and multi-task variants were each evaluated once and do not improve on it. Revisit learned fusion only when per-class trial counts grow (≥8-10 trials/class) or multi-link inputs arrive (NEW-D).
