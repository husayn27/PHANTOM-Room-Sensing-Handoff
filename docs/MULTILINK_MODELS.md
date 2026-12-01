# NEW-D — Candidate Wi-Fi NN architectures + heads

Status: code-complete dev candidates, **unevaluated** — no performance claims until
Phase-10 data exists and the protocol below runs on it. Code: `multilink_models.py`.
Tests: `test_multilink_models.py` (simulated tensors, mechanics only).

## Input contract

Per aligned window (from `multilink_dsp`):
- `feat (B, L, D)`: per-link feature vectors (D = per-link extractor output;
  shipped family = 224). Absent links are zeroed.
- `mask (B, L)`: presence.
- `quality (B, L)`: 0..1 from `qualities_from_health(LinkHealth.report())`.

Temporal models consume assembled frames `(B, T, 4D+3L)` from
`CrossLinkAssembler` (fixed dim regardless of link availability).

## Candidates (parameter counts at D=224, L=12, 12 classes)

| Arch | Idea | Params (approx) | Variable links | Missing data |
|---|---|---|---|---|
| `SetMLP` | DeepSets: shared encoder (224→128→64), quality-weighted mean + max pool, MLP head | ~55k | native (mask) | native (mask + zeroed feats) |
| `LinkTransformer` | link tokens = Linear(feat‖quality) + link-id embedding; 2-layer transformer (d=64, h=4) over present links; masked mean pool | ~95k | native (padding mask) | native |
| `FrameGRU` | GRU(64) over assembled frames → last hidden → head | ~80k | via assembler | via assembler mask/quality dims |

All deliberately small (Ph13 lesson: at few trials/class, capacity hurts and
fold noise dominates; a model that cannot overfit the training trials cannot
fake a dev-CV gain either).

## Heads

- `MultiTask(trunk, n_activity, n_count=3, n_zone=None)`: shared trunk with
  linear heads for fine activity, person-count, and (once NEW-E geometry is
  configured) zone. `embedding()` exposes the penultimate representation for
  the deployed LOF novelty path (Ph12: novelty stays LOF-on-embedding).

## Training protocol (binding when Phase-10 data lands)

1. Grouped-by-trial CV; trial = one continuous recording. Same folds for every
   candidate and for the classical baseline (shipped features + logreg).
2. Paired-by-seed comparison (Ph13 protocol, `eval/ph13_evaluation.py`): 5
   shuffled grouped folds per seed; a candidate is adopted only if its mean
   paired delta vs baseline exceeds ~2× its seed-std and it wins ≥4/5 seeds.
3. Link-dropout augmentation (`apply_link_dropout`, p ∈ {0, .1, .2, .3}) is a
   pre-registered arm of NEW-G, evaluated with the same pairing — not tuned
   post hoc.
4. Optimization: AdamW 1e-3, weight decay 1e-2, cosine schedule, 200 epochs,
   early stop on grouped-CV BA, class-weighted CE. Batch 64. Seeds 0-4.
5. Reported metrics: pooled BA (primary), per-class recall, macro F1, and the
   paired-delta table. Deterministic-fold numbers may accompany but must be
   labeled as fold-composition-dependent.
6. The frozen two-node test set stays frozen; four-node data gets its own
   declared train/test trial split at acquisition time (NEW-H).

## Explicitly not claimed yet

- Any accuracy number for any architecture above.
- Superiority of NN over the classical pipeline (the single-link evidence,
  Ph6/Ph13, says classical features + logreg are strong at this data scale).
