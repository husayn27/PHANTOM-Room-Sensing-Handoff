# PH1 — Activity Recognition Audit: recorded vs learned

Generated: 2026-12-01 · Mission: fine-grained activity recognition from existing recordings (offline only).
Sources: `experiments/classroom/trials/session-20261201T014051Z/{trials.jsonl,manifest.json}`, `experiments/overnight-20261201/dataset/dataset-meta.json` (frozen), `experiments/overnight-20261201/audit/classroom/`, `docs/ACTIVITY_CONFUSION.md`, `experiments/finegrained-20261201/audit/train-window-counts.json`, pipeline code (`phantom_rep_study_classroom.py`, `phantom_heads_classroom.py`, `phantom_activity_train.py`, `phantom_activity_live.py`).

Discipline: the frozen 10-trial test partition was not loaded for this audit; window counts are train-split only (4 s / 2 s hop / 20 Hz, same parameters as the shipped bundle).

## 1. Master table — every recorded activity

Trials = done trials (all splits). Windows = usable train-split windows. "Learned?" means a deployed head can output that specific label.

### Single-person

| Activity | Trials | Total s | Train windows | Learned? | Best evidence | Deployed as |
|---|---|---|---|---|---|---|
| empty_room | 3 | 79.9 | 36 | **YES** (occ/cls3 EMPTY) | occ .975 CV / .972 frozen; cls3 EMPTY part of .882 CV | `occ=EMPTY`, `cls3=EMPTY` |
| sitting | 5 | 371.2 | 83 | only as STATIONARY | fine recall .277 (11-cls) | merged into `cls3=STATIONARY` |
| standing | 6 | 399.7 | 113 | only as STATIONARY | fine recall .115 | merged into `cls3=STATIONARY` |
| walking | 5 (+2 spatial) | 283.5 | 84 | **YES** as WALKING | cls3 .882 CV / .996 frozen; fine recall .417 | `cls3=WALKING`, `movement=moderate` |
| fast_walking | 5 | 210.2 | 66 | partially | fine recall .606; movement=rapid (mv CV .736 csi) | merged into `cls3=WALKING`; `movement=rapid` |
| hand_waving | 6 | 259.2 | 64 | NO | fine recall .578 | novelty/closest-known only; `movement=moderate` |
| raising_hand | 2 | 128.7 | 62 | NO | fine recall .677 (best gesture) | novelty only; `movement=moderate` |
| bending | 2 | 79.8 | 37 | NO | fine recall .514 | novelty only; `movement=moderate` |
| squatting | 2 | 95.6 | 45 | NO | fine recall **.000** (collapses to bending/standing) | novelty only; `movement=moderate` |
| entering | 2 | 16.8 | 5 | NO | fine recall **.000** (5 windows) | novelty only; `movement=moderate` |
| exiting | 2 | 26.7 | 10 | NO | fine recall **1.000** (most separable) | novelty only; `movement=moderate` |
| sit_to_stand | 2 | 13.2 | 3 | NO | recall .667 on 3 windows (noise) | novelty only |
| stand_to_sit | 2 (1 invalid) | 9.2 | 1 | NO | dropped from CV (1 trial) | nothing |
| typing | **0** | 0 | 0 | NO | never recorded (all 6 trials skipped) | nothing |

### Two-person (19 trials, all train split)

| Activity | Trials | Total s | Train windows | Learned? | Deployed as |
|---|---|---|---|---|---|
| both_walking | 2 | 152.0 | 73 | count only | `count=2`; **excluded from cls3** (moving two-person gets cls3=None) |
| both_standing | 2 | 85.7 | 40 | count + STATIONARY | `count=2`, `cls3=STATIONARY` |
| both_sitting | 2 | 66.8 | 29 | count + STATIONARY | `count=2`, `cls3=STATIONARY` |
| one_standing_one_walking | 1 | 76.0 | 36 | count only | `count=2`; activity invisible |
| one_sitting_one_walking | 2 | 64.5 | 30 | count only | `count=2`; activity invisible |
| same_direction | 2 | 56.0 | 25 | count only | `count=2`, `movement=moderate` |
| one_exits_one_stationary | 2 | 28.1 | 11 | count only | `count=2` (transient) |
| both_exiting | 2 | 25.7 | 10 | count only | `count=2` (transient) |
| one_enters_one_stationary | 2 | 26.1 | 10 | count only | `count=2` (transient) |
| both_entering | 2 | 20.9 | 8 | count only | `count=2` (transient) |
| crossing_paths | **0** | 0 | 0 | NO | never recorded (skipped) |
| opposite_directions | **0** | 0 | 0 | NO | never recorded (skipped) |

Totals: 65 done trials, 2575.3 s labeled (42.9 min), occupants 0×3 / 1×43 / 2×19; 881 train windows across all label levels; frozen test = 10 single-person core trials (untouched).

## 2. The twelve audit answers

1. **Recorded**: 24 usable label groups (13 single-person incl. empty_room + 11 two-person) — table above. Protocol-only (never recorded): typing, crossing_paths, opposite_directions, through-wall and distance walking variants.
2. **Usable ground truth**: 58 valid + 6 questionable trials (verdicts in dataset-meta); labels are operator-assigned at recording time in `participants` / `two_person_activity` / `activity`; trial boundaries `start_mono_ns`/`end_mono_ns` with a 1.0 s trim margin; no per-cue timestamps exist (segmentation must use trial bounds).
3. **Included in training**: occ, count, cls3, movement heads (881 windows, 3 views × 4 heads). Fine `activity` labels are attached to windows but **no fine-activity head is trained**.
4. **Excluded and why**: two-person moving trials from cls3 (`cls3=None`); `stand_to_sit` from fine CV (1 trial after split); typing/crossing/opposite (no data); T052 invalid (3.6 s); short transitions starved by 4 s windows (entering → 5 windows).
5. **Combined into broader categories**: cls3 (sitting+standing→STATIONARY; walking+fast_walking→WALKING); movement (STAT/SUBTLE/MODERATE/RAPID sets); macro4 exists only as an offline analysis grouping.
6. **Deployed outputs**: `occ{EMPTY,OCCUPIED}`, `count{0,1,2}`, `cls3{EMPTY,STATIONARY,WALKING}`, `movement{stationary,moderate,rapid}`, LOF novelty + closest-known cls3, status gate. That is the entire label surface.
7. **Fine predictions hidden?** No — no fine head exists anywhere (bundle or offline script); the only fine evaluation ever run is the P6 confusion analysis (offline, one-shot).
8. **Novelty-gate suppression**: LOF blocks `KNOWN` when a window scores novel; 3 sustained novel ticks → POSSIBLE_NOVEL; `ENV_SHIFT` requires signal-degradation proxies (rate/radar freshness), so clean-signal environment shift is mislabeled POSSIBLE_NOVEL (root-caused in `experiments/physical-20261201/EMPTY-ROOM-ANALYSIS.md`: radar-presence/aux blocks drive the LOF score, CSI shift is modest at 0.6σ). On in-distribution data the gate fires ~5% by design.
9. **Train vs live extraction**: identical code path (same `REPS`, persisted train-fit PCA context, same `trial_grid`, same CRC-verified CSI_B64 decode); parity re-verified 2026-12-01 (`phantom_activity_verify.py` PASS). Live differs only by causality (trailing 4 s window) and coverage gates (≥12 packets, ≥70% mask).
10. **Native 20 Hz used**: yes. `trial_grid` interpolates I/Q onto a uniform 20 Hz grid, invalidates only >0.5 s gaps; no decimation or in-window averaging of samples.
11. **Short gestures averaged away**: yes — 4 s windows summarized by per-subcarrier mean+std; entering/sit_to_stand/stand_to_sit produce 5/3/1 windows; 6 s windows are infeasible (starve short trials below fold support).
12. **Feature information discarded**: phase is entirely unused (all shipped reps take `|z|`); temporal structure collapses to mean+std; PCA keeps top-8 amplitude components; `rep_phase_san/phase_diff_adj/phase_ref`, `rep_autocorr`, `rep_stft`, `rep_periodicity`, `rep_temporal_var`, `rep_wavelet`, and `bgsub` (empty-room-relative) all exist in `phantom_rep_study_classroom.py` but are **not** in `REPS_USED`.

## 3. Root causes (why specific activities are not recognized)

- **R1 — Feature blindness**: amplitude mean/std over 4 s cannot express the signatures that separate the confused pairs (walking↔fast_walking: speed/periodicity; standing↔bending: transient vertical motion; sitting→raising_hand: brief arm movement). Phase, derivatives, spectra, autocorrelation are exactly the discarded information.
- **R2 — Window mismatch**: one fixed 4 s scale for events lasting 0.5-8 s; short transitions are diluted, and no event segmentation isolates them.
- **R3 — Data floor**: 2-5 independent trials per fine class → GroupKFold n_splits=2 on the 11-class task; recalls of 0 on squatting/entering are as much statistical as physical.
- **R4 — Coverage**: no fine head trained; two-person activities never labeled below the count level; cls3 ignores moving two-person windows (150 of 451 cls3 windows are single-person only).
- **R5 — Gating**: novelty detection gates on the same impoverished features; better embeddings should improve both recognition and unknown-movement separation (Ph12).

## 4. Improvement levers (map to mission phases)

R1 → Ph3/Ph4 (phase + temporal + spectral + cross-subcarrier features, multi-scale), Ph14 (failure-driven iteration).
R2 → Ph5 (segmentation, event-based windows, 0.5-8 s scales, masking instead of exclusion).
R3 → Ph10 (trial-safe augmentation, class weighting, learning curves; never fabricate trials).
R4 → Ph6 (dedicated activity models incl. temporal NN on the 80×56 CSI matrix), Ph7 (flat vs hierarchical), Ph8 (multi-person heads: count/moving/stationary).
R5 → Ph12 (novelty on improved embeddings, leave-one-activity-out).

Baseline to beat (train-split grouped CV, one-shot evaluations): 11-class .424 bal-acc / .248 macro-F1 · core5 .584 · macro4 .666 · cls3 .882 (deployed) · per-class recalls in §1.

## 5. Protocol reconciliation (Ph4 addendum, verified 2026-12-01)

The §4 baselines carry two conventions that must be made explicit before any "improvement" is claimed:

1. **They are fused, not CSI-only.** P6 `task_rows` trains on `X_fused` (CSI 224 + radar 12 + aux 6). Re-running the exact original pipeline today reproduces the recorded numbers to 4 decimals (fused logreg per-fold .4238/.0899 std), and shows the CSI-only control is **.3104** under the identical protocol. Radar/aux therefore contribute **+.11** to the 11-class fused score (a Ph9 datum: low-rate motion sensors carry fine-activity information the amplitude reps miss).
2. **They are per-fold means, not pooled out-of-fold.** `cv_eval` averages per-fold balanced accuracy; pooled OOF scoring on the identical X gives **.2242** (CSI-only, 2 folds). With n_splits=2 and 11 imbalanced classes the per-fold mean is materially higher than the pooled score.

Controls for all later phases (same folds, one-shot): `shipped_fused` and `shipped_csi`, each reported with pooled BA (primary) and per-fold BA (historical comparability). Parity of the Ph2 stream cache is proven numerically: pooled OOF on the original pipeline's own X_csi equals the `shipped` family extracted from `streams.npz` to 4 decimals (.2242 == .2242).

Historical results are preserved as recorded; nothing above rewrites them - it states what they measure.
