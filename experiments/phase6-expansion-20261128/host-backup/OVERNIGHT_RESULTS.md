# OVERNIGHT RESULTS — 2026-11-19

Autonomous overnight work on the PHANTOM CSI presence/motion pipeline.
All analysis scripts and data outputs live in `experiments/overnight-20261119/`
(scripts `p1`..`p8`, outputs in `outputs/`). Detailed per-phase findings:
`outputs/p1_findings.md`, `p2_findings.md`, `p3_findings.md`, `p4_findings.md`,
`p5_findings.md`, `p6_two_person.md`.

## 1. Executive summary of the actual failure

The standing-person placement trial failed because of **detector design, not
hardware or firmware**. The binary placement detector (`csi_trial.py`) reduces
each second of CSI to two medians (shape_db, level_db), discarding all
56-subcarrier structure before modeling. A stationary person at the 10 ft
midpoint produced only 0.22 dB vs 0.15 dB empty in that collapsed space
(separation 0.31, required 3.0), and the detector correctly abstained.
Independently, the same night proved the information exists: capture S01-R001
(fixed-scale firmware) shows a stationary person at the same position producing
a 0.66 dB per-packet shape response with 51/56 Bonferroni-significant
subcarriers. The full feature pipeline + RandomForest reaches ~0.84
leave-one-recording-out macro-F1 (research grade, one session); the trial
detector's design transplanted to the same data abstains on 92-100% of windows.

## 2. Confirmed root causes vs unresolved hypotheses

**Confirmed (measured):**
- Feature collapse in the trial detector (reproduced bit-exact, then by LORO
  transplant: abstains 92-100%).
- Static-person response is real but strongly placement/posture sensitive:
  0.66 dB (R001) vs 0.20 dB (trial) RMS at the same nominal position, profiles
  uncorrelated (r = -0.10).
- Reference drift 0.19-0.30 dB median per subcarrier over 3-10 min (max 1.45 dB)
  — same order as weak static responses; drift masks presence rather than
  causing false alarms (stale-reference false-alarm rate measured 0.000).
- Common-mode level dips (~-2 dB, all 56 subcarriers, RSSI constant) are a
  hardware-side artifact; level features unreliable, shape features immune.
- Auto-scale firmware compresses dB deltas ~2-3x: in the original cohort no
  per-second score ever reaches the 1.0 dB limit floor, so the threshold
  monitor can never fire there. Cohorts are incompatible (never pooled).
- Linear drift extrapolation is measurably harmful (0.59 dB vs 0.26-0.30 dB
  error of just keeping a stale reference). Do not implement it.

**Unresolved hypotheses (need tomorrow's labeled protocol):**
- H1: much of the "static" response is settling/micro-sway (R001's shape rose
  0.41 → 1.10 dB over 26 s of "standing still").
- H2: part of R001's steady shift is drift, not presence (profile correlates
  r = +0.665 with the empty-room drift direction).
- H3: whether near-endpoint standing positions (1 m from RX/TX) are reliably
  stronger than midpoint.

## 3. Files changed

Host code (all additive; existing outputs bit-identical, FEATURE_VERSION kept 3):
- `csi_features.py`: new `SPATIAL_FEATURES` (11 features), new set
  `enhanced+spatial+reference`, `spatial=True` option on `window_features`,
  `WINDOW_CHOICES` now (2, 4, 8, 12) s, zero-variance guard in score_autocorr1.
- `csi_dataset.py`: `windows(..., spatial=False)` passthrough.
- `csi_live_model.py`: passes bundle `spatial` flag; **hysteresis** after
  smoothing (confident switches confirmed once; UNCERTAIN shown during
  transitions and immediately on uncertainty; `transition_pending` and
  `smoothed_label_raw` exposed).
- `presence_ml.py`, `presence_compare.py`: spatial flag wired through
  train/evaluate/replay/latency/bundles. `presence_compare.variants()`
  deliberately untouched (frozen paired benchmark).
- `csi_cnn.py` (new): optional 1D CNN (14,243 params) + window tensor
  transform (same quality gates/resampling as the feature pipeline) +
  provenance-gated save/load. Not trained on real data.
- `live_csi.html`: reference-gate quality line under calibration;
  `transition_pending` display in the model panel. Everything else preserved.
- New tests: `test_csi_spatial.py` (7), `test_csi_cnn.py` (3),
  `test_csi_live_hysteresis.py` (3).
- New: `experiments/overnight-20261119/` (7 analysis scripts + JSON/MD outputs),
  this file.

## 4. Features implemented and measured effects

Tie-correct single-feature AUCs, original cohort S01 (within-cohort ranking;
overlapping windows, optimistic absolutes):
- STANDING vs EMPTY (the hard case): profile_smoothness_db 0.91 (new),
  adj_diff_abs_mean_db 0.88-0.95 (existing), ref bands 0.86-0.89, rssi_std_db
  0.84-0.96, top-k |delta| 0.80-0.83 (new). 12 s windows slightly best.
- WALKING vs EMPTY/STANDING: ~1.0 by temporal variability (existing + new).
- Cohort caveat: exceed-fraction/persistence family is all-zero in the
  auto-scale cohort (limit floor above compressed signals) but alive in
  fixed-scale data (standing seconds 0.41-1.10 vs limit 1.0).
LORO RF macro-F1: within+reference 0.843 → enhanced+spatial+reference 0.844
(4 s), 0.839 → 0.846 (8 s). Small, not-significant gain; the set is the nominal
choice going forward, not a proven improvement.

## 5. Baseline comparison

- 10 s vs 30 s references (15 paired, original cohort): noise 0.099 vs 0.111 dB,
  limit 1.0 both. No advantage to 30 s; reference AGE is the binding constraint
  (empty-room median score 0.15 dB at 49 s age → 0.54-0.63 dB at 6-9 min age
  against the same 1.0 dB limit).
- False-alarm rate of stale references: 0.000 (drift masks, doesn't false-alarm).
- Intra-reference drift (auto-scale): 0.392 dB median across 30 s thirds.
- Robust median/MAD stats already in place remain appropriate; no gate changes;
  existing accepted fixed-scale baseline method preserved as rollback.

## 6. Random Forest vs CNN status

- **RF**: ready-to-train pipeline preserved and spatial-extended. Honest training
  is blocked on data: the fixed-scale cohort has 1 capture of session 1; LOSO
  needs >= 3 populated sessions, and the frozen S05/S06 test sessions do not
  exist. Research-only LORO numbers are in section 4/8.
- **CNN** (`csi_cnn.py`): architecture, exact window transform, trainer,
  provenance-gated persistence — implemented and smoke-tested on synthetic
  data only (loss decreases, save/load round-trips, forward finite). NOT trained
  on real data; no accuracy claimed or implied. To train for real: same
  sessions/split/intervals as presence_ml, then identical evaluation.
- Latency (MacBook): extract 3.1 ms + RF predict 11.3 ms ≈ 15 ms/decision;
  CNN forward 0.17 ms; peak memory 0.2 MB; RF artifact 10.7 MB. Pi 5 estimate
  (5-15x): still far below the 1 s update interval.

## 7. Test results and regressions

- Full suite: **56 tests OK** (test_csi_metrics, test_csi_trial, test_presence,
  test_csi_extensions, test_csi_http, test_csi_spatial, test_csi_cnn,
  test_csi_live_hysteresis).
- IDF-Python compatibility: **14 tests OK** under the ESP-IDF Python 3.10.
- Regression caught and fixed during the night: zero-variance guard in
  score_autocorr1 (constant empty-room score series produced NaN).
- Research artifact caught and corrected: tie-blind AUC had ranked constant
  features at 0.95; all Phase 2 numbers recomputed with tie-correct AUC.
- Dashboard verified in a real browser: no JS errors; MODEL NOT TRAINED state;
  new gates line render-tested with a synthetic state (exact output confirmed).

## 8. Real measured accuracy

**Unavailable by design.** No model is trained; the dashboard shows
MODEL NOT TRAINED. The only real-data numbers are research-grade, single-session,
leave-one-recording-out estimates on the original (auto-scale) cohort:
RF macro-F1 ≈ 0.84 (WALKING recall 1.00; errors are STANDING↔EMPTY;
window-level empty FPR 0.30). These are feature-set research numbers with
optimism caveats (one room, one person, shared environment), not deployment
accuracy. Deployment accuracy requires the fixed-scale protocol below and the
frozen S05/S06 holdout.

## 9. Remaining hardware and data limitations

- **Hardware disconnected at ~00:17** (`read failed: [Errno 6] Device not
  configured`, t=940; no USB serial devices present now). Collectors were
  stopped cleanly; nothing is running. Recording `live-20261118-235845` is
  complete and preserved through t=940.
- Fixed-scale cohort: session S01 open with ONE standing capture; its dataset
  reference is currently INVALIDATED (a manual calibration replaced it for the
  trial). S05/S06 do not exist. One person, one layout so far.
- 5 Hz sampling: Nyquist 2.5 Hz; no high-frequency motion information exists
  and none was invented (FFT-band features measure aliased energy, as documented
  in the code).
- Static single-link presence is intrinsically placement-sensitive (0.66 vs
  0.20 dB at the same nominal position).

## 10. Exact next steps for tomorrow's recording session

1. Reconnect RX1 (yellow sticker, `/dev/cu.usbserial-0001`) and TX
   (`/dev/cu.usbserial-4`). Verify MAC `e0:8c:fe:e6:79:d0` (RX still runs the
   fixed-scale firmware; do NOT reflash).
2. Start the collector: `python3 -u live_csi.py --port /dev/cu.usbserial-0001
   --http-port 8766 --minutes 90 --dataset-dir datasets/presence-fixed-scale`
   (use `--resume-session` conventions via the dashboard Resume checkbox).
3. Dashboard: resume session S01 (P01, layout-10ft-1), record a fresh 30 s
   empty-room reference (the current one is invalidated).
4. Finish the remaining 14 scheduled captures of S01.
5. Record session S03 (same person/layout) with the standing-repeatability
   block from `outputs/p5_findings.md` section 4 (5x same-position standing,
   near-endpoint positions, still-vs-sway pairs, post-capture empty spans).
6. Record S04 as the third training session, then S05 and S06 as the frozen
   test sessions (>= 10 captures per class each; per_class=5 meets it exactly).
   Never touch S05/S06 until models are frozen.
7. Then: `presence_ml.py train` (>= 3 sessions) → `presence_ml.py evaluate`
   (once, on S05/S06) → only then discuss real accuracy.

## 11. Commands to reproduce

```bash
cd /Users/shivam/esp/phantom-hardware
python3 experiments/overnight-20261119/p1_forensic_standing.py   # trial reproduction + drift
python3 experiments/overnight-20261119/p1b_timeline.py           # per-second timelines
python3 experiments/overnight-20261119/p1c_signature.py          # profile correlations
python3 experiments/overnight-20261119/p2_feature_benchmark.py   # tie-correct AUC rankings
python3 experiments/overnight-20261119/p3_baselines.py           # 10v30, false alarms, drift
python3 experiments/overnight-20261119/p4_models.py              # LORO detector comparison
python3 experiments/overnight-20261119/p8_latency_memory.py      # latency/memory
python3 -m unittest test_csi_metrics test_csi_trial test_presence test_csi_extensions \
    test_csi_http test_csi_spatial test_csi_cnn test_csi_live_hysteresis
```

## 12. How to revert every change

- Feature additions: revert `csi_features.py`, `csi_dataset.py`,
  `presence_ml.py`, `presence_compare.py`, `csi_live_model.py` to their
  2026-11-18 23:38 state (no git; mtimes listed in the audit). Existing feature
  outputs were never altered, so reverting is safe for any future bundle.
- Hysteresis: revert `csi_live_model.py` only; `smooth()` itself is unchanged.
- Dashboard: revert `live_csi.html` (only two display additions).
- CNN: delete `csi_cnn.py`, `test_csi_cnn.py` (unused by the RF pipeline).
- New tests/experiments: delete `test_csi_spatial.py`,
  `test_csi_live_hysteresis.py`, `experiments/overnight-20261119/`.
- Firmware: untouched tonight. RX1 still runs the fixed-scale build; rollback
  remains `firmware-experiments/rx-fixed-scale-v1/manifest.json` (verified
  backup `backups/rx-e08cfee679d0-pre-fixed-scale-20261118-234707-115200.bin`).
- No recordings, datasets, labels, or existing checkpoints were modified.
- No processes are left running.
