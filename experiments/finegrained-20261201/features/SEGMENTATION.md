# PH5 — Event segmentation vs fixed windows

Generated: 2026-12-01 · Data: `segmentation-report.json`, `viz/seg-traces.png` · Code: `segmentation.py`, `run_segmentation.py`

Discipline: train split only; grouped-by-trial CV; ground truth is trial-level (no within-trial boundary annotations exist), so segmentation quality is judged by discovered structure and downstream classification, never by invented boundary labels.

## What was tried

Three independent segmenters on the CSI motion-intensity (MI) stream (+ top-3 amplitude PC projections for the multivariate methods):

1. **Adaptive threshold** — rolling median + 1.5×MAD with hysteresis, min segment 0.3 s, gap-merge 0.25 s.
2. **Binary change-point segmentation** — squared-error gain, top-down, ≤4 breaks.
3. **Tiny Gaussian HMM** — 3 states, diagonal covariance, EM implemented in-repo (no external HMM dependency).

## Structure findings (transition trials: entering/exiting/sit_to_stand/stand_to_sit)

| Trial | Activity | Duration | Active fraction (adaptive) | Segments | Change points | HMM states |
|---|---|---|---|---|---|---|
| T045 | entering | 7.2 s | 0.00 | none | 4 scattered | 3 (forced) |
| T046 | entering | 9.3 s | 0.12 | 1 (late) | 4 scattered | 3 |
| T047 | exiting | 13.2 s | 0.08 | 2 (partial) | 4 clustered early | 3 |
| T048 | exiting | 13.2 s | 0.06 | 2 (partial) | 4 clustered early | 3 |
| T049 | sit_to_stand | 7.3 s | 0.00 | none | 4 scattered | 3 |
| T050 | sit_to_stand | 5.7 s | 0.16 | 2 (late) | 4 scattered | 3 |
| T051 | stand_to_sit | 5.5 s | 0.00 | none | 4 scattered | 3 |

**Negative result:** a per-trial adaptive MI threshold cannot isolate transitions. On quiet-dominant trials the threshold tracks noise, because a few steps into the room or a 1 s posture change produces a *small* MI bump relative to trial-level gain (subject position/orientation dominates absolute MI). Change points fire but do not align to plausible event structure. The HMM separates states, but on these trials the states partition noise, not events.

## Event-based classification vs fixed windows

Event features = full Ph4 family set computed per adaptive segment (≥0.4 s, mask ≥0.7; long segments chopped at local MI minima, ≤8 s).

| Task | Event segments | Event logreg pooled BA | Fixed 4 s ALL-features logreg pooled BA |
|---|---|---|---|
| fine (11-class) | 78 (entering, sit_to_stand dropped: <2 trials with segments) | .142 | .146 |
| cls3 | 37 | .905 (n=37, small-sample) | .630 |

Reading: event classification does NOT beat fixed windows, and the segment yield is the tell — continuous activities produce one long segment per trial (nothing gained over fixed windows), while static poses (sitting/standing) produce *no* active segments at all (they live below the activity threshold by definition). The cls3 event number is small-sample (37 segments, 5 folds) and not comparable in kind.

## Conclusions for the mission

1. **Fixed-window dilution is not the binding failure for transitions** — their signatures are intrinsically weak in amplitude-MI space *and* they have 1-2 trials of data (R3 data floor dominates).
2. **Multi-scale windows are the correct remedy**, not pre-segmentation: 0.5-2 s windows give short events undiluted coverage (Ph4 scale sweep), and they keep every trial in every analysis.
3. Segmentation remains useful for **streaming deployment** (when to emit a prediction) and for the **blind replay mode** (Ph16), where a coarse active/quiet gate on *normalized* MI (robust z-score against the trial's own median) is sufficient. It is not a recognition front-end.
4. For transition classes specifically, the path is Ph14 (targeted failure analysis, e.g., onset-relative features, more trials) rather than better segmentation of the existing trials.
