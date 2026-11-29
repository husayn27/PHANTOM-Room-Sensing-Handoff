# Phase 3 findings — baselines

Script: `p3_baselines.py`; data: `outputs/p3_baselines.json`. `csi_baseline.py` unchanged.

## Measured

- **10 s vs 30 s references** (15 paired, original cohort): noise 0.099 vs 0.111 dB,
  limit 1.0 vs 1.0 dB (floor). No measurable advantage to 30 s in this environment.
- **Own-capture empty false-alarm rate**: 0.000 (fresh reference).
- **Stale cross-empty false-alarm rate** (references minutes old, 20 pairs): 0.000 for
  both durations. Drift alone does not trip the 1.0 dB limit.
- **But stale references consume the margin**: fixed-scale evening, verified empty span —
  fresh reference (49 s old): median score 0.15 dB; stale (6-9 min old): 0.54-0.63 dB
  against the same 1.0 dB limit. Drift shifts the empty operating point toward the
  threshold, masking weak standing responses rather than causing false alarms.
- **Intra-reference drift** (auto-scale cohort): 0.392 dB median between the first and
  last thirds of accepted 30 s references. Accepted baselines are not static.
- **Linear drift extrapolation fails**: predicting reference 3 from the 1→2 drift rate
  gives 0.59 dB median error vs 0.26-0.30 dB for simply holding a stale reference.
  Drift over minutes is not linear or predictable. Do not implement extrapolative
  drift compensation.

## Conclusions

1. Reference age, not duration, is the binding constraint. Re-referencing between
   activity blocks beats longer references. (Collection protocol already re-references
   per recording burst; keep it.)
2. Keep the existing accepted fixed-scale baseline method as-is (rollback preserved).
   No gate loosening anywhere.
3. Median/MAD robust statistics already in place remain appropriate.
4. Drift handling belongs in features (shape space, persistence, exceed-fraction)
   and in re-reference policy, not in reference extrapolation.
