# PH14 — Failure-analysis iteration (statics: sitting/standing)

Generated: 2026-12-01 · Data: `ph14-results.json` · Code: `ph14_iteration.py`
Protocol: Ph13 paired-by-seed grouped CV (5 shuffled seeds, scale-matched controls).

## Hypothesis

win_l2 strips path gain, but sitting/standing differ partly by recording spot
(position) and micro-motion level. Add three gain/micro-motion dims from raw
amplitude (log mean gain, gain CV, stillness fraction) to the supported F base
(1s/shipped/logreg + win_l2).

## Result — hypothesis REJECTED

| Config | 5-seed mean ± std |
|---|---|
| CTRL (1s shipped raw) | .2256 ± .107 |
| F (CTRL + win_l2) | .2599 ± .116 |
| F+ (F + 3 gain dims) | .2409 ± .103 |

Paired F+ − F per seed: [−.047, −.027, −.014, +.009, −.016] → mean **−.019**,
better in 1/5 seeds. Statics recalls fell (sitting .33→.23, standing .25→.23,
entering .027→.013, means over seeds).

## Conclusion

Single-link feature iteration on statics is exhausted: the information that
separates sitting from standing at these spots is not in gain or micro-motion
beyond what shipped already encodes, and added dims dilute the 222-dim shipped
space at 2-5 trials/class. The supported path to statics is **spatial diversity**
(more links viewing the same body from different angles), i.e. the four-ESP32
mission — not more single-link features. entering remains data-floored
(1-2 usable windows at 1 s).

This closes the single-link iteration loop: Ph4→Ph14 maps the reachable
performance envelope of the current two-node hardware.
