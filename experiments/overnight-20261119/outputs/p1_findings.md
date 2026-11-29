# Phase 1 findings — why the stationary-person trial failed

Data: `recordings/live-20261118-235845` (fixed-scale firmware), trial events from its
`events.jsonl`, dataset `datasets/presence-fixed-scale/S01`. Scripts: `p1_forensic_standing.py`,
`p1b_timeline.py`, `p1c_signature.py`; outputs in `p1_*.json`.

## Confirmed (measured)

1. **Exact reproduction.** Recomputed trial per-second features from raw packets match the
   logged features bit-for-bit. The detector abstained by design: separation 0.31 vs required 3.0.
2. **Stream is healthy.** Empty-room noise floor shape_db 0.14 dB, ~5 packets/s, no clipping,
   no channel changes. Fixed-scale firmware resolved the earlier calibration-gate failures.
3. **The detector failed on features, not hardware.** Its two features are per-second medians
   of scalar shape_db and level_db. Standing (trial objects) collapsed to 0.222 vs clear 0.151.
   All 56-subcarrier structure is discarded before any modeling happens.
4. **A stationary person on the link line can produce a large structured response.** Capture
   S01-R001 (standing, S1 midpoint): per-packet shape median 0.656 (p90 0.92) vs 0.10–0.15 for
   true empty; 51/56 subcarriers Bonferroni-significant vs the reference-adjacent span.
   The information exists in the per-subcarrier amplitudes.
5. **Static response magnitude is highly placement/posture sensitive.** Same nominal position,
   same person, two attempts: 0.66 dB RMS (R001) vs 0.20 dB (trial objects), and the two
   per-subcarrier profiles are uncorrelated (r = -0.10). A weak attempt lands near the noise
   floor and is honestly abstained.
6. **Reference drift is a first-order confound.** Verified empty-room references drift
   0.19–0.30 dB median per subcarrier over 3–10 min (max 1.45 dB). R001's steady standing
   profile correlates r = +0.665 with the (independently measured) empty-room drift direction:
   part of any "static person" shift measured against a minutes-old reference is drift, not
   the person. Weak static responses are drift-dominated.
7. **Person in room but off the link line** (operator at the computer) gives a near-noise steady
   profile (0.10 dB RMS) but elevated per-packet variability (shape median 0.26). Off-link
   presence expresses as variance, not as a stable spatial shift.
8. **Level features are unreliable on this hardware.** Periodic common-mode dips
   (−1.5..−2 dB across all 56 subcarriers, every few seconds, RSSI constant at −55,
   residual RMS ~0.2 dB). Not a physical channel change; most likely TX-side. Shape features
   (common level removed) are immune.

## Hypotheses (need the Phase 5 labeled protocol to confirm)

- H1: The rise inside R001's standing span (0.41 → 1.10 dB) is settling/micro-sway, i.e. much
  of the "static" response was residual motion, not a fixed body-shadow.
- H2: Robust drift handling (fresh references, drift-rate modeling) can separate slow drift
  from static presence, at the risk of absorbing truly static people into the baseline.
- H3: The existing per-subcarrier window features (tstd, adjacent-diff, PCA, FFT bands) will
  separate STANDING from EMPTY far better than the trial's two medians. Measured in Phase 2.

## Root cause statement

Hardware and firmware are exonerated (clean stream, healthy gates). The failure is the
combination of (a) a detector that collapses 56-subcarrier structure into two medians,
(b) a static-person response that is intrinsically weak and placement-sensitive at 10 ft,
and (c) reference drift of the same order as weak responses. Packet rate, scaling, and
clipping are not implicated.
