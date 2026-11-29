# Phase 6 assessment — two-person detection on a single link

## Information sufficiency (assessment, no claims)

- One 20 MHz HT-LTF link (56 amplitude subcarriers, ~5 packets/s) carries, per
  window, a 56-dim spatial pattern plus its temporal statistics. Two people
  plausibly perturb more subcarriers more strongly, and two movers decorrelate
  the temporal structure more than one. Whether that separates ONE from TWO is
  an empirical question with NO labeled evidence yet.
- Static counting is the hard case (same lesson as Phase 1): one static person
  is already borderline at 10 ft; a second static person adds an
  inconsistent, placement-dependent increment. Expect ZERO/ONE/TWO confusion
  concentrated in ONE-vs-TWO static.
- Existing honest scaffolding: `csi_collect` supports TWO_PEOPLE sessions with a
  distinct second participant ID and guided schedules; `csi_hierarchy.HierarchicalRF`
  implements presence -> motion -> count staging; `presence_ml` refuses counting
  claims when holdout windows lack any class. Nothing to rebuild.

## Recommended design (when data exists)

- Hierarchical: Stage 1 EMPTY vs PRESENT (strongest evidence); Stage 2 STILL vs
  MOVING (temporal features, AUC ~1.0 already); Stage 3 ONE vs TWO among PRESENT
  (the weak stage; must publish its own confusion and abstain when uncertain).
- Never fold count uncertainty into presence: a TWO called ONE is still PRESENT.

## Guided recording scenarios (to add when the three-class model is validated)

1. Two standing: S1 + S3 simultaneously (one near midpoint, one near RX).
2. One standing + one walking: S2 + W1.
3. Two walking: W1 + W2 (different paths/speeds).
4. Transitions: person 2 enters/leaves while person 1 stays.
5. Same per_class counts as the single-person protocol; second_person_id recorded;
   sessions balanced so ONE and TWO windows share room/time conditions.

## When more hardware is needed

- If ONE-vs-TWO static remains near chance after the protocol above: add a second
  ESP32 receiver at a non-collinear angle (spatial diversity) — cheap and the
  software already timestamps per-receiver; or add mmWave (e.g., low-cost 60 GHz
  module) as a counting sensor fused at the decision level. Indicators:
  per-subcarrier profile overlap between ONE and TWO static, and Stage-3
  abstention rate persistently high across placements.

## Compatibility

Nothing here changes current hardware, firmware, cohorts, or the three-class plan.
