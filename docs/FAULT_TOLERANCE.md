# NEW-G — Generalization + fault tolerance

Status: all four mechanisms implemented and test-covered (simulated data).
Thresholds marked MEASURE are placeholders pending the Phase-10 protocol.

## Mechanism map

| Fault | Mechanism | Code |
|---|---|---|
| Link drops during inference | missing-link augmentation during training (p ∈ {0, .1, .2, .3}, pre-registered arm) | `multilink_models.apply_link_dropout` |
| Packets lost / orphaned / duplicated at acquisition | sequence-keyed matching with timeout; time never enters grouping | `phantom_multilink.PacketMatcher` |
| Degraded link quality (RSSI sag, invalid frames, CRC errors) | per-link health → 0..1 quality consumed by the assembler and NN trunks | `LinkHealth`, `quality_score`, `CrossLinkAssembler(quality=...)` |
| Node repositioned / room geometry changed | background-profile drift alarm per link (cosine distance on win_l2 profiles, sustain gate + cooldown) | `reposition.RepositionWatcher` |

## Reposition alarm semantics

- Profiles come from DECLARED-EMPTY periods only (never inferred emptiness).
- win_l2 normalization makes the metric **gain-invariant by construction**
  (tested: 37× gain change does not drift); only multipath-shape change
  (physical movement) drifts.
- Alarm means "re-measure `node_xy` / inspect the link", never "retrain"
  (see `docs/SPATIAL_INTELLIGENCE.md` governance).
- `threshold=0.05`, `sustain=5`, `cooldown=300 s` are MEASURE-flagged
  placeholders; Phase-10 calibrates them against deliberate reposition runs.

## Degradation contract (what the system promises)

1. Any single link loss: inference continues (mask/quality dims carry the
   loss); expected accuracy cost is measured in Phase-10 via the link-dropout
   arm, not asserted here.
2. Total loss of one NODE (its TX plus all its RX links): system degrades to
   the surviving topology (T3→T2-like); topology change is surfaced in Studio
   (NEW-I) and the registry file is the source of truth.
3. Drift alarms never mutate models; they open a re-measure task.
