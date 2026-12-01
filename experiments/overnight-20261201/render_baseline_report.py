"""Render BASELINE_REPORT.md (Phase 2) from baseline-report.json."""
import json
import sys

out = sys.argv[1]
r = json.load(open(f"{out}/baseline-report.json"))
mods = r["modalities"]

L = []
A = L.append
A("# Phase 2 Frozen Baseline — deployed models on classroom ground truth\n")
A(f"Generated: {r['generated_utc']} | schema {r['schema']}")
A(f"Source of predictions: the deployed stack's OWN recorded live decisions "
  f"(`experiments/classroom/live-sessions/session-20261130-204102.jsonl`, "
  f"{r['decision_ticks']} ticks). No re-inference, no retraining. UNKNOWN -> abstain.")
A(f"Trials scored: {r['trials_scored']} (valid+questionable; windows from the frozen "
  "dataset manifest).\n")
A("## Headline: cross-environment transfer\n")
A("| modality | tick occ acc | trial occ acc | false-vacant | false-occupied | 3-class acc | 3-class macro F1 |")
A("|---|---|---|---|---|---|---|")
for m in ("wifi", "radar", "combined", "radar1", "radar2", "csi1", "cnn"):
    d = mods.get(m) or {}
    t = d.get("tick_occupancy") or {}
    tr = d.get("trial_occupancy") or {}
    c = d.get("tick_3class") or {}
    A(f"| {m} | {t.get('accuracy')} | {tr.get('accuracy')} | {t.get('false_vacant_rate')} "
      f"| {t.get('false_occupied_rate')} | {c.get('accuracy')} | {c.get('macro_f1')} |")
A("\nOriginal-room within-session reference (phase8 results.json, EXPLORATORY, not "
  "independently validated): adaptive/any_radar/radar experts occupancy 1.0; "
  "csi_v2_dynamic (deployed wifi RF lineage) 0.796; p7_dual_cnn 1.0.")
A("\n## Reading the transfer gap\n")
A("- Radar occupancy: 1.0 -> 0.932 tick (0.953 trial). Degradation is modest for "
  "presence detection but the empty-room behavior changed sharply: 60.5% of empty-room "
  "ticks were called occupied. With only 3 empty trials and participants waiting "
  "immediately outside, through-wall/doorway adjacent-space detection is the likely "
  "mechanism; treat empty-room false-occupied rates as inflated by adjacent-space "
  "activity, not pure noise.")
A("- Wi-Fi CSI RF: 0.796 (within-session) -> 0.890 tick / 0.922 trial occupancy, and "
  "0.828 3-class — BUT it called every empty-room tick occupied (false-occupied 1.0). "
  "The model never saw a classroom empty room; its 'empty' class is room-specific. "
  "This is the canonical cross-environment Wi-Fi failure and the motivation for "
  "empty-reference normalization (Phase 10).")
A("- Combined stays the strongest 3-class pipeline (0.843 acc); CSI carries activity "
  "structure the radars lack (radar1-only 0.573).")
A("- phase7 CNN (cnn): 0.726 3-class, 0.840 false-occupied — weakest transfer.")
A("\n## Entry detection latency (first sustained OCCUPIED, n<=2 entry trials; "
  "+/-0.5 s alignment uncertainty)\n")
A("```json\n" + json.dumps(r["entry_detection_latency_s"], indent=1) + "\n```")
A("Wi-Fi/CSI detected entry ~0.8 s; radars 4-6 s. Tiny sample; treat as hypothesis "
  "for the transition-latency study, not a measured capability.\n")
A("## Stability and calibration\n")
for m in ("wifi", "radar", "combined"):
    d = mods[m]
    A(f"- {m}: mean flip rate {d['stability']['mean_flip_rate']} per tick transition; "
      f"mean p_occupied {d['calibration']['mean_p_occupied']} (uncalibrated).")
A("\n## Verdict\n")
A("The deployed stack transfers PRESENCE detection to the classroom with modest loss "
  "but transfers EMPTY-ROOM rejection badly (wifi worst). Activity structure transfers "
  "best through the combined pipeline. All subsequent experiments are measured against "
  "this table as the immutable baseline.")
open(f"{out}/BASELINE_REPORT.md", "w").write("\n".join(L) + "\n")
print(f"wrote {out}/BASELINE_REPORT.md")
