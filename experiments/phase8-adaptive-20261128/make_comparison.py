"""Formats run-01/results.json into comparison tables. Reads only; recomputes nothing."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = [("p7_dual_cnn", "Original CNN (phase 7 dual radar)"),
           ("firmware_or", "Radar-native (firmware presence, either radar)"),
           ("mean", "Decision-level fusion (mean of experts)"),
           ("any_radar", "Rule fusion (any radar)"),
           ("adaptive", "Adaptive fusion")]


def pct(v):
    return "n/a" if v is None else f"{v:.2f}"


def main():
    r = json.loads((HERE/"run-01"/"results.json").read_text())
    scen = r["scenarios"]
    out = ["# Phase 8 comparison (generated from run-01/results.json)", "",
           f"Status: {r['status']}; independently validated: {r['independently_validated']}.", "",
           r["exploratory"], "",
           "## Static trials, 54 windows (leave-one-block-out experts)", "",
           "Cell = macro F1 / occupancy accuracy / false-empty rate / no-decision rate. "
           "Radar-native has no activity classes, so its macro F1 is n/a.", "",
           "| Scenario | "+" | ".join(n for _, n in METHODS)+" |",
           "|---|"+"---|"*len(METHODS)]
    table = {}
    for key, rows in r["static"].items():
        label = scen[key]["description"]
        cells = []
        for m, _ in METHODS:
            v = rows[m]
            table.setdefault(key, {})[m] = {k: v[k] for k in ("macro_f1", "occupancy_accuracy", "false_empty_rate",
                                                               "unknown_rate", "n")}
            cells.append(" / ".join(pct(v[k]) for k in ("macro_f1", "occupancy_accuracy", "false_empty_rate",
                                                         "unknown_rate")))
        out.append(f"| {label} | "+" | ".join(cells)+" |")
    out += ["", "## Event trials, recorded data (agreement with planned-cue occupancy per phase)", "",
            "Phases follow planned cue times, not measured crossings.", "",
            "| Trial | Phase | Windows | "+" | ".join(n for _, n in METHODS)+" |",
            "|---|---|---|"+"---|"*len(METHODS)]
    events = {}
    for e in r["events"]:
        phases = e.get("phases") or [dict(agreement=e["occupancy_agreement"], reference=e["reference"],
                                          windows=e["windows"], interval_s="whole trial")]
        for i, ph in enumerate(phases):
            events.setdefault(e["scenario"], []).append(dict(recording_id=e["recording_id"], phase=i,
                                                              reference=ph["reference"], windows=ph["windows"],
                                                              agreement={m: ph["agreement"].get(m) for m, _ in METHODS}))
            if e["scenario"] == "recorded":
                out.append(f"| {e['recording_id']} | {i+1} {ph['reference']} {ph['interval_s']} s | {ph['windows']} | "
                           + " | ".join(pct(ph["agreement"].get(m)) for m, _ in METHODS)+" |")
    out += ["", "## B02-06 (radar 1 blind in the room), events under simulated sensor loss", "",
            "Agreement in the OCCUPIED phase; 0.00 = false empty or no decision.", "",
            "| Scenario | "+" | ".join(n for _, n in METHODS)+" |", "|---|"+"---|"*len(METHODS)]
    for s, rows in events.items():
        for row in rows:
            if row["recording_id"].startswith("B02-06") and row["reference"] == "OCCUPIED":
                label = "Recorded data, unmodified" if s == "recorded" else scen[s]["description"]
                out.append(f"| {label} | "+" | ".join(pct(row["agreement"][m]) for m, _ in METHODS)+" |")
    (HERE/"comparison.md").write_text("\n".join(out)+"\n")
    (HERE/"comparison.json").write_text(json.dumps(dict(source="run-01/results.json", status=r["status"],
                                                        independently_validated=r["independently_validated"],
                                                        static=table, events=events), indent=1)+"\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
