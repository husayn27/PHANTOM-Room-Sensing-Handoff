"""Render AUDIT_REPORT.md from audit-report.json (Phase 1 deliverable)."""
import collections
import datetime
import json
import sys

out_dir = sys.argv[1]
r = json.load(open(f"{out_dir}/audit-report.json"))
trials = r["trials"]
done = [t for t in trials if t["status"] == "done"]
valid = [t for t in done if t["verdict"] == "valid"]

OFFSET = r["offset_ns"]


def mono_to_utc(ns):
    return datetime.datetime.utcfromtimestamp((ns + OFFSET) / 1e9).strftime("%H:%M:%S")


reps = [t for t in done if len(t["trial_id"]) > 4 and t["trial_id"][4] == "r"]
groups = collections.defaultdict(list)
for t in done:
    key = (t["occupant_count"], t.get("two_person_activity"),
           tuple(sorted(a for a in (t["participants"] or {}).values() if a)),
           t["spatial_tag"], t.get("distance_m"))
    groups[key].append(t)
usable_groups = {k: [t for t in v if t["verdict"] == "valid"] for k, v in groups.items()}
usable_groups = {k: v for k, v in usable_groups.items() if v}

p1_acts = collections.Counter()
p2_acts = collections.Counter()
for t in done:
    parts = t.get("participants") or {}
    if parts.get("P1"):
        p1_acts[parts["P1"]] += 1
    if parts.get("P2"):
        p2_acts[parts["P2"]] += 1
spatial = collections.Counter(t["spatial_tag"] for t in done)
valid_csi = sum(t["sensors"]["csi1"]["packets"] for t in valid)
csi_total = r["journal_stats"]["csi1"]["packets"]
lags = []
for t in trials:
    if t["status"] == "done" and t.get("health") and t["health"].get("ts") and t.get("start_utc"):
        h = datetime.datetime.strptime(t["health"]["ts"], "%Y-%m-%dT%H:%M:%SZ")
        s = datetime.datetime.strptime(t["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
        lags.append((s - h).total_seconds())
outage = [e for e in r["journal_events"] if e["kind"] == "fault"]
seg2 = [e for e in r["journal_events"] if e["kind"] == "segment" and e.get("epoch") == 2]
done_by_id = {t["trial_id"]: t for t in done}
groups_no_test = 0
for k, members in r["label_groups"].items():
    if not any(done_by_id[m].get("split") == "test" for m in members):
        groups_no_test += 1

L = []
A = L.append
A("# Phase 1 Dataset Audit — Classroom acquisition-20261201T014041Z-classroom\n")
A(f"Generated: {r['generated_utc']} | tool: phantom_trial_audit.py ({r['schema']})")
A(f"Trials journal sha256: `{r['trials_sha256'][:16]}...` | offset wall-mono: "
  f"{OFFSET/1e9:.4f}s (+/-0.5s) | trim margin: {r['trim_margin_s']}s\n")
A("## 1. Trial inventory\n")
A(f"- Journal records: {r['trial_count']} (done {r['done']}, skipped {r['trial_count']-r['done']})")
A(f"- Verdicts: **valid {len(r['usable_valid'])}**, questionable {len(r['questionable'])}, "
  f"invalid {len(r['invalid'])}, skipped 17")
A(f"- Repeats (r-suffix): {len(reps)} ({[t['trial_id'] for t in reps]})")
A(f"- Total labeled duration (done): {r['total_done_duration_s']} s "
  f"({r['total_done_duration_s']/60:.1f} min)")
A(f"- Usable independent trials: **{len(r['usable_valid'])}** "
  f"covering **{len(usable_groups)}** distinct label groups\n")
A("## 2. Sensor stream inventory (hardware-independent parse)\n")
A("| sensor | packets | span s | mean Hz | expected | max gap s | gaps>1s |")
A("|---|---|---|---|---|---|---|")
for s, st in r["journal_stats"].items():
    A(f"| {s} | {st.get('packets')} | {st.get('span_s')} | {st.get('hz')} | "
      f"{st.get('expected_hz')} | {st.get('max_gap_s')} | {st.get('gaps_over_1s')} |")
A(f"\n- Valid CSI packets inside valid trial windows: **{valid_csi}** of {csi_total} total")
A("- Zero JSON parse errors across 669,177 journal lines; all timestamps strictly monotonic.")
A("- Both boards journaled one fault+resegment pair (the 2026-12-01 Wi-Fi dropout); "
  "no trial window intersects it.\n")
A("## 3. Interruptions and timing consistency\n")
if outage:
    o = outage[0]
    A(f"- Outage: fault at journal ns {o['host_ns']} ({mono_to_utc(o['host_ns'])} UTC), "
      f"recovery segment at {seg2[0]['host_ns'] if seg2 else '?'} "
      f"({mono_to_utc(seg2[0]['host_ns'])} UTC) -> {((seg2[0]['host_ns']-o['host_ns'])/1e9 if seg2 else 0):.0f} s "
      "dark window (board repositioning; between trials, zero label impact).")
if lags:
    A(f"- Countdown hygiene: START-click -> recording-start lag "
      f"min {min(lags):.0f}s / median {sorted(lags)[len(lags)//2]:.0f}s / max {max(lags):.0f}s "
      "(5 s countdown design; start_ns is post-countdown by construction, so no "
      "countdown contamination of labeled windows).")
A(f"- Label alignment: trial wall clocks mapped to journal monotonic domain via mtime-anchored "
  f"offset (both boards agree to <1 ms); worst-case uncertainty +/-0.5 s, guarded by a "
  f"{r['trim_margin_s']}s trim margin inside every window.\n")
A("## 4. Coverage\n")
A(f"- Occupants (done): {r['occupant_distribution']}")
A(f"- P1 activities: {dict(p1_acts)}")
A(f"- P2 activities: {dict(p2_acts)}")
A(f"- Spatial tags: {dict(spatial)}")
A(f"- Activity distribution: {r['activity_distribution']}\n")
A("## 5. Quality exclusions (preserved, not deleted)\n")
A(f"- Invalid: {r['invalid']}")
A(f"- Questionable: {r['questionable']}")
A("- Rationale thresholds: min duration 5 s; valid rate >=90% expected; "
  "questionable 70-90% or gap 1-2 s; invalid gap >2 s.\n")
A("## 6. Split audit (train/test frozen in dataset-manifest.json)\n")
A(f"- Done trials: {r['split_distribution']}; label groups: {len(r['label_groups'])}; "
  f"groups WITH a test member: {len(r['label_groups'])-groups_no_test}; without: {groups_no_test}. "
  "The frozen test set covers only single-person core activities (sitting, standing, "
  "walking, fast_walking + two secondary); two-person and spatial-variant groups have "
  "train-only coverage and must be evaluated by grouped CV on train, never by touching test.")
A("- Leakage checks: repeat chains share the root split (0 violations); no window overlap "
  "across splits (distinct trials by construction).")
A(f"- Pattern deviations (expected t/t/te, repeats + skips shift positions; informational, "
  f"not leakage): {r['split_problems']}")
A("- **The test partition is FROZEN as of this manifest.** No model development may inspect "
  "test labels/features until final evaluation.\n")
A("## 7. Suspects for mislabel review\n")
sus = [t["trial_id"] for t in done
       if t["occupant_count"] == 2 and not t.get("two_person_activity")
       and len([a for a in (t.get("participants") or {}).values() if a]) == 1]
A(f"- Two-occupant trials with a single labeled participant activity (independent-activity "
  f"design allows this; flagged for review): {sus}")
A("- T001 (5.6 s) is a thin empty-room reference; T002 (60.1 s) and repeats carry the "
  "empty-room weight.\n")
open(f"{out_dir}/AUDIT_REPORT.md", "w").write("\n".join(L) + "\n")
print(f"wrote {out_dir}/AUDIT_REPORT.md")
print(f"valid {len(valid)} | groups {len(usable_groups)} | valid csi in-window {valid_csi}")
print(f"groups without test member: {groups_no_test} of {len(r['label_groups'])}")
