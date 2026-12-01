"""Final evaluation of the PACKAGED activity bundle (models/activity-v1).

Replays the classroom acquisition through phantom_activity_model.ActivityModel
(the exact artifact the live engine loads) and scores decisions against the
frozen manifest. Discipline: the bundle is already frozen; this is a single
evaluation with no parameter changes. Test-split rows are the held-out
generalization evidence for the shipped artifact; train rows are in-sample
plumbing validation only.
"""
import argparse
import collections
import json
import os
import time

import numpy as np

from phantom_activity_live import decode_csi, radar_vec
from phantom_activity_model import ActivityModel
from phantom_rep_study_classroom import trial_grid, trial_labels

FS = 20.0
WIN_S = 4.0
HOP_S = 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default="models/activity-v1")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--acq", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    model = ActivityModel.load(args.bundle)
    man = json.load(open(args.manifest))
    spans = [t for t in man["trials"] if t["status"] == "done"
             and t["verdict"] in ("valid", "questionable")]
    split = {t["trial_id"]: t.get("split") for t in man["trials"]}

    events = []
    with open(os.path.join(args.acq, "radar1", "events.jsonl")) as fh:
        for line in fh:
            if '"packet"' not in line:
                continue
            r = json.loads(line)
            if r.get("kind") == "packet":
                p = r["payload"]
                events.append((p["host_ns"], "r1", p))
    with open(os.path.join(args.acq, "radar2", "events.jsonl")) as fh:
        for line in fh:
            if '"csi_packet"' in line:
                r = json.loads(line)
                if r.get("kind") != "csi_packet":
                    continue
                p = r["payload"]
                z, ok = decode_csi(p.get("raw_hex", ""))
                if ok:
                    events.append((p["host_ns"], "csi", (p["host_ns"], z)))
            elif '"peripheral_packet"' in line:
                r = json.loads(line)
                if r.get("kind") != "peripheral_packet":
                    continue
                p = r["payload"]
                v = p.get("values") or {}
                a = (v.get("accelerometer1") or {}).get("xyz_m_s2") or [0, 0, 0]
                l = (v.get("light1") or {}).get("adc_raw") or 0
                events.append((p["host_ns"], "aux", [a[0], a[1], a[2], float(l)]))
            elif '"packet"' in line:
                r = json.loads(line)
                if r.get("kind") == "packet":
                    p = r["payload"]
                    if p.get("sensor") == "radar2":
                        events.append((p["host_ns"], "r2", p))
    events.sort(key=lambda e: e[0])
    print(f"stream: {len(events)} events", flush=True)

    buf, r1b, r2b, axb = collections.deque(), collections.deque(), collections.deque(), collections.deque()
    t0 = events[0][0]
    last_hop = None
    decisions = []
    lat = []
    for t_ns, kind, p in events:
        if kind == "csi":
            buf.append(p)
        elif kind == "r1":
            r1b.append((t_ns, radar_vec(p.get("values"))))
        elif kind == "r2":
            r2b.append((t_ns, radar_vec(p.get("values"))))
        else:
            axb.append((t_ns, p))
        cut = t_ns - int(WIN_S * 1e9)
        for dq in (buf, r1b, r2b, axb):
            while dq and dq[0][0] < cut:
                dq.popleft()
        if last_hop is None or t_ns - last_hop >= HOP_S * 1e9:
            last_hop = t_ns
            if len(buf) < 24:
                continue
            ts = np.array([b[0] for b in buf], dtype=np.int64)
            zs = np.stack([b[1] for b in buf])
            _g, gz, mask = trial_grid(zs, ts)
            if gz is None or len(gz) < int(WIN_S * FS * 0.7):
                continue
            r1 = [v for _t, v in r1b]; r1t = [t for t, _v in r1b]
            r2 = [v for _t, v in r2b]; r2t = [t for t, _v in r2b]
            ax = [v for _t, v in axb]
            pred = model.predict(gz, r1, r2, r1t, r2t, ax)
            lat.append(pred["latency"]["total_ms"])
            fused = pred["views"]["fused"]
            tr = None
            for s in spans:
                if s["start_mono_ns"] <= t_ns <= s["end_mono_ns"]:
                    tr = s
                    break
            lab = trial_labels(tr) if tr else None
            decisions.append(dict(t_ns=int(t_ns),
                                  split=(split.get(tr["trial_id"]) if tr else None),
                                  pred=dict(occ=fused["occ"]["pred"],
                                            count=fused["count"]["pred"],
                                            cls3=fused["cls3"]["pred"],
                                            movement=fused["movement"]["pred"]),
                                  novelty=pred["novelty"],
                                  truth=(dict(trial=tr["trial_id"], occ=lab["occ"],
                                              cls3=lab["cls3"], count=str(tr["occupant_count"]),
                                              movement=lab["movement"]) if tr else None)))

    # Clock note: manifest mono_ns and journal host_ns are the SAME clock
    # family (verified: trial T001 CSI starts ~1.2 s after its manifest start,
    # the audit trim margin). The overnight "3767 s mismatch" was a
    # misdiagnosis: trials simply begin 63 min into the acquisition.
    out = dict(schema="phantom-bundle-eval-v1",
               generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               bundle=args.bundle, n_decisions=len(decisions),
               latency_ms=dict(p50=float(np.percentile(lat, 50)) if lat else None,
                               p95=float(np.percentile(lat, 95)) if lat else None))
    labeled = [d for d in decisions if d["truth"]]
    for sp in ("train", "test"):
        sel = [d for d in labeled if d["split"] == sp]
        if not sel:
            out[sp] = "no decisions"
            continue
        empty = [d for d in sel if d["truth"]["occ"] == "EMPTY"]
        cls3 = [d for d in sel if d["truth"]["cls3"] is not None]
        out[sp] = dict(
            n_decisions=len(sel), n_trials=len({d["truth"]["trial"] for d in sel}),
            occ_acc=round(float(np.mean([d["pred"]["occ"] == d["truth"]["occ"] for d in sel])), 4),
            false_occupied=(round(float(np.mean([d["pred"]["occ"] != "EMPTY" for d in empty])), 4)
                            if empty else None),
            cls3_acc=(round(float(np.mean([d["pred"]["cls3"] == d["truth"]["cls3"] for d in cls3])), 4)
                      if cls3 else None),
            count_acc=round(float(np.mean([d["pred"]["count"] == d["truth"]["count"] for d in sel])), 4),
            movement_acc=round(float(np.mean([d["pred"]["movement"] == d["truth"]["movement"]
                                              for d in sel if d["truth"]["movement"] is not None])), 4))
    out["note"] = ("bundle evaluated AS SHIPPED; test split = frozen partition, "
                   "single evaluation, no tuning. Train rows are in-sample.")
    out["elapsed_s"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out, "replay-bundle-metrics.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(args.out, "replay-bundle-decisions.jsonl"), "w") as fh:
        for d in decisions:
            fh.write(json.dumps(d) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
