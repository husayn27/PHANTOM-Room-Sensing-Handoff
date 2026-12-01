#!/usr/bin/env python3
"""Physical validation recorder: polls the studio LIVE state ~1 Hz and logs
activity-engine predictions + classic-engine decisions to JSONL.

Ground truth is recorded SEPARATELY in markers.jsonl (operator-written).
Predictions here are never labels.

Usage: python3 record_live.py [out.jsonl]
"""
import json
import sys
import time
import urllib.request

OUT = sys.argv[1] if len(sys.argv) > 1 else "experiments/physical-20261201/live-predictions.jsonl"
URL = "http://127.0.0.1:8777/api/state"


def fetch():
    with urllib.request.urlopen(URL, timeout=5) as r:
        return json.loads(r.read().decode())


def main():
    with open(OUT, "a", buffering=1) as f:
        while True:
            row = {"t_wall": time.time(), "t_mono_ns": time.monotonic_ns(),
                   "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            try:
                s = fetch()
                a = s.get("activity") or {}
                last = a.get("last") or {}
                nov = last.get("novelty") or {}
                ck = last.get("closest_known") or {}
                hl = last.get("health") or {}
                d = s.get("decision") or {}
                row.update({
                    "mode": s.get("mode"), "input_source": s.get("input_source"),
                    "is_simulated": s.get("is_simulated"),
                    "status": a.get("status"), "ticks": a.get("ticks"),
                    "infer_ms_ema": a.get("infer_ms_ema"),
                    "free_movement": a.get("free_movement"),
                    "open_event": (a.get("open_event") or {}).get("id")
                                  if isinstance(a.get("open_event"), dict) else a.get("open_event"),
                    "occ": last.get("occ"), "occ_conf": last.get("occ_conf"),
                    "count": last.get("count"),
                    "cls3": last.get("cls3"), "cls3_conf": last.get("cls3_conf"),
                    "movement": last.get("movement"), "intensity": last.get("intensity"),
                    "novelty_score": nov.get("score"), "novel": nov.get("novel"),
                    "closest_known": ck.get("cls3"),
                    "latency_ms": last.get("latency_ms"),
                    "csi_rate": hl.get("csi_rate"), "csi_packets": hl.get("csi_packets"),
                    "crc_fail": hl.get("crc_fail"),
                    "radar1": hl.get("radar1"), "radar2": hl.get("radar2"),
                    "classic_occupancy": d.get("occupancy"), "classic_label": d.get("label"),
                    "classic_compute_ms": d.get("compute_ms"),
                })
                row["error"] = None
            except Exception as e:  # studio hiccup must not kill the recorder
                row["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(row) + "\n")
            time.sleep(1.0)


if __name__ == "__main__":
    main()
