"""Test harness only: polls the phase 9 dashboard, the phase 8 dashboard and the collector once a second."""
import json
from pathlib import Path
import sys
import time
import urllib.request

duration, start_file, final_path = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def get(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as r:
        return json.load(r)


while not start_file.exists():
    time.sleep(.05)
t0 = json.loads(start_file.read_text())["t0"]
last = None
while time.time()-t0 < duration:
    row = dict(tau=round(time.time()-t0, 1))
    try:
        s = last = get(8775)
        tr, d, v, an = s["track"], s["decision"], s["supervisor"], s["anomalies"]
        row.update(links={b: x["state"] for b, x in s["source"]["links"].items()},
                   tracker=None if tr is None else dict(state=tr["state"], activity=tr["activity"],
                                                        reliability=tr["reliability"], csi_only=tr["csi_only"]),
                   phase8=None if d is None else dict(occupancy=d["occupancy"], label=d["label"], mode=d["mode"],
                                                      missing=d["missing"]),
                   supervisor=None if v is None else dict(status=v["status"], reliability=v["reliability"],
                                                          fallback=v["fallback"]["mode"]),
                   active=None if an is None else [a["code"] for a in an["active"]],
                   devices={k: x["state"] for k, x in (s["automation"] or {}).get("devices", {}).items()},
                   persisted=s["event_log"]["persisted_entries"],
                   phase9_ms=s["performance9"]["pipeline_ms"], engine_ms=s["performance"]["engine_ms"],
                   cpu_percent=s["performance"]["cpu_percent"], memory=s["performance"]["memory"])
    except Exception as exc:
        row["phase9_error"] = str(exc)[:120]
    try:
        d8 = get(8774)["decision"]
        row["phase8_dashboard"] = None if d8 is None else dict(occupancy=d8["occupancy"], mode=d8["mode"])
    except Exception as exc:
        row["phase8_error"] = str(exc)[:120]
    try:
        c = get(8772)
        row["collector"] = {b: dict(status=r["status"], frames=r["frames"], epoch=r["epoch"])
                            for b, r in c["radars"].items()}
    except Exception as exc:
        row["collector_error"] = str(exc)[:120]
    print(json.dumps(row), flush=True)
    time.sleep(max(0., 1-(time.time()-t0) % 1))
if last is not None:
    final_path.write_text(json.dumps(dict(tau=round(time.time()-t0, 1), events=last["events"], analytics=last["analytics"],
                                          automation=last["automation"], anomalies=last["anomalies"]), indent=1))
