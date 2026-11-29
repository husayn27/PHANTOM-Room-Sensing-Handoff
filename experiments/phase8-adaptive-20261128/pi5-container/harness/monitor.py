"""Test harness only: polls the dashboard and collector HTTP state once a second."""
import json
from pathlib import Path
import sys
import time
import urllib.request

duration, start_file = float(sys.argv[1]), Path(sys.argv[2])


def get(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=2) as r:
        return json.load(r)


while not start_file.exists():
    time.sleep(.05)
t0 = json.loads(start_file.read_text())["t0"]
while time.time()-t0 < duration:
    row = dict(tau=round(time.time()-t0, 1))
    try:
        s = get(8774)
        d = s["decision"]
        row.update(links={b: dict(state=v["state"], packet_age_s=None if v["packet_age_s"] is None
                                  else round(v["packet_age_s"], 2)) for b, v in s["source"]["links"].items()},
                   decision=None if d is None else dict(label=d["label"], occupancy=d["occupancy"],
                                                        confidence=round(d["confidence"], 3) if d["confidence"] else None,
                                                        mode=d["mode"], available=d["available"], missing=d["missing"],
                                                        radar1=d["experts"]["radar1"]["label"],
                                                        radar2=d["experts"]["radar2"]["label"],
                                                        csi1=d["experts"]["csi1"]["label"]),
                   strategies=None if not s.get("strategies") else
                   {k: v["occupancy"] for k, v in s["strategies"].items()},
                   stale_reason=s["stale_reason"], tails={b: t["error"] for b, t in s["source"]["tails"].items()},
                   engine_ms=s["performance"]["engine_ms"], cpu_percent=s["performance"]["cpu_percent"],
                   memory=s["performance"]["memory"])
    except Exception as exc:
        row["dashboard_error"] = str(exc)[:120]
    try:
        c = get(8772)
        row["collector"] = {b: dict(status=r["status"], frames=r["frames"], epoch=r["epoch"],
                                    error=(r["error"] or "")[:90], csi=r["csi"]["status"] if b == "radar2" else None)
                            for b, r in c["radars"].items()}
    except Exception as exc:
        row["collector_error"] = str(exc)[:120]
    print(json.dumps(row), flush=True)
    time.sleep(max(0., 1-(time.time()-t0) % 1))
