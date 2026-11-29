import json, sys
from pathlib import Path
from phantom_recording import read_chain
import phantom_five as F
from phantom_peripherals import PeripheralDecoder
root = Path("recordings/phase7/P7-S01/B01-01-EMPTY-A01")
doc = json.loads((root/"session.json").read_text())
seen = {}
for e in read_chain(root/"events.jsonl"):
    if e["kind"] != "packet": continue
    p = e["payload"]; sid = p["sensor"]
    raw = bytes.fromhex(p["raw_hex"])
    if sid.startswith("radar"): v = F.decode_frame(raw)
    elif sid == "csi1":
        key = (sid, p["epoch"])
        if key not in seen:
            seen[key] = F.CSIParser(dict(identity=doc["source"]["receiver_mac"], identity_method="operator-port-map", csi_header=F.CSI_HEADER))
        v = seen[key].feed(raw)[0][1]["values"]
    else:
        v = PeripheralDecoder().feed(raw)["values"][sid]
    if v != p["values"]:
        diff = {k: (v.get(k), p["values"].get(k)) for k in set(v) | set(p["values"]) if v.get(k) != p["values"].get(k)}
        print(sys.version.split()[0], sid, {k: (str(a)[:120], str(b)[:120]) for k, (a, b) in diff.items()})
        break
else:
    print(sys.version.split()[0], "all match")
