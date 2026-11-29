"""Test harness only: copies a 120 s window of recorded raw serial bytes (around B02-06) out of acquisition-01."""
import json
from pathlib import Path
acq = Path("experiments/phase7-recovery-20261128/acquisition-01")
start, end = 1118781757962291, 1118811757962291
w0, w1 = start-25_000_000_000, end+65_000_000_000
rows = []
for b in ("radar1", "radar2"):
    with (acq/b/"serial.bin").open("rb") as raw, (acq/b/"events.jsonl").open("rb") as f:
        for line in f:
            if b'"raw_receipt"' not in line:
                continue
            p = json.loads(line)["payload"]
            if w0 <= p["host_ns"] < w1:
                raw.seek(p["offset"])
                rows.append((p["host_ns"]-w0, b, raw.read(p["length"]).hex()))
rows.sort()
with open("/tmp/pi5-validate/emul/chunks.jsonl", "w") as out:
    out.write(json.dumps(dict(window_start_ns=w0, trial_start_s=(start-w0)/1e9, trial_end_s=(end-w0)/1e9,
                              source="acquisition-01 raw serial bytes, original receipt timing")) + "\n")
    for t, b, h in rows:
        out.write(json.dumps([t, b, h]) + "\n")
