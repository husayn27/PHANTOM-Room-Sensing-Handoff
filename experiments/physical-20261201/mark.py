#!/usr/bin/env python3
"""Append a ground-truth marker to markers.jsonl (operator-controlled only).

Usage: python3 mark.py <exp-id> <start|end|note> [free-text note]
"""
import json
import sys
import time

OUT = "experiments/physical-20261201/markers.jsonl"

row = {
    "exp": sys.argv[1],
    "phase": sys.argv[2] if len(sys.argv) > 2 else "note",
    "note": " ".join(sys.argv[3:]) if len(sys.argv) > 3 else "",
    "t_wall": time.time(),
    "t_mono_ns": time.monotonic_ns(),
    "iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
with open(OUT, "a", buffering=1) as f:
    f.write(json.dumps(row) + "\n")
print(json.dumps(row))
