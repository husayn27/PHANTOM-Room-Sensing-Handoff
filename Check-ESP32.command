#!/bin/zsh
set -eu
cd "${0:A:h}"
exec .venv/bin/python - <<'PY'
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import re
import time
import serial
from csi_serial import open_no_reset
from csi_packet import compact_row, decode

def listen(path):
    counts = Counter()
    examples = {}
    events = []
    nbytes = 0
    try:
        with open_no_reset(serial.Serial, str(path), Event(), lambda _: None, attempts=1) as port:
            start = time.monotonic()
            end = start + 45
            pending = b""
            while time.monotonic() < end:
                block = port.read(4096)
                nbytes += len(block)
                *lines, pending = (pending + block).split(b"\n")
                pending = pending[-8192:]
                for raw in lines:
                    line = re.sub(r"\x1b\[[0-9;]*m", "", raw.strip().decode(errors="replace")).strip()
                    reason = re.search(r"rst:0x[0-9a-f]+\s*\([A-Z0-9_]+\)", line, re.I)
                    fault = re.search(r"brownout|guru meditation|panic|assert failed|watchdog|invalid header|checksum failed|PHANTOM_[A-Z_]*FAULT[A-Z_]*", line, re.I)
                    if reason or fault or line.startswith(("PHANTOM_NODE_HEALTH,", "PHANTOM_CSI_RATE_V1,")) or "ets Jul 29 2019" in line:
                        detail = (reason.group() if reason else fault.group() if fault else
                                  "ROM banner" if "ets Jul 29 2019" in line else line[:150])
                        if len(events) < 80:
                            events.append(f"{time.monotonic()-start:5.1f}s  {detail}")
                    if line.startswith("CSI_B64,"):
                        try:
                            decode(compact_row(line))
                            counts["valid CSI packets"] += 1
                        except ValueError:
                            counts["invalid CSI packets"] += 1
                    elif line.startswith("CSI_DATA,"):
                        counts["legacy CSI rows (unverified)"] += 1
                    elif line.startswith("PHANTOM_"):
                        tag = re.match(r"PHANTOM_[A-Z0-9_]*", line).group()
                        counts[tag] += 1
                        if "FAULT" in tag or "HEALTH" in tag:
                            examples[tag] = line[:180]
                    elif "MicroPython" in line:
                        counts["MicroPython banner"] += 1
                    else:
                        counts["other lines"] += 1
                        if line and len(examples) < 10:
                            text = re.sub(r"(?i)(pass(?:word)?|psk|token|secret|ssid)\s*[:=]\s*[^, ]+", r"\1=<hidden>", line[:180])
                            examples.setdefault(re.sub(r"\d+", "#", text), text)
    except OSError as exc:
        return f"{path}: {exc}"
    return f"{path}: {nbytes} bytes in 45 seconds; {dict(counts)}" + "\n" + "\n".join(events)

ports = sorted(Path("/dev").glob("cu.usbserial*"))
print("Listening at 115200 baud on", *ports, flush=True)
with ThreadPoolExecutor(max_workers=max(1,len(ports))) as pool:
    for result in pool.map(listen, ports):
        print(result)
PY
