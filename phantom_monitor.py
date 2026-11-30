"""Bounded autonomous collection monitor for PHANTOM live acquisitions.

Samples disk free space, acquisition directory growth, and the CPU/RSS of the
collector (phantom_pair.py) and Studio (phantom_app.py) processes, appending one
JSON line per sample to a monitor log. Two thresholds, both in bytes of free
disk space:

- WARN  (default 8 GiB): log a warning. Collection keeps running; the warning is
  the signal to plan rotation into a fresh acquisition directory.
- BUDGET (--max-dir-gib, optional): acquisition-size budget. When a watched
  directory reaches it, the collector is gracefully stopped (SIGTERM, collector
  only) before the emergency disk floor is anywhere near. This is the bounded
  overnight rotation mechanism: recording pauses by plan, not by emergency.
- STOP  (default 2 GiB): safety floor. A full system volume would corrupt the
  acquisition it was trying to protect, so the monitor sends SIGTERM to the
  collector process only (never Studio) and then exits. This is a documented
  last resort, not routine rotation.

The monitor never deletes, moves, or overwrites any recorded data.

Usage:
    python3 phantom_monitor.py --dir recordings/bedroom/acquisition-XXX \\
        --log experiments/collection-monitor/monitor-XXX.jsonl \\
        --interval 60 [--warn-gib 8] [--stop-gib 2] [--max-dir-gib 6] [--once]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

COLLECTOR_TOKEN = "phantom_pair.py"
STUDIO_TOKEN = "phantom_app.py"
PS_CMD = ("ps", "-axo", "pid=,pcpu=,rss=,command=")


def parse_ps(output):
    """Parse `ps -axo pid=,pcpu=,rss=,command=` output into process dicts."""
    procs = []
    for line in output.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            procs.append(dict(pid=int(parts[0]), cpu_pct=float(parts[1]),
                              rss_kb=int(parts[2]), command=parts[3]))
        except ValueError:
            continue
    return procs


def classify(procs):
    """Split process list into collector/studio matches (by command token)."""
    collectors = [p for p in procs if COLLECTOR_TOKEN in p["command"]]
    studios = [p for p in procs if STUDIO_TOKEN in p["command"]]
    return collectors, studios


def decide(free_bytes, warn_bytes, stop_bytes, already_stopped,
           dir_sizes=None, budget_bytes=None):
    """Threshold state machine: ok -> warn -> budget|stop (terminal, once)."""
    if already_stopped:
        return "stopped"
    if free_bytes < stop_bytes:
        return "stop"
    if budget_bytes and dir_sizes and max(dir_sizes, default=0) >= budget_bytes:
        return "budget"
    if free_bytes < warn_bytes:
        return "warn"
    return "ok"


def dir_size_bytes(path):
    """Total size of files under path; 0 on any error (missing dir, races)."""
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root)/name).stat().st_size
                except OSError:
                    continue
    except OSError:
        pass
    return total


def sample(directories, warn_bytes, stop_bytes, stopped, budget_bytes=None):
    usage = shutil.disk_usage("/")
    collectors, studios = classify(parse_ps(subprocess.run(
        PS_CMD, capture_output=True, text=True, check=True).stdout))
    sizes = {str(d): dir_size_bytes(d) for d in directories}
    rec = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               disk_free_bytes=usage.free,
               disk_free_gib=round(usage.free/2**30, 3),
               dirs=sizes,
               collectors=collectors, studios=studios)
    action = decide(usage.free, warn_bytes, stop_bytes, stopped,
                    dir_sizes=list(sizes.values()), budget_bytes=budget_bytes)
    rec["status"] = action
    if action == "warn":
        rec["message"] = (f"disk free {rec['disk_free_gib']} GiB below warn floor "
                          f"{warn_bytes/2**30:.1f} GiB; plan rotation to a new acquisition")
    if action == "budget":
        biggest = max(sizes.values(), default=0)/2**30
        rec["message"] = (f"acquisition reached budget ({biggest:.2f} GiB >= "
                          f"{budget_bytes/2**30:.1f} GiB); gracefully pausing the collector")
        rec["signaled"] = stop_collectors(collectors)
    if action == "stop":
        rec["message"] = (f"disk free {rec['disk_free_gib']} GiB below safety floor "
                          f"{stop_bytes/2**30:.1f} GiB; stopping collector to protect the volume")
        rec["signaled"] = stop_collectors(collectors)
    return rec, action


def stop_collectors(collectors):
    """SIGTERM the collector processes (never Studio). Returns signaled pids."""
    signaled = []
    for proc in collectors:
        try:
            os.kill(proc["pid"], signal.SIGTERM)
            signaled.append(proc["pid"])
        except OSError:
            continue
    return signaled


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", action="append", default=[], dest="dirs",
                    help="acquisition directory to measure (repeatable)")
    ap.add_argument("--log", required=True, help="JSONL monitor log path")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between samples")
    ap.add_argument("--warn-gib", type=float, default=8.0)
    ap.add_argument("--stop-gib", type=float, default=2.0)
    ap.add_argument("--max-dir-gib", type=float, default=None,
                    help="acquisition budget per watched dir; collector pauses at this size")
    ap.add_argument("--once", action="store_true", help="sample once and exit")
    args = ap.parse_args(argv)
    if args.stop_gib >= args.warn_gib:
        ap.error("--stop-gib must be below --warn-gib")
    warn_bytes, stop_bytes = int(args.warn_gib*2**30), int(args.stop_gib*2**30)
    budget_bytes = None if args.max_dir_gib is None else int(args.max_dir_gib*2**30)
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    stopped = False
    with log.open("a", buffering=1) as fh:
        while True:
            rec, action = sample(args.dirs, warn_bytes, stop_bytes, stopped, budget_bytes)
            fh.write(json.dumps(rec, separators=(",", ":"))+"\n")
            if action in ("stop", "budget"):
                stopped = True
            if args.once or action in ("stop", "budget"):
                print(json.dumps(rec))
                return 0 if action not in ("stop", "budget") else 3
            time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
