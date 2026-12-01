"""Overnight resource guard: samples load, memory, swap, disk every 60 s.

Writes experiments/overnight-20261201/resource-guard.jsonl. Pure stdlib.
Thresholds (logged, not enforced): loadavg1 > 12 on 8 cores, free disk < 6 GiB,
swap used > 4 GiB -> annotate level=WARN/CRIT so the ledger can react.
"""
import json
import os
import subprocess
import time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resource-guard.jsonl")


def swap_used_bytes():
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"]).decode()
        used = out.split("used =")[1].split("M")[0].strip()
        return float(used) * 1e6
    except Exception:
        return None


def mem_pressure():
    try:
        vm = subprocess.check_output(["vm_stat"]).decode()
        page = 16384
        vals = {}
        for line in vm.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                vals[k.strip()] = int(v.strip().rstrip(".").replace(",", "") or 0)
        free = vals.get("Pages free", 0) * page
        inactive = vals.get("Pages inactive", 0) * page
        wired = vals.get("Pages wired down", 0) * page
        return dict(free_gib=round(free / 2**30, 2), inactive_gib=round(inactive / 2**30, 2),
                    wired_gib=round(wired / 2**30, 2))
    except Exception:
        return {}


def main():
    while True:
        st = os.statvfs("/")
        free_gib = st.f_bavail * st.f_frsize / 2**30
        l1, l5, l15 = os.getloadavg()
        swap = swap_used_bytes()
        level = "ok"
        if free_gib < 6 or l1 > 16 or (swap or 0) > 6e9:
            level = "crit"
        elif free_gib < 10 or l1 > 12 or (swap or 0) > 4e9:
            level = "warn"
        rec = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   load1=round(l1, 2), load5=round(l5, 2), load15=round(l15, 2),
                   disk_free_gib=round(free_gib, 2), swap_gib=round((swap or 0) / 1e9, 2),
                   mem=mem_pressure(), level=level)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        time.sleep(60)


if __name__ == "__main__":
    main()
