"""Exclusive-output offline faults, preservation, and hardware-data integrity audit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

from csi_dataset import load_packets, verify_raw
from phantom_adapters import canonical_csi
from phantom_fixture import metadata, packets
from phantom_fusion import Aligner, load_profile
from phantom_recording import Recorder, example_config, inspect_recording, sha, write_new


def main(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    phase = Path(__file__).parent
    config = example_config()
    profile = load_profile(phase/"software-fixture/room1-profile.json")
    faults = {}
    for case in ("nominal", "drop10", "drop50", "missing-radar", "disconnect", "duplicate", "malformed", "clock-reset"):
        meta = metadata("FAULT", "room1", case)
        recorder = Recorder(output/case, config, meta)
        aligner = Aligner(config, meta, profile)
        snapshots = []
        drop = lambda s, i: (case == "drop10" and i % 10 == 0 or
                             case == "drop50" and i % 2 == 0 or
                             case == "missing-radar" and s == "mmwave3")
        stream = sorted(packets(config, 120, 8, "WALKING", drop=drop), key=lambda p: p["host_ns"])
        cursor = 0
        disconnect_added = False
        latency = []
        for end in range(124, 129):
            while cursor < len(stream) and stream[cursor]["host_ns"] < end*1e9:
                p = stream[cursor]
                if recorder.ingest(p):
                    aligner.add(p)
                if case == "duplicate" and p["sensor"] == "csi1" and p["sequence"] == 10:
                    recorder.ingest(p)
                if case == "malformed" and p["sensor"] == "csi1" and p["sequence"] == 10:
                    recorder.ingest(dict(p, values=dict(spectrum=[float("nan")]*56, channel=11, rssi=-40)))
                if case == "clock-reset" and p["sensor"] == "csi1" and p["sequence"] == 10:
                    recorder.ingest(dict(p, sequence=0, host_ns=p["host_ns"]+1, device_us=0))
                cursor += 1
            if case == "disconnect" and end >= 125 and not disconnect_added:
                recorder.mark("mmwave1", "disconnected", 125_000_000_000)
                aligner.connection(dict(sensor="mmwave1", state="disconnected", host_ns=125_000_000_000))
                disconnect_added = True
            began = time.perf_counter()
            s = aligner.snapshot(end*1_000_000_000)
            latency.append((time.perf_counter()-began)*1000)
            snapshots.append(dict(end=end, valid=s["valid"], health=s["health"]))
        recorder.close()
        integrity = inspect_recording(recorder.folder)
        faults[case] = dict(decisions=snapshots, accepted=integrity["accepted"],
                           rejected=integrity["rejected"], gaps=integrity["gaps"],
                           alignment_median_ms=float(np.median(latency)), alignment_p95_ms=float(np.percentile(latency, 95)))
    write_new(output/"faults.json", faults)
    real = []
    for name in ("live-20261118-231101", "live-20261118-235845"):
        source = ROOT/"recordings"/name
        verified = verify_raw(source)
        decoded = load_packets(source)
        blocked = 0
        for point in decoded:
            try:
                canonical_csi(point, config, "csi1")
            except ValueError:
                blocked += 1
        verified.update(canonical_identity_guard_refusals=blocked,
                        reason="Historical packet receiver_id is absent; never substitute TX MAC or fabricate RX identity.")
        real.append(verified)
    write_new(output/"real-integrity.json", real)
    before = json.loads((phase/"outputs/protected-before.json").read_text())
    changed = [name for name, h in before.items() if not (ROOT/name).is_file() or sha(ROOT/name) != h]
    roots = ("datasets", "recordings", "backups", "firmware-experiments", "models", "esp-csi",
             "experiments/overnight-20261119", "experiments/phase2-20261119", "experiments/phase3-20261119")
    current = {str(p.relative_to(ROOT)) for name in roots for p in (ROOT/name).rglob("*")
               if p.is_file() and not {"__pycache__", ".git"} & set(p.parts)}
    backup = json.loads((phase/"host-backup/checksums.json").read_text())
    corrupt_backup = [n for n, h in backup.items() if sha(phase/"host-backup"/n) != h]
    modified_host = [n for n, h in backup.items() if sha(ROOT/n) != h]
    result = dict(protected=len(before), changed=changed, added=sorted(current-set(before)),
                  backups=len(backup), corrupt_backups=corrupt_backup, modified_host=modified_host,
                  root_source_hashes={p.name: sha(p) for p in ROOT.iterdir()
                                     if p.is_file() and p.suffix in (".py", ".html", ".cjs", ".md")})
    write_new(output/"preservation.json", result)
    if changed or current-set(before) or corrupt_backup:
        raise RuntimeError("Protected artifact mismatch")
    print(json.dumps(dict(protected=len(before), changed=len(changed), backups=len(backup),
                          fault_cases=len(faults), real_recordings=len(real))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
