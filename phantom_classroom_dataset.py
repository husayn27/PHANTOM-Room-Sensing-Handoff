"""Extract per-trial sensor windows from the classroom acquisition into a single
checksuumed dataset.npz (the analysis contract for Phases 3-11).

CSI: decodes csi_packet raw_hex -> compact_row (CRC-verified) -> 56 complex
subcarriers using the canonical CARRIERS byte mapping (csi_metrics.spectrum).
Radar: per-packet numeric vector [detection_m, moving_energy, stationary_energy,
moving_target, stationary_target, reported_presence].
Aux: [ax, ay, az (m/s^2), light_adc] from the multiplexed peripheral packets.

Only trials with verdict valid|questionable from the frozen dataset manifest
are extracted. Journals are read strictly read-only.
"""
import argparse
import base64
import binascii
import json
import math
import os
import time
import zlib

import numpy as np

from csi_metrics import CARRIERS

SCHEMA = "phantom-classroom-dataset-v1"
RADAR_DIMS = ("detection_m", "moving_energy", "stationary_energy",
              "moving_target", "stationary_target", "reported_presence")


def _decode_csi_z(raw_hex):
    """raw_hex -> (z complex64[56], rssi int, ok bool). CRC/length verified."""
    try:
        text = bytes.fromhex(raw_hex).decode("ascii")
        fields = text.strip().split(",")
        if fields[0] != "CSI_B64" or len(fields) != 16:
            return None, 0, False
        payload = base64.b64decode(fields[15], validate=True)
        if len(payload) != int(fields[12]):
            return None, 0, False
        head = text[:text.rindex(",", 0, text.rindex(",")) + 1].encode()
        if zlib.crc32(payload, zlib.crc32(head)) != int(fields[14], 16):
            return None, 0, False
        b = [v - 256 if v > 127 else v for v in payload]
        z = np.array([complex(b[2 * (64 + k % 64)], b[2 * (64 + k % 64) + 1])
                      for k in CARRIERS], dtype=np.complex64)
        return z, int(fields[2]), True
    except (ValueError, binascii.Error, IndexError):
        return None, 0, False


def _radar_vec(values):
    v = values or {}
    return [((v.get("detection_distance_cm") or 0) / 100.0),
            float(v.get("moving_energy") or 0), float(v.get("stationary_energy") or 0),
            float(bool(v.get("moving_target"))), float(bool(v.get("stationary_target"))),
            float(bool(v.get("reported_presence")))]


def build(acq, manifest_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    man = json.load(open(manifest_path))
    trials = [t for t in man["trials"] if t["status"] == "done"
              and t["verdict"] in ("valid", "questionable")]
    trials.sort(key=lambda t: t["start_mono_ns"])
    spans = [(t["start_mono_ns"], t["end_mono_ns"]) for t in trials]

    buckets = {t["trial_id"]: dict(csi_t=[], csi_z=[], csi_rssi=[], csi_seq=[],
                                   radar1_t=[], radar1_x=[], radar2_t=[], radar2_x=[],
                                   aux_t=[], aux_x=[]) for t in trials}
    crc_fail = 0
    ti = 0
    n_csi = 0

    def route(host_ns):
        nonlocal ti
        while ti < len(spans) and host_ns > spans[ti][1]:
            ti += 1
        if ti < len(spans) and spans[ti][0] <= host_ns <= spans[ti][1]:
            return trials[ti]["trial_id"]
        return None

    # ---- radar1 journal
    with open(os.path.join(acq, "radar1", "events.jsonl")) as fh:
        for line in fh:
            if '"packet"' not in line:
                continue
            e = json.loads(line)
            if e.get("kind") != "packet":
                continue
            p = e["payload"]
            tid = route(p["host_ns"])
            if tid:
                b = buckets[tid]
                b["radar1_t"].append(p["host_ns"])
                b["radar1_x"].append(_radar_vec(p.get("values")))

    # ---- radar2 journal (radar2 + csi1 + aux)
    ti = 0
    with open(os.path.join(acq, "radar2", "events.jsonl")) as fh:
        for line in fh:
            kind = None
            for k in ('"csi_packet"', '"packet"', '"peripheral_packet"'):
                if k in line:
                    kind = k.strip('"')
                    break
            if kind is None:
                continue
            e = json.loads(line)
            k = e.get("kind")
            if k not in ("csi_packet", "packet", "peripheral_packet"):
                continue
            p = e["payload"]
            tid = route(p["host_ns"])
            if not tid:
                continue
            b = buckets[tid]
            if k == "packet" and p.get("sensor") == "radar2":
                b["radar2_t"].append(p["host_ns"])
                b["radar2_x"].append(_radar_vec(p.get("values")))
            elif k == "csi_packet":
                z, rssi, ok = _decode_csi_z(p.get("raw_hex", ""))
                if not ok:
                    crc_fail += 1
                    continue
                n_csi += 1
                b["csi_t"].append(p["host_ns"])
                b["csi_z"].append(z)
                b["csi_rssi"].append(rssi)
                b["csi_seq"].append(p.get("sequence"))
            elif k == "peripheral_packet":
                v = p.get("values") or {}
                a = (v.get("accelerometer1") or {}).get("xyz_m_s2") or [0, 0, 0]
                l = (v.get("light1") or {}).get("adc_raw") or 0
                b["aux_t"].append(p["host_ns"])
                b["aux_x"].append([a[0], a[1], a[2], float(l)])

    arrays = {}
    for t in trials:
        tid = t["trial_id"]
        b = buckets[tid]
        arrays[f"{tid}__csi_t"] = np.array(b["csi_t"], dtype=np.int64)
        arrays[f"{tid}__csi_z"] = (np.stack(b["csi_z"]) if b["csi_z"]
                                   else np.zeros((0, 56), np.complex64))
        arrays[f"{tid}__csi_rssi"] = np.array(b["csi_rssi"], dtype=np.int16)
        arrays[f"{tid}__csi_seq"] = np.array(b["csi_seq"], dtype=np.int64)
        for s in ("radar1", "radar2"):
            arrays[f"{tid}__{s}_t"] = np.array(b[f"{s}_t"], dtype=np.int64)
            arrays[f"{tid}__{s}_x"] = np.array(b[f"{s}_x"], dtype=np.float32).reshape(-1, 6)
        arrays[f"{tid}__aux_t"] = np.array(b["aux_t"], dtype=np.int64)
        arrays[f"{tid}__aux_x"] = np.array(b["aux_x"], dtype=np.float32).reshape(-1, 4)

    meta = dict(schema=SCHEMA, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                acquisition=acq, manifest=manifest_path,
                trials=trials, radar_dims=list(RADAR_DIMS),
                csi_subcarriers=list(CARRIERS), crc_failures=crc_fail,
                csi_packets=n_csi)
    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), **arrays)
    with open(os.path.join(out_dir, "dataset-meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    counts = {tid: int(len(arrays[f"{tid}__csi_t"])) for tid in (t["trial_id"] for t in trials)}
    print(json.dumps(dict(csi_packets=n_csi, crc_failures=crc_fail,
                          trials=len(trials),
                          min_csi=min(counts.values()), max_csi=max(counts.values())), indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--acq", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    build(args.acq, args.manifest, args.out)
    print(f"dataset built in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
