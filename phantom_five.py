"""Five-stream real recording profile. Does not change the six-stream schema."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import statistics

from phantom_recording import ZERO, append_entry, encode, read_chain, sha, write_new
from phantom_ld2410 import decode_frame
from phantom_peripherals import PeripheralDecoder, float_sum
from phantom_hardware import CSIParser, CSI_HEADER

SCHEMA = "phantom-five-stream-v1"
RATES = dict(radar1=10., radar2=10., csi1=5., accelerometer1=10., light1=10.)
CLASSES = ("EMPTY", "STATIONARY", "WALKING", "TWO_PEOPLE")
COHORT = "phase6-rx-aux-v1"


def packets(board, entry):
    """Retain original sampling/receipt provenance; never timestamp a poll as data."""
    kind, p = entry["kind"], entry["payload"]
    common = dict(host_ns=p.get("host_ns"), epoch=p.get("epoch"),
                  source_board=board, source_index=entry["index"],
                  source_sha256=entry["sha256"], raw_hex=p.get("raw_hex"))
    if kind == "packet":
        return [dict(common, sensor=board, sequence=p["host_frame_sequence"],
                     device_us=p["bridge_receipt_us"], values=p["values"],
                     timing="radar bridge receipt, not radar measurement")]
    if kind == "csi_packet":
        return [dict(common, sensor="csi1", sequence=p["sequence"],
                     device_us=p["device_us"], values=p["values"],
                     timing="CSI local timestamp, unwrapped by existing parser")]
    if kind == "peripheral_packet":
        return [dict(common, sensor=sid, sequence=p["sequence"],
                     device_us=p["device_us"], values=p["values"][sid],
                     error=p["errors"][sid], timing=p["timing"])
                for sid in ("accelerometer1", "light1")]
    return []


def stream_quality(points, start, end, sid):
    valid = [p for p in points if start <= p["host_ns"] < end and p["values"] is not None]
    span = (end-start)/1e9
    coverage = min(1., len(valid)/(span*RATES[sid])) if span > 0 else 0.
    times = [p["host_ns"] for p in valid]
    gaps_s = [(b-a)/1e9 for a, b in zip([start]+times, times+[end])]
    seq_gaps = sum(max(0, b["sequence"]-a["sequence"]-1)
                   for a, b in zip(valid, valid[1:]) if a["epoch"] == b["epoch"])
    rate = (len(valid)-1)/((times[-1]-times[0])/1e9) if len(valid)>1 and times[-1]>times[0] else None
    drift = residual = None
    # Short (5s) fits confuse USB buffering slope with device clock drift.
    # Health buffers may supply a longer history; recordings use their own bounds.
    epoch = valid[-1]["epoch"] if valid else None
    clocks = [p for p in points if p["host_ns"] < end and p["values"] is not None
              and p["epoch"] == epoch and p.get("device_us") is not None]
    if len(clocks) >= 20 and clocks[-1]["device_us"]-clocks[0]["device_us"] >= 20e6:
        x = [(p["device_us"]-clocks[0]["device_us"])/1e6 for p in clocks]
        y = [(p["host_ns"]-clocks[0]["host_ns"])/1e9 for p in clocks]
        mx, my = statistics.mean(x), statistics.mean(y)
        denom = float_sum((v-mx)**2 for v in x)
        if denom:
            slope = float_sum((a-mx)*(b-my) for a,b in zip(x,y))/denom
            drift = (slope-1)*1e6
            residual = max(abs(b-my-slope*(a-mx)) for a,b in zip(x,y))
    reasons = []
    if coverage < .9: reasons.append("Less than 90% expected arrivals")
    if not valid or max(gaps_s) > .75: reasons.append("Missing data or gap over 750 ms")
    if len({p["epoch"] for p in valid}) > 1: reasons.append("Connection epoch changed")
    if any(b["host_ns"] < a["host_ns"] or b["sequence"] <= a["sequence"]
           for a,b in zip(valid,valid[1:])): reasons.append("Nonmonotonic sequence/time")
    if any(p["values"] is None for p in points if start <= p["host_ns"] < end):
        reasons.append("Sensor reported failure")
    if residual is not None and residual > .15: reasons.append("Clock-fit residual over 150 ms")
    if drift is not None and abs(drift) > 5000: reasons.append("Clock slope differs by over 5000 ppm")
    return dict(valid=not reasons, reasons=reasons, samples=len(valid), coverage=coverage,
                rate_hz=rate, max_gap_s=max(gaps_s) if gaps_s else span,
                sequence_gaps=seq_gaps, exact_radar_loss=None if sid.startswith("radar") else seq_gaps,
                device_host_drift_ppm=drift, clock_residual_s=residual)


def aligned(points, end_ns, tolerance_ns=250_000_000):
    """Causal 5Hz alignment. Latest observed sample only, no forward interpolation."""
    values, offsets = {}, {}
    for sid in RATES:
        candidates = [p for p in points[sid] if p["host_ns"] <= end_ns and p["values"] is not None]
        p = candidates[-1] if candidates else None
        age = end_ns-p["host_ns"] if p else None
        values[sid] = p["values"] if p and age <= tolerance_ns else None
        offsets[sid] = age/1e6 if age is not None else None
    return dict(host_grid_ns=end_ns, values=values, receipt_age_ms=offsets,
                valid=all(v is not None for v in values.values()),
                physical_sync_verified=False, tolerance_ms=tolerance_ns/1e6)


class FiveRecorder:
    def __init__(self, folder, metadata, source):
        self.root = Path(folder)
        self.root.mkdir(parents=True, exist_ok=False)
        write_new(self.root/"session.json", dict(schema=SCHEMA, mode="LIVE",
                  metadata=metadata, source=source, rates_hz=RATES, cohort=COHORT,
                  physical_sync_verified=False, label_basis="operator-confirmed protocol, not sensor-derived"))
        self.file = (self.root/"events.jsonl").open("x")
        self.raw = {b: (self.root/(b+".bin")).open("xb") for b in ("radar1","radar2")}
        self.index, self.previous = 0, ZERO
        self.points = {s: [] for s in RATES}
        self.faults = []
        self.closed = False
        self.event("start", dict(session_sha256=sha(self.root/"session.json")))

    def event(self, kind, payload):
        self.previous = append_entry(self.file, self.index, self.previous, kind, payload)
        self.index += 1

    def packet(self, p):
        self.points[p["sensor"]].append(p)
        self.event("packet", p)

    def raw_receipt(self, board, data, payload, source_hash):
        f = self.raw[board]
        offset = f.tell()
        f.write(data)
        f.flush()
        self.event("raw_receipt", dict(board=board, offset=offset, length=len(data),
                  host_ns=payload["host_ns"], source_offset=payload["offset"], source_sha256=source_hash))

    def fault(self, reason):
        self.faults.append(reason)
        self.event("quality_fault", dict(reason=reason))

    def close(self, start, end, aborted=None):
        if self.closed: raise ValueError("Recording already sealed")
        health = {s: stream_quality(ps,start,end,s) for s,ps in self.points.items()}
        ticks = list(range(start+2_000_000_000, end-2_000_000_000, 200_000_000))
        alignment_coverage = (sum(aligned(self.points,t)["valid"] for t in ticks)/len(ticks)) if ticks else 0.
        quality = dict(valid=not aborted and not self.faults and all(h["valid"] for h in health.values())
                      and alignment_coverage >= .75,
                      streams=health, alignment_coverage=alignment_coverage,
                      alignment="causal host receipt, 5Hz, <=250ms age",
                      physical_sync_verified=False, faults=self.faults, aborted=aborted)
        self.event("stop", dict(start_ns=start,end_ns=end,quality=quality))
        import os
        for f in self.raw.values():
            f.flush();os.fsync(f.fileno());f.close()
        self.file.close()
        self.closed = True
        write_new(self.root/"manifest.json", dict(schema=SCHEMA, start_ns=start,end_ns=end,
                  quality=quality, final_chain_sha256=self.previous,
                  files={n:sha(self.root/n) for n in ("session.json","events.jsonl","radar1.bin","radar2.bin")}))
        return quality


def inspect_trial(root):
    root = Path(root)
    doc = json.loads((root/"session.json").read_text())
    m = json.loads((root/"manifest.json").read_text())
    if doc["schema"] != SCHEMA or doc["mode"] != "LIVE" or m["schema"] != SCHEMA:
        raise ValueError("Not real five-stream data")
    if set(m["files"]) != {"session.json","events.jsonl","radar1.bin","radar2.bin"}:
        raise ValueError("Unexpected files")
    if any(sha(root/n)!=h for n,h in m["files"].items()): raise ValueError("Checksum mismatch")
    events = read_chain(root/"events.jsonl")
    if (not events or events[0]["kind"]!="start" or events[-1]["kind"]!="stop"
            or events[-1]["sha256"]!=m["final_chain_sha256"]
            or events[0]["payload"]["session_sha256"]!=sha(root/"session.json")):
        raise ValueError("Invalid recording boundaries")
    bounds = events[-1]["payload"]
    if any(bounds[k]!=m[k] for k in ("start_ns","end_ns","quality")):
        raise ValueError("Manifest/journal boundary mismatch")
    points = {s:[] for s in RATES}
    offsets = dict(radar1=0,radar2=0)
    decoders = {}
    for e in events:
        p = e["payload"]
        if e["kind"] == "raw_receipt":
            b=p["board"]
            if p["offset"]!=offsets[b] or p["length"]<=0: raise ValueError("Raw coverage mismatch")
            offsets[b]+=p["length"]
        if e["kind"] != "packet": continue
        sid=p["sensor"]
        if not m["start_ns"] <= p["host_ns"] < m["end_ns"]: raise ValueError("Packet outside capture")
        raw=bytes.fromhex(p["raw_hex"])
        if sid.startswith("radar"):
            v=decode_frame(raw)
        elif sid=="csi1":
            key=(sid,p["epoch"])
            if key not in decoders:
                decoders[key]=CSIParser(dict(identity=doc["source"]["receiver_mac"],
                    identity_method="operator-port-map",csi_header=CSI_HEADER))
            decoded=decoders[key].feed(raw)
            if len(decoded)!=1 or decoded[0][1]["sequence"]!=p["sequence"]: raise ValueError("CSI provenance")
            v=decoded[0][1]["values"]
        else:
            decoded=PeripheralDecoder().feed(raw)
            if not decoded or decoded["sequence"]!=p["sequence"]: raise ValueError("Aux provenance")
            v=decoded["values"][sid]
        if v!=p["values"]: raise ValueError("Decoded packet mismatch")
        points[sid].append(p)
    if any((root/(b+".bin")).stat().st_size!=v for b,v in offsets.items()):
        raise ValueError("Raw size mismatch")
    calculated={s:stream_quality(ps,m["start_ns"],m["end_ns"],s) for s,ps in points.items()}
    if calculated!=m["quality"]["streams"]: raise ValueError("Quality mismatch")
    review_path=root/"review.json"
    review=json.loads(review_path.read_text()) if review_path.exists() else None
    if review and review["manifest_sha256"]!=sha(root/"manifest.json"): raise ValueError("Review binding mismatch")
    return dict(document=doc,manifest=m,points=points,review=review,verified=True)
