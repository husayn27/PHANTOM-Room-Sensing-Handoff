"""CSI packet-rate study: raw two-board capture and per-stage reliability analysis.

record  - opens TX and RX consoles read-only (optionally pulses TX EN so the
          firmware sweep starts while recording), stores raw bytes plus a
          host-receipt chunk index, and samples recorder CPU/RSS.
analyze - splits the capture into sweep stages using the transmitter's
          PHANTOM_CSI_RATE_V1 markers and reports loss, jitter, excess latency,
          serial load and the effect on the other streams.

Data is unlabeled; nothing here is used for training.
"""
import argparse
import json
import re
import statistics
import threading
import time
from pathlib import Path

from csi_packet import compact_row

RELIABILITY = dict(max_loss_fraction=0.01, max_firmware_drops=0, max_malformed_lines=0,
                   other_stream_hz_tolerance=0.02, max_excess_latency_p99_ms=100.0)
STAGE_GUARD_S = 2.0
FAULT = re.compile(rb"task_wdt|Guru Meditation|abort\(\)|rst:0x|Backtrace:|Brownout")


def record(out, tx_port, rx_port, rx_baud, duration_s, reset_tx=False):
    import psutil
    import serial
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    done = threading.Event()
    errors = []

    def reader(name, port_name, baud, opened):
        port = serial.Serial(port=None, baudrate=baud, timeout=.05, exclusive=True,
                             rtscts=False, dsrdtr=False, xonxoff=False)
        port.dtr = False
        port.rts = False
        port.port = port_name
        try:
            port.open()
            opened[name] = port
            with open(out/f"{name}.bin", "wb") as raw, open(out/f"{name}.chunks.jsonl", "w") as index:
                offset, flushed = 0, time.monotonic()
                while not done.is_set():
                    chunk = port.read(max(port.in_waiting, 1))
                    if chunk:
                        now = time.monotonic_ns()
                        raw.write(chunk)
                        index.write(f"[{now},{offset},{len(chunk)}]\n")
                        offset += len(chunk)
                    if time.monotonic() - flushed > 1:
                        raw.flush()
                        index.flush()
                        flushed = time.monotonic()
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            done.set()
        finally:
            port.close()

    opened = {}
    threads = [threading.Thread(target=reader, args=("tx", tx_port, 115200, opened), daemon=True),
               threading.Thread(target=reader, args=("rx", rx_port, rx_baud, opened), daemon=True)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 5
    while len(opened) < 2 and not done.is_set() and time.monotonic() < deadline:
        time.sleep(.05)
    if len(opened) < 2:
        done.set()
        raise OSError(f"Could not open both ports: {errors}")
    meta = dict(schema="phantom-csi-rate-study-capture-v1", unlabeled=True, tx_port=tx_port,
                rx_port=rx_port, rx_baud=rx_baud, tx_baud=115200, duration_s=duration_s,
                start_monotonic_ns=time.monotonic_ns(), start_wall=time.time(), reset_tx=reset_tx)
    if reset_tx:
        # Classic ESP32 auto-reset wiring: RTS drives EN (inverted), DTR drives GPIO0.
        port = opened["tx"]
        port.dtr = False
        port.rts = True
        time.sleep(.1)
        port.rts = False
        meta["tx_reset_monotonic_ns"] = time.monotonic_ns()
    (out/"capture.json").write_text(json.dumps(meta, indent=2))
    proc = psutil.Process()
    proc.cpu_percent(None)
    with open(out/"resources.jsonl", "w") as res:
        end = time.monotonic() + duration_s
        while time.monotonic() < end and not done.is_set():
            time.sleep(1)
            res.write(json.dumps(dict(host_ns=time.monotonic_ns(), cpu_pct=proc.cpu_percent(None),
                                      rss_bytes=proc.memory_info().rss)) + "\n")
            res.flush()
    done.set()
    for t in threads:
        t.join(2)
    if errors:
        raise OSError("; ".join(errors))


def timed_lines(path):
    """Yield (host_ns, line_bytes) using the receipt time of the chunk that completed each line."""
    raw = (path.with_suffix(".bin")).read_bytes()
    pending = bytearray()
    with open(path.with_suffix(".chunks.jsonl")) as index:
        for row in index:
            host_ns, offset, length = json.loads(row)
            pending.extend(raw[offset:offset+length])
            while True:
                i = pending.find(b"\n")
                if i < 0:
                    break
                yield host_ns, bytes(pending[:i]).rstrip(b"\r")
                del pending[:i+1]


def parse_csi(line):
    if line.startswith(b"CSI_B64,"):
        return parse_csi_b64(line)
    parts = line.split(b",", 24)
    if len(parts) != 25:
        raise ValueError("column count")
    data = parts[24]
    if not (data.startswith(b'"[') and data.endswith(b']"')):
        raise ValueError("data framing")
    values = data[2:-2].split(b",")
    n = int(parts[22])
    if len(values) != n:
        raise ValueError("value count")
    for v in values:
        int(v)
    ts = int(parts[18])
    return dict(seq=int(parts[1]), rssi=int(parts[3]), device_us=ts + 2**32 if ts < 0 else ts,
                channel=int(parts[16]), length=n)


def parse_csi_b64(line):
    """Compact firmware variant: same CSI bytes, base64 payload, CRC32 over metadata+bytes."""
    try:
        row = compact_row(line.decode("ascii"))
    except UnicodeError as exc:
        raise ValueError("non-ascii") from exc
    values = json.loads(row["data"])
    return dict(seq=int(row["id"]), rssi=int(row["rssi"]), device_us=int(row["local_timestamp"]),
                channel=int(row["channel"]), length=len(values), values=values)


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    k = (len(s)-1)*q
    lo = int(k)
    hi = min(lo+1, len(s)-1)
    return s[lo] + (s[hi]-s[lo])*(k-lo)


def analyze(capture):
    capture = Path(capture)
    meta = json.loads((capture/"capture.json").read_text())
    markers, tx_radar = [], []
    for host_ns, line in timed_lines(capture/"tx"):
        if line.startswith(b"PHANTOM_CSI_RATE_V1,"):
            f = line.split(b",")
            markers.append(dict(host_ns=host_ns, rate_hz=int(f[1]), device_us=int(f[2]),
                                count=int(f[3]) if len(f) > 3 else None,
                                send_errors=int(f[4]) if len(f) > 4 else None))
        elif line.startswith(b"PHANTOM_UART_V1,"):
            tx_radar.append(host_ns)
    reset_ns = meta.get("tx_reset_monotonic_ns", 0)
    markers = [m for m in markers if m["host_ns"] >= reset_ns]
    if not markers or markers[0]["count"] != 0:
        raise ValueError("Capture must contain the sweep start marker (count 0)")

    csi, rx_radar, aux, drops, malformed, other, faults = [], [], [], [], [], [], []
    rx_bytes = []
    for host_ns, line in timed_lines(capture/"rx"):
        rx_bytes.append((host_ns, len(line)+2))
        if host_ns < markers[0]["host_ns"]:
            continue
        if line.startswith((b"CSI_DATA,", b"CSI_B64,")):
            try:
                p = parse_csi(line)
                p["host_ns"] = host_ns
                csi.append(p)
            except ValueError as exc:
                bad = dict(host_ns=host_ns, reason=str(exc), head=line[:60].decode(errors="replace"))
                try:
                    bad["seq"] = int(line.split(b",", 2)[1])
                except ValueError:
                    pass
                malformed.append(bad)
        elif line.startswith(b"PHANTOM_UART_V1,"):
            rx_radar.append(host_ns)
        elif line.startswith(b"PHANTOM_AUX_V1,"):
            aux.append(host_ns)
        elif line.startswith(b"PHANTOM_CSI_DROP,"):
            m = re.match(rb"PHANTOM_CSI_DROP,(\d+)", line)
            drops.append((host_ns, int(m.group(1))))
            if FAULT.search(line):
                faults.append(dict(host_ns=host_ns, line=line[:160].decode(errors="replace")))
        elif FAULT.search(line):
            faults.append(dict(host_ns=host_ns, line=line[:160].decode(errors="replace")))
        elif b"PHANTOM_" in line or b"CSI_DATA" in line:
            malformed.append(dict(host_ns=host_ns, reason="interleaved line", head=line[:60].decode(errors="replace")))
        else:
            other.append(host_ns)

    # The TX reset restarts the sequence; keep only packets of this sweep (monotone run from 0).
    start = next((i for i, p in enumerate(csi) if p["seq"] < 1000), None)
    csi = csi[start:] if start is not None else []
    # Excess latency: host receipt minus device time, relative to a lower envelope fitted
    # over 30 s windows (absorbs clock offset and crystal drift; not absolute latency).
    # Windows with firmware drops/faults are excluded from the fit: a queue that never drains
    # raises the window minimum and would tilt the drift line for every other stage.
    win_ns = 30_000_000_000
    key_of = lambda h: (h-markers[0]["host_ns"])//win_ns
    drop_counts = sorted(drops)
    loaded = {key_of(h) for h, _ in drop_counts} | {key_of(x["host_ns"]) for x in faults}
    windows = {}
    for p in csi:
        key = key_of(p["host_ns"])
        d = p["host_ns"]/1e3 - p["device_us"]
        windows[key] = min(windows.get(key, d), d)
    clean = [k for k in sorted(windows) if k not in loaded] or sorted(windows)
    xs = [(k*30+15) for k in clean]
    ys = [windows[k] for k in clean]
    if len(xs) > 1:
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs)
    else:
        mx, my, slope = (xs[0] if xs else 0), (ys[0] if ys else 0), 0.0
    for p in csi:
        t = (p["host_ns"]-markers[0]["host_ns"])/1e9
        p["excess_ms"] = (p["host_ns"]/1e3 - p["device_us"] - (my + slope*(t-mx)))/1e3
    floor = min((p["excess_ms"] for p in csi), default=0.0)
    for p in csi:
        p["excess_ms"] -= floor

    res = [json.loads(r) for r in open(capture/"resources.jsonl")] if (capture/"resources.jsonl").exists() else []
    end_ns = max([p["host_ns"] for p in csi] + [h for h, _ in rx_bytes])
    stages = []
    for i, m in enumerate(markers):
        t0 = m["host_ns"]
        t1 = markers[i+1]["host_ns"] if i+1 < len(markers) else end_ns
        c0 = m["count"]
        c1 = markers[i+1]["count"] if i+1 < len(markers) else None
        dur = (t1-t0)/1e9
        g0 = t0 + int(STAGE_GUARD_S*1e9)
        pk = [p for p in csi if p["seq"] >= c0 and (c1 is None or p["seq"] < c1)]
        if c1 is None:
            c1 = (max(p["seq"] for p in pk)+1) if pk else c0
        seqs = sorted({p["seq"] for p in pk})
        expected = c1 - c0
        corrupted_only = {x["seq"] for x in malformed if "seq" in x and c0 <= x["seq"] < c1} - set(seqs)
        gaps = [b-a-1 for a, b in zip(seqs, seqs[1:]) if b-a > 1]
        timed = sorted((p for p in pk if p["host_ns"] >= g0), key=lambda p: p["seq"])
        nominal_us = 1e6/m["rate_hz"]
        dev_dt = [(b["device_us"]-a["device_us"])/(b["seq"]-a["seq"])
                  for a, b in zip(timed, timed[1:]) if b["seq"]-a["seq"] == 1]
        host_dt = [(b["host_ns"]-a["host_ns"])/1e6 for a, b in zip(timed, timed[1:]) if b["seq"]-a["seq"] == 1]
        dev_span = (timed[-1]["device_us"]-timed[0]["device_us"])/1e6 if len(timed) > 1 else None
        drop_before = max([n for h, n in drops if h < t0], default=0)
        drop_after = max([n for h, n in drops if h < t1], default=drop_before)
        sent_err = (markers[i+1]["send_errors"]-m["send_errors"]) if i+1 < len(markers) and m["send_errors"] is not None else None
        window = lambda ts: sum(1 for t in ts if g0 <= t < t1)/max(1e-9, (t1-g0)/1e9)
        stage_bytes = sum(n for h, n in rx_bytes if t0 <= h < t1)
        r = [x for x in res if t0 <= x["host_ns"] < t1]
        excess = [p["excess_ms"] for p in timed]
        stages.append(dict(
            stage=i, nominal_hz=m["rate_hz"], duration_s=round(dur, 2),
            sequence_range=[c0, c1], expected_packets=expected, received_packets=len(seqs),
            duplicate_packets=len(pk)-len(seqs),
            loss_fraction=(1-len(seqs)/expected) if expected else None,
            serial_corruption_fraction=len(corrupted_only)/expected if expected else None,
            radio_loss_fraction=(1-(len(seqs)+len(corrupted_only))/expected) if expected else None,
            gap_events=len(gaps), max_gap_packets=max(gaps, default=0),
            firmware_queue_drops=drop_after-drop_before, tx_send_errors=sent_err,
            device_rate_hz=((len(timed)-1)/dev_span) if dev_span else None,
            host_rate_hz=len(pk)/dur if dur else None,
            device_interval_jitter_ms=dict(
                std=statistics.pstdev(dev_dt)/1e3 if len(dev_dt) > 1 else None,
                p99_abs_error=percentile([abs(d-nominal_us)/1e3 for d in dev_dt], .99)),
            host_interval_ms=dict(std=statistics.pstdev(host_dt) if len(host_dt) > 1 else None,
                                  p99=percentile(host_dt, .99), max=max(host_dt, default=None)),
            excess_latency_ms=dict(p50=percentile(excess, .5), p95=percentile(excess, .95),
                                   p99=percentile(excess, .99), max=max(excess, default=None)),
            rssi_dbm_median=statistics.median([p["rssi"] for p in pk]) if pk else None,
            rx_serial_bytes_per_s=stage_bytes/dur if dur else None,
            rx_serial_utilization=(stage_bytes*10/dur)/meta["rx_baud"] if dur else None,
            radar1_hz=window(tx_radar), radar2_hz=window(rx_radar), aux_hz=window(aux),
            malformed_lines=sum(1 for x in malformed if t0 <= x["host_ns"] < t1),
            non_protocol_lines=sum(1 for h in other if t0 <= h < t1),
            firmware_faults=[x["line"] for x in faults if t0 <= x["host_ns"] < t1][:5],
            rx_silent_s=max(0.0, (t1 - max([h for h, _ in rx_bytes if t0 <= h < t1], default=t0))/1e9),
            recorder_cpu_pct_mean=statistics.fmean([x["cpu_pct"] for x in r]) if r else None,
            recorder_rss_mb_max=max(x["rss_bytes"] for x in r)/2**20 if r else None))
    for s in stages:
        reasons = []
        if s["loss_fraction"] is None or s["loss_fraction"] > RELIABILITY["max_loss_fraction"]:
            reasons.append("loss")
        if s["firmware_queue_drops"] > RELIABILITY["max_firmware_drops"]:
            reasons.append("firmware queue drops")
        if s["malformed_lines"] > RELIABILITY["max_malformed_lines"]:
            reasons.append("malformed lines")
        if s["firmware_faults"]:
            reasons.append("firmware fault")
        if s["rx_silent_s"] > 2:
            reasons.append("receiver silent")
        for k in ("radar1_hz", "radar2_hz", "aux_hz"):
            if abs(s[k]-10)/10 > RELIABILITY["other_stream_hz_tolerance"]:
                reasons.append(f"{k} degraded")
        p99 = s["excess_latency_ms"]["p99"]
        if p99 is None or p99 > RELIABILITY["max_excess_latency_p99_ms"]:
            reasons.append("latency")
        s["reliable"] = not reasons
        s["failed_criteria"] = reasons
    reliable = [s["nominal_hz"] for s in stages if s["reliable"]]
    return dict(schema="phantom-csi-rate-study-v1", unlabeled=True, capture=str(capture),
                rx_baud=meta["rx_baud"], criteria=RELIABILITY, stage_guard_s=STAGE_GUARD_S,
                latency_basis="Host receipt minus RX radio timestamp above a fitted lower envelope; "
                              "queueing+USB delay beyond the fastest observed path, not absolute latency",
                stages=stages, highest_reliable_hz=max(reliable, default=None),
                malformed_examples=malformed[:10], non_protocol_lines=len(other))


def journal(path):
    with open(path) as f:
        for row in f:
            e = json.loads(row)
            yield e["kind"], e["payload"]


def analyze_collector(acquisition, nominal_hz, segment_s=300, resources=None, rx_baud=115200):
    """Sustained-run reliability from a phantom_pair acquisition (the production collector path).

    Uses the collector's own decoded CSI events, rejects and faults, and maps firmware fault/drop
    lines found in the raw RX serial log back to host time through the raw_receipt index.
    """
    acquisition = Path(acquisition)
    rx = acquisition/"radar2"
    csi, radar2, aux, rejects, faults, receipts = [], [], [], [], [], []
    for kind, p in journal(rx/"events.jsonl"):
        if kind == "csi_packet":
            csi.append(dict(seq=p["sequence"], device_us=p["device_us"], host_ns=p["host_ns"], epoch=p["epoch"]))
        elif kind == "packet":
            radar2.append(p["host_ns"])
        elif kind == "peripheral_packet":
            aux.append(p["host_ns"])
        elif kind == "reject":
            rejects.append(p["host_ns"])
        elif kind == "fault":
            faults.append(dict(host_ns=p["host_ns"], line=p["reason"]))
        elif kind == "raw_receipt":
            receipts.append((p["offset"], p["host_ns"], p["length"]))
    radar1 = [p["host_ns"] for kind, p in journal(acquisition/"radar1"/"events.jsonl") if kind == "packet"]
    raw = (rx/"serial.bin").read_bytes()
    offsets = [r[0] for r in receipts]
    import bisect
    when = lambda pos: receipts[max(0, bisect.bisect_right(offsets, pos)-1)][1]
    drops = [(when(m.start()), int(m.group(1))) for m in re.finditer(rb"PHANTOM_CSI_DROP,(\d+)", raw)]
    faults += [dict(host_ns=when(m.start()), line=raw[m.start():m.start()+120].decode(errors="replace"))
               for m in FAULT.finditer(raw)]
    if not csi:
        raise ValueError("No CSI packets in acquisition")
    t_start, t_end = csi[0]["host_ns"], csi[-1]["host_ns"]
    windows, loaded = {}, {(h-t_start)//30_000_000_000 for h, _ in drops} | {
        (x["host_ns"]-t_start)//30_000_000_000 for x in faults}
    for p in csi:
        k = (p["host_ns"]-t_start)//30_000_000_000
        d = p["host_ns"]/1e3 - p["device_us"]
        windows[k] = min(windows.get(k, d), d)
    clean = [k for k in sorted(windows) if k not in loaded] or sorted(windows)
    xs, ys = [k*30+15 for k in clean], [windows[k] for k in clean]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    den = sum((x-mx)**2 for x in xs)
    slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/den if den else 0.0
    for p in csi:
        t = (p["host_ns"]-t_start)/1e9
        p["excess_ms"] = (p["host_ns"]/1e3 - p["device_us"] - (my + slope*(t-mx)))/1e3
    floor = min(p["excess_ms"] for p in csi)
    res = [json.loads(r) for r in open(resources)] if resources and Path(resources).exists() else []
    segments = []
    seg_ns = int(segment_s*1e9)
    t = t_start
    while t < t_end:
        t1 = min(t+seg_ns, t_end+1)
        dur = (t1-t)/1e9
        pk = [p for p in csi if t <= p["host_ns"] < t1]
        rate = lambda ts: sum(1 for h in ts if t <= h < t1)/dur
        seqs = sorted({(p["epoch"], p["seq"]) for p in pk})
        expected = sum(max(s for e, s in seqs if e == ep)-min(s for e, s in seqs if e == ep)+1
                       for ep in {e for e, _ in seqs}) if seqs else 0
        dt = [(b["device_us"]-a["device_us"])/1e3 for a, b in zip(pk, pk[1:])
              if b["seq"]-a["seq"] == 1 and b["epoch"] == a["epoch"]]
        excess = [p["excess_ms"]-floor for p in pk]
        r = [x for x in res if t <= x["host_ns"] < t1]
        proc = lambda name, key: [x[name][key] for x in r if x.get(name)]
        segments.append(dict(
            start_s=round((t-t_start)/1e9, 1), duration_s=round(dur, 1), received=len(seqs),
            expected=expected, loss_fraction=1-len(seqs)/expected if expected else None,
            rejected_lines=sum(1 for h in rejects if t <= h < t1),
            firmware_queue_drops=max([n for h, n in drops if h < t1], default=0)-max([n for h, n in drops if h < t], default=0),
            firmware_faults=[x["line"] for x in faults if t <= x["host_ns"] < t1][:5],
            csi_hz=len(pk)/dur, device_interval_ms_std=statistics.pstdev(dt) if len(dt) > 1 else None,
            excess_latency_ms=dict(p50=percentile(excess, .5), p99=percentile(excess, .99), max=max(excess, default=None)),
            radar1_hz=rate(radar1), radar2_hz=rate(radar2), aux_hz=rate(aux),
            rx_serial_utilization=sum(n for o, h, n in receipts if t <= h < t1)*10/dur/rx_baud,
            collector_cpu_pct=statistics.fmean(proc("collector", "cpu_pct")) if proc("collector", "cpu_pct") else None,
            collector_rss_mb=max(proc("collector", "rss_bytes"))/2**20 if proc("collector", "rss_bytes") else None,
            studio_cpu_pct=statistics.fmean(proc("studio", "cpu_pct")) if proc("studio", "cpu_pct") else None,
            studio_rss_mb=max(proc("studio", "rss_bytes"))/2**20 if proc("studio", "rss_bytes") else None))
        t = t1
    for s in segments:
        reasons = []
        if s["loss_fraction"] is None or s["loss_fraction"] > RELIABILITY["max_loss_fraction"]:
            reasons.append("loss")
        if s["firmware_queue_drops"] or s["firmware_faults"]:
            reasons.append("firmware")
        if s["rejected_lines"]:
            reasons.append("rejected lines")
        if abs(s["csi_hz"]-nominal_hz)/nominal_hz > .02:
            reasons.append("csi rate")
        for k in ("radar1_hz", "radar2_hz", "aux_hz"):
            if abs(s[k]-10)/10 > RELIABILITY["other_stream_hz_tolerance"]:
                reasons.append(f"{k} degraded")
        if (s["excess_latency_ms"]["p99"] or 1e9) > RELIABILITY["max_excess_latency_p99_ms"]:
            reasons.append("latency")
        s["failed_criteria"] = reasons
    total_expected = sum(s["expected"] for s in segments)
    return dict(schema="phantom-csi-sustained-v1", unlabeled=True, acquisition=str(acquisition),
                nominal_hz=nominal_hz, criteria=RELIABILITY, duration_s=(t_end-t_start)/1e9,
                total_received=sum(s["received"] for s in segments), total_expected=total_expected,
                epochs=sorted({p["epoch"] for p in csi}), collector_faults=[x["line"] for x in faults][:20],
                segments=segments, reliable=all(not s["failed_criteria"] for s in segments))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("record")
    r.add_argument("out", type=Path)
    r.add_argument("--tx-port", required=True)
    r.add_argument("--rx-port", required=True)
    r.add_argument("--rx-baud", type=int, required=True)
    r.add_argument("--duration-s", type=float, required=True)
    r.add_argument("--reset-tx", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("capture", type=Path)
    a.add_argument("--out", type=Path)
    s = sub.add_parser("sustained")
    s.add_argument("acquisition", type=Path)
    s.add_argument("--nominal-hz", type=float, required=True)
    s.add_argument("--segment-s", type=float, default=300)
    s.add_argument("--resources", type=Path)
    s.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.command == "record":
        record(args.out, args.tx_port, args.rx_port, args.rx_baud, args.duration_s, args.reset_tx)
    else:
        result = (analyze(args.capture) if args.command == "analyze" else
                  analyze_collector(args.acquisition, args.nominal_hz, args.segment_s, args.resources))
        text = json.dumps(result, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text)
        print(text)


if __name__ == "__main__":
    main()
