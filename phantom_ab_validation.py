"""Phase 5 A/B acceptance harness: USB-serial control vs wireless UDP experiment.

Reads sealed events.jsonl journals (radar1/radar2 node dirs under an acquisition
root), computes per-stream integrity metrics, and applies the acceptance table from
docs/PHANTOM_CSI_INTEGRITY.md section 4:

| Metric                        | Wireless acceptance                          |
| CSI observed rate             | >= 19.5/s sustained                          |
| CSI sequence-gap fraction     | <= 1.5x control arm same-window              |
| Compact-record CRC failures   | 0 (any failure is a stop condition)          |
| Phase coherence (1 s)         | >= 0.995                                     |
| Radar packet rate (each node) | >= 9.8/s                                     |
| Aux packet rate               | >= 9.8/s                                     |
| Firmware queue drops          | 0 tolerated (fatal)                          |
| Telemetry latency p50/p95     | report; p95 <= 100 ms (when receipts exist)  |

Stdlib + numpy only. Read-only against recordings.

CLI:
    python3 phantom_ab_validation.py <control_dir> <experiment_dir>
    python3 phantom_ab_validation.py --selftest
"""
import json
import os
import sys
import tempfile

import numpy as np

import csi_metrics  # noqa: F401  (ensures csi_packet import path parity with collectors)
import csi_packet
from phantom_csi20 import iq_from_line, sanitize_phase_iq

# Acceptance thresholds (docs/PHANTOM_CSI_INTEGRITY.md section 4 — do not drift).
THRESH_CSI_RATE_HZ = 19.5
THRESH_GAP_RATIO = 1.5
THRESH_CRC_FAILURES = 0
THRESH_PHASE_COHERENCE = 0.995
THRESH_RADAR_RATE_HZ = 9.8
THRESH_AUX_RATE_HZ = 9.8
THRESH_DROPS = 0
THRESH_LATENCY_P95_MS = 100.0

PHASE_WINDOW_S = 60.0       # bounded trailing sample for I/Q phase coherence
DROP_KIND_MARKERS = ("drop",)  # event kinds containing these mark firmware queue drops


def _iter_events(events_path):
    with open(events_path, "rb") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield {"kind": "__journal_corrupt__", "payload": {}}


def _node_dirs(root):
    subs = [os.path.join(root, d) for d in sorted(os.listdir(root))]
    nodes = [d for d in subs if os.path.isdir(d) and os.path.exists(os.path.join(d, "events.jsonl"))]
    if not nodes and os.path.exists(os.path.join(root, "events.jsonl")):
        nodes = [root]
    return nodes


def _rate_from(times_s):
    """Observed rate from a monotonic timestamp series (seconds)."""
    if len(times_s) < 2:
        return None
    span = times_s[-1] - times_s[0]
    if span <= 0:
        return None
    return (len(times_s) - 1) / span


def _analyze_node(events_path):
    csi_seq, csi_dev_us, csi_host_ns = [], [], []
    csi_phase_rows = []          # bounded trailing sample: (time_s, raw_hex)
    crc_failures = 0
    journal_corrupt = 0
    radar_host_ns = []
    aux_host_ns = []
    drops = 0
    wireless_receipts = []       # (host_ns, payload_seq, device_us)

    for entry in _iter_events(events_path):
        kind = entry.get("kind")
        p = entry.get("payload") or {}
        if kind == "__journal_corrupt__":
            journal_corrupt += 1
        elif kind == "csi_packet":
            raw_hex = p.get("raw_hex")
            try:
                raw = bytes.fromhex(raw_hex) if raw_hex else b""
                csi_packet.decode(csi_packet.compact_row(raw.decode("utf-8")))
            except Exception:
                crc_failures += 1
            seq = p.get("sequence")
            dev = p.get("device_us")
            host = p.get("host_ns")
            if isinstance(seq, int):
                csi_seq.append(seq)
                csi_dev_us.append(dev if isinstance(dev, (int, float)) else None)
                csi_host_ns.append(host if isinstance(host, (int, float)) else None)
                t = (dev / 1e6) if isinstance(dev, (int, float)) else \
                    (host / 1e9 if isinstance(host, (int, float)) else None)
                if raw and t is not None:
                    csi_phase_rows.append((t, raw))
        elif kind == "packet":
            host = p.get("host_ns")
            if isinstance(host, (int, float)):
                radar_host_ns.append(host)
        elif kind == "peripheral_packet":
            host = p.get("host_ns")
            if isinstance(host, (int, float)):
                aux_host_ns.append(host)
        elif kind == "wireless_receipt":
            host = p.get("host_ns")
            dev = p.get("device_us")
            if isinstance(host, (int, float)) and isinstance(dev, (int, float)):
                wireless_receipts.append((host, p.get("payload_seq"), dev))
        elif kind and any(m in kind.lower() for m in DROP_KIND_MARKERS):
            drops += 1

    # CSI observed rate: device-clock deltas where available, else host receipt.
    csi_rate = None
    rate_basis = None
    dev = [d for d in csi_dev_us if d is not None]
    if len(csi_seq) >= 2 and len(dev) == len(csi_seq):
        t = np.asarray(dev, dtype=np.float64) / 1e6
        if np.all(np.diff(t) > 0):
            csi_rate = _rate_from(t)
            rate_basis = "device_us"
    if csi_rate is None:
        host = [h for h in csi_host_ns if h is not None]
        if len(host) >= 2:
            t = np.asarray(host, dtype=np.float64) / 1e9
            if np.all(np.diff(t) > 0):
                csi_rate = _rate_from(t)
                rate_basis = "host_ns"

    # CSI sequence-gap fraction: gap count / (gaps + packets).
    gap_fraction = None
    lost = 0
    if len(csi_seq) >= 2:
        seq = np.asarray(csi_seq, dtype=np.int64)
        lost = int(np.maximum(np.diff(seq) - 1, 0).sum())
        gap_fraction = lost / (lost + len(seq))

    # Phase coherence (1 s) on the trailing bounded sample where I/Q decodable.
    phase_coherence = None
    phase_packets = 0
    if csi_phase_rows:
        t0 = csi_phase_rows[-1][0] - PHASE_WINDOW_S
        rows = [r for r in csi_phase_rows if r[0] >= t0]
        iq_rows = []
        for _, raw in rows:
            try:
                iq_rows.append(iq_from_line(raw))
            except Exception:
                continue
        if len(iq_rows) >= 20:
            ph = sanitize_phase_iq(np.asarray(iq_rows, dtype=np.complex128))
            lag = max(1, int(round(csi_rate))) if csi_rate else 20
            if len(ph) > lag:
                steps = ph[lag:] - ph[:-lag]
                phase_coherence = float(np.abs(np.mean(np.exp(1j * steps))))
                phase_packets = len(iq_rows)

    return dict(
        csi_packets=len(csi_seq),
        csi_rate_hz=csi_rate,
        csi_rate_basis=rate_basis,
        csi_gap_fraction=gap_fraction,
        csi_lost_packets=lost,
        crc_failures=crc_failures,
        journal_corrupt_lines=journal_corrupt,
        phase_coherence_1s=phase_coherence,
        phase_sample_packets=phase_packets,
        radar_packets=len(radar_host_ns),
        radar_rate_hz=_rate_from(np.asarray(radar_host_ns, dtype=np.float64) / 1e9)
        if len(radar_host_ns) >= 2 else None,
        aux_packets=len(aux_host_ns),
        aux_rate_hz=_rate_from(np.asarray(aux_host_ns, dtype=np.float64) / 1e9)
        if len(aux_host_ns) >= 2 else None,
        firmware_drops=drops,
        wireless_receipts=wireless_receipts,
    )


def analyze_acquisition(root):
    """Per-stream metrics for one acquisition root (radar1/radar2 node dirs).

    Read-only: journals are never opened for writing.
    """
    nodes = {}
    for d in _node_dirs(root):
        name = os.path.basename(d.rstrip(os.sep)) or "node"
        nodes[name] = _analyze_node(os.path.join(d, "events.jsonl"))
    # Aggregate CSI streams (normally only the RX node carries CSI).
    csi_nodes = {k: v for k, v in nodes.items() if v["csi_packets"]}
    agg = dict(csi_packets=0, csi_rate_hz=None, csi_gap_fraction=None,
               csi_lost_packets=0, crc_failures=0, phase_coherence_1s=None,
               firmware_drops=0, journal_corrupt_lines=0)
    rates = []
    for v in csi_nodes.values():
        agg["csi_packets"] += v["csi_packets"]
        agg["csi_lost_packets"] += v["csi_lost_packets"]
        agg["crc_failures"] += v["crc_failures"]
        agg["journal_corrupt_lines"] += v["journal_corrupt_lines"]
        if v["csi_rate_hz"] is not None:
            rates.append(v["csi_rate_hz"])
        if v["phase_coherence_1s"] is not None:
            agg["phase_coherence_1s"] = v["phase_coherence_1s"]
    for v in nodes.values():
        agg["firmware_drops"] += v["firmware_drops"]
    if rates:
        agg["csi_rate_hz"] = float(np.mean(rates))
    if agg["csi_packets"]:
        agg["csi_gap_fraction"] = agg["csi_lost_packets"] / (
            agg["csi_lost_packets"] + agg["csi_packets"])
    return dict(root=os.path.abspath(root), nodes=nodes, csi=agg)


def _row(name, value, threshold, passed, evidence):
    return dict(metric=name, value=value, threshold=threshold,
                passed=bool(passed), evidence=evidence)


def compare(control, experiment):
    """Acceptance table (PHANTOM_CSI_INTEGRITY.md section 4) + overall verdict."""
    exp_c = experiment["csi"]
    ctl_c = control["csi"]
    rows = []

    v = exp_c["csi_rate_hz"]
    rows.append(_row("csi_observed_rate_hz", v, f">= {THRESH_CSI_RATE_HZ}",
                     v is not None and v >= THRESH_CSI_RATE_HZ,
                     f"experiment {v} vs control {ctl_c['csi_rate_hz']}"))

    v = exp_c["csi_gap_fraction"]
    ctl_gap = ctl_c["csi_gap_fraction"] or 0.0
    limit = THRESH_GAP_RATIO * ctl_gap
    rows.append(_row("csi_sequence_gap_fraction", v, f"<= {THRESH_GAP_RATIO}x control ({limit:.6g})",
                     v is not None and v <= limit,
                     f"experiment {v} vs control {ctl_c['csi_gap_fraction']}"))

    v = exp_c["crc_failures"]
    rows.append(_row("compact_record_crc_failures", v, "== 0",
                     v == THRESH_CRC_FAILURES,
                     "any parse/CRC failure is a stop condition"))

    v = exp_c["phase_coherence_1s"]
    rows.append(_row("phase_coherence_1s", v, f">= {THRESH_PHASE_COHERENCE}",
                     v is not None and v >= THRESH_PHASE_COHERENCE,
                     f"experiment {v} vs control {ctl_c['phase_coherence_1s']}"))

    radar_rates = {n: v["radar_rate_hz"] for n, v in experiment["nodes"].items()
                   if v["radar_packets"]}
    radar_min = min(radar_rates.values()) if radar_rates else None
    rows.append(_row("radar_packet_rate_hz_each_node", radar_rates, f">= {THRESH_RADAR_RATE_HZ}",
                     radar_min is not None and radar_min >= THRESH_RADAR_RATE_HZ,
                     f"min node rate {radar_min}; control "
                     f"{ {n: v['radar_rate_hz'] for n, v in control['nodes'].items() if v['radar_packets']} }"))

    aux_rates = {n: v["aux_rate_hz"] for n, v in experiment["nodes"].items()
                 if v["aux_packets"]}
    ctl_aux = {n: v["aux_rate_hz"] for n, v in control["nodes"].items() if v["aux_packets"]}
    if ctl_aux or aux_rates:
        aux_min = min(aux_rates.values()) if aux_rates else None
        rows.append(_row("aux_packet_rate_hz", aux_rates, f">= {THRESH_AUX_RATE_HZ}",
                         aux_min is not None and aux_min >= THRESH_AUX_RATE_HZ,
                         f"experiment {aux_rates} vs control {ctl_aux}"))

    v = exp_c["firmware_drops"]
    rows.append(_row("firmware_queue_drops", v, "== 0 (fatal)",
                     v == THRESH_DROPS,
                     "PHANTOM_CSI_DROP-style events are fatal, like today"))

    accepted = all(r["passed"] for r in rows)
    return dict(verdict="ACCEPT" if accepted else "REJECT", rows=rows,
                control_root=control["root"], experiment_root=experiment["root"])


def latency(experiment):
    """End-to-end latency p50/p95 (ms) from wireless_receipt events, or None.

    Uses a constant per-journal offset: median(host_ns - device_us), then
    latency = host_ns - (device_us + offset). Tolerant of the events not
    existing yet (serial control arm, pre-wireless journals).
    """
    host, dev = [], []
    for node in experiment["nodes"].values():
        for h, _seq, d in node["wireless_receipts"]:
            host.append(h)
            dev.append(d)
    if not host:
        return None
    host = np.asarray(host, dtype=np.float64)
    dev = np.asarray(dev, dtype=np.float64) * 1e3  # us -> ns
    offset = float(np.median(host - dev))
    lat_ms = (host - (dev + offset)) / 1e6
    return dict(samples=int(len(host)),
                offset_ms=offset / 1e6,
                p50_ms=float(np.percentile(lat_ms, 50)),
                p95_ms=float(np.percentile(lat_ms, 95)),
                max_ms=float(lat_ms.max()),
                p95_within_budget=bool(np.percentile(lat_ms, 95) <= THRESH_LATENCY_P95_MS))


def report(control_dir, experiment_dir):
    control = analyze_acquisition(control_dir)
    experiment = analyze_acquisition(experiment_dir)
    verdict = compare(control, experiment)
    lat = latency(experiment)
    if lat is None:
        lat = {"note": "no wireless_receipt events in experiment journal; "
                       "latency unavailable (expected pre-wireless)"}
    verdict["latency"] = lat
    return verdict


# --- selftest -----------------------------------------------------------------

def _synth_csi_line(seq, device_us, payload):
    """Valid CSI_B64 line, mirroring test_phantom_csi20.make_b64_line."""
    import base64
    import zlib
    b64 = base64.b64encode(bytes(v & 0xFF for v in payload)).decode()
    head = f"CSI_B64,{seq},-60,11,1,0,0,0,-97,11,0,{device_us},256,1,".encode()
    crc = zlib.crc32(base64.b64decode(b64), zlib.crc32(head))
    return (head + f"{crc:08x},{b64}\r\n".encode()).decode()


def _write_journal(node_dir, events):
    os.makedirs(node_dir, exist_ok=True)
    prev = "0" * 64
    with open(os.path.join(node_dir, "events.jsonl"), "w") as fh:
        for i, (kind, payload) in enumerate(events):
            fh.write(json.dumps(dict(index=i, kind=kind, payload=payload,
                                     previous=prev, sha256="0" * 64)) + "\n")


def _selftest():
    rng = np.random.default_rng(0)
    payload = [int(v) for v in rng.integers(-128, 128, 256)]
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ("control", "experiment"):
            events = []
            for s in range(200):  # 20 Hz CSI, 10 s
                dev = 10_000 + s * 50_000
                host = 1_000_000_000 + s * 50_000_000
                events.append(("csi_packet", dict(
                    device_us=dev, epoch=1, host_ns=host, sensor="csi1",
                    sequence=s + 1, raw_hex=_synth_csi_line(s + 1, dev, payload).encode().hex(),
                    values=dict(channel=11, rssi=-60, spectrum=[1.0] * 56))))
            for s in range(100):  # 10 Hz radar + aux
                host = 1_000_000_000 + s * 100_000_000
                events.append(("packet", dict(host_ns=host, host_frame_sequence=s,
                                              bridge_receipt_us=s * 100_000, raw_hex="f4f3",
                                              sensor="radar2", timing="host")))
                events.append(("peripheral_packet", dict(host_ns=host + 1000, sequence=s,
                                                         device_us=s * 100_000, raw_hex="5041",
                                                         timing="fw")))
            _write_journal(os.path.join(tmp, arm, "radar2"), events)
            _write_journal(os.path.join(tmp, arm, "radar1"), [
                ("packet", dict(host_ns=1_000_000_000 + s * 100_000_000,
                                host_frame_sequence=s, bridge_receipt_us=s * 100_000,
                                raw_hex="f4f3", sensor="radar1", timing="host"))
                for s in range(100)])
        a = analyze_acquisition(os.path.join(tmp, "control"))
        b = analyze_acquisition(os.path.join(tmp, "experiment"))
        assert abs(a["csi"]["csi_rate_hz"] - 20.0) < 0.05, a["csi"]
        assert a["csi"]["crc_failures"] == 0
        assert a["csi"]["csi_gap_fraction"] == 0.0
        v = compare(a, b)
        assert v["verdict"] == "ACCEPT", v
        assert latency(b) is None
    print("selftest OK")
    return 0


def main(argv):
    if "--selftest" in argv:
        return _selftest()
    if len(argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    print(json.dumps(report(argv[1], argv[2]), indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
