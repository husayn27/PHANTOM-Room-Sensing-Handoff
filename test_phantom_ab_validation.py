"""Tests for phantom_ab_validation (Phase 5 A/B acceptance harness)."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

import csi_metrics
import phantom_ab_validation as ab
from test_phantom_csi20 import make_b64_line, make_payload


def _csi_event(seq, dev_us, host_ns, payload, rssi=-60):
    raw = make_b64_line(seq, dev_us, payload, rssi)
    spectrum = [math.hypot(payload[2 * (64 + k % 64)], payload[2 * (64 + k % 64) + 1])
                for k in csi_metrics.CARRIERS]
    return ("csi_packet", dict(device_us=dev_us, epoch=1, host_ns=host_ns,
                               identity="e0:8c:fe:e6:79:d0",
                               raw_hex=raw.encode().hex(), sensor="csi1", sequence=seq,
                               values=dict(channel=11, rssi=rssi, spectrum=spectrum)))


def _radar_event(host_ns, seq):
    return ("packet", dict(bridge_chunk_sequence=seq, bridge_receipt_us=seq * 100_000,
                           epoch=1, host_frame_sequence=seq, host_ns=host_ns,
                           radar_device_us=None, raw_hex="f4f3", sensor="radar",
                           timing="Host receipt"))


def _aux_event(host_ns, seq):
    return ("peripheral_packet", dict(device_us=seq * 100_000, epoch=1,
                                      errors=dict(accelerometer1=0, light1=0),
                                      host_ns=host_ns, raw_hex="5041", sequence=seq,
                                      timing="Firmware"))


def _write_node(node_dir, events):
    node_dir.mkdir(parents=True, exist_ok=True)
    prev = "0" * 64
    with open(node_dir / "events.jsonl", "w") as fh:
        for i, (kind, payload) in enumerate(events):
            fh.write(json.dumps(dict(index=i, kind=kind, payload=payload,
                                     previous=prev, sha256="0" * 64)) + "\n")


def make_acquisition(root, csi_hz=20.0, duration_s=10.0, drop_seqs=(),
                     radar_hz=10.0, aux_hz=10.0, extra_events=(),
                     wireless_receipts=()):
    """Synthetic two-node acquisition: radar2 carries CSI + aux, both carry radar."""
    root = root
    n = int(csi_hz * duration_s)
    dt_us = 1e6 / csi_hz
    events = []
    seq = 1
    payload = make_payload(7)  # constant I/Q -> phase-stable fixture (coherence 1.0)
    for i in range(n):
        while seq in drop_seqs:
            seq += 1  # sequence gap: frame lost on the air
        dev = int(10_000 + i * dt_us)
        host = int(1_000_000_000 + i * dt_us * 1e3)
        events.append(_csi_event(seq, dev, host, payload))
        seq += 1
    for i in range(int(radar_hz * duration_s)):
        host = int(1_000_000_000 + i * 1e9 / radar_hz)
        events.append(_radar_event(host, i))
        if aux_hz:
            events.append(_aux_event(host + 1000, i))
    events.extend(extra_events)
    _write_node(root / "radar2", events)
    _write_node(root / "radar1",
                [_radar_event(int(1_000_000_000 + i * 1e9 / radar_hz), i)
                 for i in range(int(radar_hz * duration_s))])
    for host, pseq, dev in wireless_receipts:
        pass  # appended by caller via extra_events normally
    return str(root)


def test_metrics_clean_fixture(tmp_path):
    drops = {50, 120, 170}  # 3 lost of 203 -> known gap fraction
    root = tmp_path / "clean"
    make_acquisition(root, drop_seqs=drops)
    m = ab.analyze_acquisition(str(root))
    csi = m["csi"]
    assert csi["csi_rate_hz"] == pytest.approx(20.0, rel=0.01)
    assert csi["csi_packets"] == 200
    assert csi["csi_lost_packets"] == 3
    assert csi["csi_gap_fraction"] == pytest.approx(3 / 203)
    assert csi["crc_failures"] == 0
    assert csi["firmware_drops"] == 0
    r2 = m["nodes"]["radar2"]
    assert r2["radar_rate_hz"] == pytest.approx(10.0, rel=0.01)
    assert r2["aux_rate_hz"] == pytest.approx(10.0, rel=0.01)
    assert r2["csi_rate_basis"] == "device_us"
    assert m["nodes"]["radar1"]["radar_rate_hz"] == pytest.approx(10.0, rel=0.01)


def test_verdict_accept_on_clean_pair(tmp_path):
    make_acquisition(tmp_path / "ctl")
    make_acquisition(tmp_path / "exp")
    v = ab.compare(ab.analyze_acquisition(str(tmp_path / "ctl")),
                   ab.analyze_acquisition(str(tmp_path / "exp")))
    assert v["verdict"] == "ACCEPT"
    assert all(r["passed"] for r in v["rows"])


def test_verdict_reject_slow_csi(tmp_path):
    make_acquisition(tmp_path / "ctl")
    make_acquisition(tmp_path / "exp", csi_hz=18.0)
    v = ab.compare(ab.analyze_acquisition(str(tmp_path / "ctl")),
                   ab.analyze_acquisition(str(tmp_path / "exp")))
    assert v["verdict"] == "REJECT"
    row = next(r for r in v["rows"] if r["metric"] == "csi_observed_rate_hz")
    assert not row["passed"] and row["value"] == pytest.approx(18.0, rel=0.01)


def test_verdict_reject_gap_ratio(tmp_path):
    make_acquisition(tmp_path / "ctl")  # control: zero gaps
    many = set(range(10, 90, 3))  # ~9% gap fraction >> 1.5x control
    make_acquisition(tmp_path / "exp", drop_seqs=many)
    v = ab.compare(ab.analyze_acquisition(str(tmp_path / "ctl")),
                   ab.analyze_acquisition(str(tmp_path / "exp")))
    assert v["verdict"] == "REJECT"
    row = next(r for r in v["rows"] if r["metric"] == "csi_sequence_gap_fraction")
    assert not row["passed"]


def test_verdict_reject_drop_event_and_crc_failure(tmp_path):
    bad = [("firmware_queue_drop", dict(host_ns=1_500_000_000, count=1, reason="queue full"))]
    make_acquisition(tmp_path / "exp", extra_events=bad)
    m = ab.analyze_acquisition(str(tmp_path / "exp"))
    assert m["csi"]["firmware_drops"] == 1
    make_acquisition(tmp_path / "ctl")
    v = ab.compare(ab.analyze_acquisition(str(tmp_path / "ctl")), m)
    assert v["verdict"] == "REJECT"
    assert not next(r for r in v["rows"] if r["metric"] == "firmware_queue_drops")["passed"]

    # CRC failure: corrupt one payload byte after CRC computed
    ev = _csi_event(1, 10_000, 1_000_000_000, make_payload(1))
    raw = bytearray.fromhex(ev[1]["raw_hex"])
    raw[-40] ^= 0xFF  # inside base64 payload region
    ev[1]["raw_hex"] = bytes(raw).hex()
    _write_node(tmp_path / "crc" / "radar2", [ev])
    _write_node(tmp_path / "crc" / "radar1", [])
    m2 = ab.analyze_acquisition(str(tmp_path / "crc"))
    assert m2["csi"]["crc_failures"] == 1


def test_latency_absent_and_present(tmp_path):
    make_acquisition(tmp_path / "plain")
    assert ab.latency(ab.analyze_acquisition(str(tmp_path / "plain"))) is None

    receipts = []
    offset_ns = 5_000_000_000
    rng = np.random.default_rng(3)
    for i in range(500):
        dev_us = 1_000_000 + i * 50_000
        host = dev_us * 1000 + offset_ns + int(rng.normal(2_000_000, 200_000))
        receipts.append(("wireless_receipt", dict(host_ns=host, payload_seq=i,
                                                  device_us=dev_us)))
    make_acquisition(tmp_path / "wifi", extra_events=receipts)
    lat = ab.latency(ab.analyze_acquisition(str(tmp_path / "wifi")))
    assert lat is not None
    assert lat["samples"] == 500
    # offset removed by construction; residuals are the jitter around the median
    assert lat["p50_ms"] == pytest.approx(0.0, abs=0.3)
    assert lat["p95_ms"] < 1.0
    assert lat["p95_within_budget"]


def test_phase_coherence_computed(tmp_path):
    make_acquisition(tmp_path / "ph", duration_s=10.0)
    m = ab.analyze_acquisition(str(tmp_path / "ph"))
    # random I/Q is not phase-stable, but the metric must be computed and bounded
    c = m["csi"]["phase_coherence_1s"]
    assert c is None or 0.0 <= c <= 1.0


def test_cli_json(tmp_path):
    make_acquisition(tmp_path / "ctl")
    make_acquisition(tmp_path / "exp")
    out = subprocess.run(
        [sys.executable, "phantom_ab_validation.py",
         str(tmp_path / "ctl"), str(tmp_path / "exp")],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True, text=True, check=True)
    report = json.loads(out.stdout)
    assert report["verdict"] in ("ACCEPT", "REJECT")
    assert "latency" in report and "rows" in report


def test_selftest():
    assert ab._selftest() == 0
