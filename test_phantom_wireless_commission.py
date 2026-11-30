"""Phase 4: WirelessCommission end-to-end loopback tests (software-only fixtures).

A phantom_wireless sender streams the same line records the firmware emits
over UART into a WirelessCommission over UDP loopback; the journals must
contain the same event shapes as the serial path, plus wireless_receipt
metadata. No hardware, no network beyond 127.0.0.1.
"""
import base64
import json
import os
import socket
import time
import zlib
from pathlib import Path

import pytest

from phantom_commission import Commission, inspect_run
from phantom_pair import Pair, RX_MAC, TX_MAC
from phantom_recording import read_chain
from phantom_wireless import ClockOffset, KeyError_, encode, key_from_env, sender
from phantom_wireless_commission import WirelessCommission
from test_phantom_phase6 import VENDOR

KEY = b"phase4-test-key-0123456789abcdef"
MAC = "aa:bb:cc:dd:ee:ff"


@pytest.fixture(autouse=True)
def sensor_key(monkeypatch):
    monkeypatch.setenv("PHANTOM_SENSOR_KEY", KEY.hex())


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def events(root):
    return read_chain(Path(root) / "events.jsonl")


def kinds(root, kind):
    return [e for e in events(root) if e["kind"] == kind]


def b64_line(seq, payload, device_us=123456):
    head = f"CSI_B64,{seq},-60,11,1,0,0,0,-96,11,0,{device_us},{len(payload)},1,"
    crc = zlib.crc32(payload, zlib.crc32(head.encode()))
    return f"{head}{crc:08x},{base64.b64encode(payload).decode()}"


def make_commission(root, **kwargs):
    return WirelessCommission(root, "127.0.0.1", 0, expected_mac=RX_MAC,
                              sensor_id="radar2", csi_enabled=True,
                              peripherals_enabled=True, **kwargs)


def test_end_to_end_loopback_same_event_shapes_as_serial(tmp_path):
    c = make_commission(tmp_path / "run")
    c.connect()
    assert wait_for(lambda: c.receiver is not None and c.receiver.port)
    send = sender(KEY, ("127.0.0.1", c.receiver.port), MAC)
    payload = bytes(range(256))
    csi = b64_line(1, payload)
    radar = f"PHANTOM_UART_V1,0,1000,{VENDOR.hex()}"
    aux = "PHANTOM_AUX_V1,0,500,0,10,-20,255,0,2048"
    send(111, [f"PHANTOM_BRIDGE_V1,{RX_MAC},read_only=1"])
    send(222, [csi, radar, aux])
    assert wait_for(lambda: c.frames == 1 and c.csi_frames == 1
                    and c.peripherals.samples == 1)
    c.close()
    send.close()

    checked = inspect_run(c.root)
    assert checked["verified"] and checked["frames"] == 1
    assert checked["csi_frames"] == 1 and checked["peripheral_samples"] == 1

    receipts = [e["payload"] for e in kinds(c.root, "wireless_receipt")]
    assert len(receipts) == 2
    first, second = receipts
    assert first["node_mac"] == MAC and first["payload_seq"] == 0
    assert first["device_us"] == 111 and first["record_count"] == 1
    assert second["payload_seq"] == 1 and second["device_us"] == 222
    assert second["record_count"] == 3 and second["bytes"] > 0
    assert all(r["epoch"] == first["epoch"] for r in receipts)

    csi_events = [e["payload"] for e in kinds(c.root, "csi_packet")]
    assert len(csi_events) == 1
    packet = csi_events[0]
    assert packet["sensor"] == "csi1" and packet["identity"] == RX_MAC
    assert bytes.fromhex(packet["raw_hex"]) == csi.encode() + b"\n"
    assert packet["sequence"] == 1 and packet["values"]["rssi"] == -60

    radar_events = [e["payload"] for e in kinds(c.root, "packet")]
    assert len(radar_events) == 1
    assert (radar_events[0]["sensor"], radar_events[0]["host_frame_sequence"]) == ("radar2", 0)
    assert bytes.fromhex(radar_events[0]["raw_hex"]) == VENDOR

    aux_events = [e["payload"] for e in kinds(c.root, "peripheral_packet")]
    assert len(aux_events) == 1
    assert aux_events[0]["sequence"] == 0
    assert set(aux_events[0]["values"]) == {"accelerometer1", "light1"}

    session = json.loads((c.root / "session.json").read_text())
    assert session["hardware"]["transport"] == "udp"

    state = c.state()
    assert state["transport"] == "udp"
    assert state["wireless"]["clock_offset"]["samples"] == 2
    assert state["wireless"]["receiver"][MAC]["received"] == 2


def test_duplicate_datagram_journaled_once_and_counted_in_stats(tmp_path):
    c = make_commission(tmp_path / "run")
    c.connect()
    assert wait_for(lambda: c.receiver is not None and c.receiver.port)
    port = c.receiver.port
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dg = encode(KEY, MAC, 0, 555, [f"PHANTOM_UART_V1,0,1000,{VENDOR.hex()}"])
    sock.sendto(dg, ("127.0.0.1", port))
    sock.sendto(dg, ("127.0.0.1", port))
    assert wait_for(lambda: c.frames == 1)
    time.sleep(0.2)  # allow the duplicate to arrive and be dropped
    c.close()
    sock.close()
    assert len(kinds(c.root, "packet")) == 1
    assert len(kinds(c.root, "wireless_receipt")) == 1
    assert c.state()["wireless"]["receiver"][MAC]["duplicates"] == 1


def test_sequence_gap_journaled_as_health_event(tmp_path):
    c = make_commission(tmp_path / "run")
    c.connect()
    assert wait_for(lambda: c.receiver is not None and c.receiver.port)
    port = c.receiver.port
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.sendto(encode(KEY, MAC, 0, 100,
                       [f"PHANTOM_UART_V1,0,1000,{VENDOR.hex()}"]), ("127.0.0.1", port))
    # Skip payload sequences 1 and 2 deliberately (simulated loss).
    sock.sendto(encode(KEY, MAC, 3, 200,
                       [f"PHANTOM_UART_V1,1,2000,{VENDOR.hex()}"]), ("127.0.0.1", port))
    assert wait_for(lambda: c.frames == 2)
    assert wait_for(lambda: any(e["kind"] == "health"
                                for e in events(c.root)), timeout=5)
    c.close()
    sock.close()
    gaps = [e["payload"] for e in kinds(c.root, "health")
            if e["payload"].get("kind") == "wireless_sequence_gap"]
    assert len(gaps) == 1
    assert gaps[0]["new_gaps"] == 2 and gaps[0]["total_gaps"] == 2
    assert gaps[0]["node_mac"] == MAC
    assert c.state()["wireless"]["receiver"][MAC]["sequence_gaps"] == 2


def test_pair_session_transport_and_state(tmp_path):
    pair = Pair(tmp_path / "pair",
                tx_source="udp:127.0.0.1:45771", rx_source="udp:127.0.0.1:45772",
                peripherals_wired=True)
    try:
        session = json.loads((pair.root / "session.json").read_text())
        assert session["schema"] == "phantom-radar-pair-v1"
        assert {b["transport"] for b in session["boards"]} == {"udp"}
        state = pair.state()
        assert state["radars"]["radar1"]["transport"] == "udp"
        assert state["radars"]["radar2"]["transport"] == "udp"
        assert state["radars"]["radar2"]["wireless"]["clock_offset"]["samples"] == 0
        assert state["radars"]["radar2"]["wireless"]["receiver"] == {}
        # radar2 keeps csi+peripherals per node role.
        assert "csi1" in json.loads((pair.root / "radar2" / "session.json").read_text())["available_profile"]
    finally:
        pair.close()


def test_pair_serial_sources_resolve_to_serial_transport(tmp_path):
    pair = Pair(tmp_path / "pair", tx_source="serial:/dev/first",
                rx_source="serial:/dev/second")
    try:
        session = json.loads((pair.root / "session.json").read_text())
        assert [b["port"] for b in session["boards"]] == ["/dev/first", "/dev/second"]
        assert {b["transport"] for b in session["boards"]} == {"serial"}
        assert pair.state()["radars"]["radar1"]["transport"] == "serial"
    finally:
        pair.close()


def test_fail_closed_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("PHANTOM_SENSOR_KEY", raising=False)
    with pytest.raises(KeyError_):
        WirelessCommission(tmp_path / "run", "127.0.0.1", 0)
    with pytest.raises(KeyError_):
        Pair(tmp_path / "pair", tx_source="udp:127.0.0.1:45773",
             rx_source="udp:127.0.0.1:45774")
    assert not (tmp_path / "pair").exists()


def test_clock_offset_convergence_on_skewed_clock():
    true_offset = 7_000_000_000  # 7 s between host ns and device us domains
    skew = 200e-6                # node clock runs 200 ppm fast
    est = ClockOffset(alpha=0.05)
    t0 = 1_700_000_000_000_000_000
    base_us = t0 // 1000 - true_offset // 1000  # offset at t0 is true_offset ns
    for i in range(1, 401):
        host_ns = t0 + i * 50_000_000  # 50 ms cadence
        # Device clock runs fast: it counts (1 + skew) per real elapsed ns.
        device_us = base_us + int(((host_ns - t0) * (1 + skew)) / 1000)
        est.update(host_ns, device_us)
    state = est.state()
    assert state["samples"] == 400
    assert state["last_rtt_ns"] is None
    # EWMA offset tracks the true (linearly drifting) offset within a bounded lag.
    final_true = true_offset - skew * (400 * 50_000_000)
    assert abs(state["offset_ns"] - final_true) < 1_000_000  # within 1 ms
    # Drift estimate converges to -200 ppm in ns/s (offset shrinks as device runs fast).
    assert abs(state["drift_ns_per_s"] - (-200_000)) < 20_000


def test_clock_offset_converges_exactly_without_skew():
    est = ClockOffset(alpha=0.2)
    offset = 1_234_567_000
    for i in range(60):
        host_ns = 1_000_000_000_000 + i * 10_000_000
        device_us = (host_ns - offset) // 1000
        est.update(host_ns, device_us)
    # Quantization floor: device_us truncates sub-microsecond remainder (<= 1000 ns).
    assert abs(est.state()["offset_ns"] - offset) <= 1000
    assert abs(est.state()["drift_ns_per_s"]) < 10


def test_serial_commission_state_gains_serial_transport(tmp_path):
    c = Commission(tmp_path / "run", "/dev/fake", lambda **k: None)
    try:
        assert c.state()["transport"] == "serial"
        session = json.loads((c.root / "session.json").read_text())
        assert session["hardware"]["transport"] == "serial"
    finally:
        c.close()


def test_node_health_record_journaled(tmp_path):
    c = make_commission(tmp_path / "run")
    c.connect()
    assert wait_for(lambda: c.receiver is not None and c.receiver.port)
    send = sender(KEY, ("127.0.0.1", c.receiver.port), MAC)
    send(42, ["PHANTOM_NODE_HEALTH,7,123456789,60,200000,180000,-55,55,0,0,0"])
    assert wait_for(lambda: len(kinds(c.root, "node_health")) == 1)
    c.close()
    send.close()
    (health,) = [e["payload"] for e in kinds(c.root, "node_health")]
    assert health["sequence"] == 7 and health["device_us"] == 123456789
    assert health["uptime_s"] == 60 and health["rssi"] == -55
    assert health["heap_free"] == 200000 and health["heap_min"] == 180000
    assert health["association_uptime_s"] == 55
    assert (health["telemetry_drops"], health["csi_drops"], health["uart_faults"]) == (0, 0, 0)


def test_node_health_na_rssi_and_malformed(tmp_path):
    c = make_commission(tmp_path / "run")
    c.connect()
    assert wait_for(lambda: c.receiver is not None and c.receiver.port)
    send = sender(KEY, ("127.0.0.1", c.receiver.port), MAC)
    send(1, ["PHANTOM_NODE_HEALTH,1,1000,5,150000,140000,NA,0,2,0,0",
             "PHANTOM_NODE_HEALTH,2,1001,too,few,fields"])
    assert wait_for(lambda: len(kinds(c.root, "node_health")) == 1)
    assert wait_for(lambda: len(kinds(c.root, "reject")) == 1)
    c.close()
    send.close()
    (health,) = [e["payload"] for e in kinds(c.root, "node_health")]
    assert health["rssi"] is None and health["telemetry_drops"] == 2
    (reject,) = [e["payload"] for e in kinds(c.root, "reject")]
    assert "Malformed node-health record" in reject["reason"]
