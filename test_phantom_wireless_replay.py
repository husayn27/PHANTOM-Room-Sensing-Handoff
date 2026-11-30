"""End-to-end simulated-node validation: recorded serial.bin replayed over
PHW1 UDP into WirelessCommission reproduces the original journal exactly.

Fixtures are synthetic but realistic serial.bin captures (valid CSI_B64 /
PHANTOM_UART_V1 / PHANTOM_AUX_V1 records). The "source" run is itself
produced by a WirelessCommission loopback, then replayed into a second
commission; the compare tool must PASS a clean replay and FAIL a corrupted
one (one CSI line dropped from serial.bin).

The REAL soak validation (recordings/bedroom/.../radar2, ~36611 CSI packets)
is a CLI step, not a pytest:
    PHANTOM_SENSOR_KEY=<hex> python3 phantom_wireless_replay.py \
        recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz/radar2 \
        /tmp/soak-replay
"""
import json
from pathlib import Path

import pytest

from phantom_pair import RX_MAC
from phantom_wireless import key_from_env, sender
from phantom_wireless_commission import WirelessCommission
from phantom_wireless_replay import (SEMANTIC_FIELDS, compare, load_source_config,
                                     make_batches, replay)
from test_phantom_phase6 import VENDOR
from test_phantom_wireless_commission import b64_line, wait_for

KEY = b"replay-test-key-0123456789abcdef"
MAC = "aa:bb:cc:dd:ee:ff"


@pytest.fixture(autouse=True)
def sensor_key(monkeypatch):
    monkeypatch.setenv("PHANTOM_SENSOR_KEY", KEY.hex())


def synthetic_lines(csi_count=40, radar_count=20, aux_count=20):
    """A realistic interleaved firmware line stream (bridge banner + records)."""
    lines = [f"PHANTOM_BRIDGE_V1,{RX_MAC},read_only=1"]
    csi_seq = uart_seq = aux_seq = 0
    clock = 1_000_000
    for i in range(max(csi_count, radar_count, aux_count)):
        clock += 50_000
        if i < csi_count:
            payload = bytes((csi_seq * 7 + j) % 256 for j in range(256))
            lines.append(b64_line(csi_seq, payload, device_us=clock))
            csi_seq += 1
        if i < radar_count:
            lines.append(f"PHANTOM_UART_V1,{uart_seq},{clock},{VENDOR.hex()}")
            uart_seq += 1
        if i < aux_count:
            lines.append(f"PHANTOM_AUX_V1,{aux_seq},{clock},0,10,-20,255,0,2048")
            aux_seq += 1
    return lines


def make_source_run(tmp_path, lines, name="radar2"):
    """Produce a source node dir (events.jsonl + serial.bin + session.json)."""
    root = tmp_path / "source" / name
    c = WirelessCommission(root, "127.0.0.1", 0, key=KEY, expected_mac=RX_MAC,
                           sensor_id=name, csi_enabled=True,
                           peripherals_enabled=True)
    c.connect()
    assert wait_for(lambda: c.receiver is not None)
    send = sender(KEY, ("127.0.0.1", c.receiver.port), MAC)
    for i, line in enumerate(lines):
        send(1000 * (i + 1), [line])
        if (i + 1) % 8 == 0:  # flow control: never overrun the UDP recv buffer
            assert wait_for(
                lambda n=i + 1: sum(s["received"] for s in
                                    c.receiver.stats_snapshot().values()) >= n, 10)
    send.close()
    with (root / "serial.bin").open("ab") as f:
        for line in lines:
            f.write(line.encode() + b"\n")
    expected = sum(1 for l in lines if l.startswith("PHANTOM_UART_V1"))
    assert wait_for(lambda: c.frames == expected)
    assert wait_for(lambda: c.csi_frames
                    == sum(1 for l in lines if l.startswith("CSI_B64")), 10)
    c.close()
    return root


def test_clean_replay_passes(tmp_path):
    lines = synthetic_lines()
    source = make_source_run(tmp_path, lines)
    target = tmp_path / "replayed"
    run_info = replay(source, target, KEY, node_mac=MAC)
    verdict = compare(source, target, run_info=run_info)
    assert verdict["PASS"], json.dumps(verdict["mismatches"], indent=2)
    assert verdict["kinds"]["csi_packet"]["source"] == 40
    assert verdict["kinds"]["packet"]["source"] == 20
    assert verdict["kinds"]["peripheral_packet"]["source"] == 20
    for kind, fields in SEMANTIC_FIELDS.items():
        assert verdict["kinds"][kind]["match"], kind
    assert verdict["wireless_receipts"] == run_info["datagrams"]
    assert verdict["receiver_stats"] == dict(
        received=run_info["datagrams"], sequence_gaps=0, duplicates=0,
        bad_tag=0, bad_format=0)
    # Replayed journal carries the transport marker of the wireless path.
    session = json.loads((target / "session.json").read_text())
    assert session["hardware"]["transport"] == "udp"
    assert load_source_config(source)["expected_mac"] == RX_MAC


def test_corrupted_serial_bin_detected(tmp_path):
    lines = synthetic_lines()
    source = make_source_run(tmp_path, lines)
    # Corrupt the capture: drop one CSI line from serial.bin (read-only proof
    # that replay fidelity is judged against the original journal).
    raw = (source / "serial.bin").read_bytes()
    dropped = next(l for l in raw.split(b"\n") if l.startswith(b"CSI_B64,20,"))
    (source / "serial.bin").write_bytes(raw.replace(dropped + b"\n", b"", 1))
    target = tmp_path / "replayed"
    run_info = replay(source, target, KEY, node_mac=MAC)
    verdict = compare(source, target, run_info=run_info)
    assert not verdict["PASS"]
    assert verdict["kinds"]["csi_packet"]["source"] == 40
    assert verdict["kinds"]["csi_packet"]["replayed"] == 39
    assert not verdict["kinds"]["csi_packet"]["match"]
    assert any(m["kind"] == "csi_packet" for m in verdict["mismatches"])
    # Radar and aux kinds are untouched by the corruption.
    assert verdict["kinds"]["packet"]["match"]
    assert verdict["kinds"]["peripheral_packet"]["match"]


def test_receiver_stats_zero_loss_on_clean_run(tmp_path):
    lines = synthetic_lines(csi_count=80, radar_count=40, aux_count=40)
    source = make_source_run(tmp_path, lines)
    run_info = replay(source, tmp_path / "replayed", KEY, node_mac=MAC)
    stats = run_info["receiver"][MAC]
    assert stats["sequence_gaps"] == 0
    assert stats["duplicates"] == 0
    assert stats["bad_tag"] == 0 and stats["bad_format"] == 0
    assert stats["received"] == run_info["datagrams"]
    verdict = compare(source, tmp_path / "replayed", run_info=run_info)
    assert verdict["PASS"]


def test_make_batches_respects_datagram_budget():
    big = ["x" * 700] * 10
    batches = list(make_batches(big, batch_bytes=1200))
    assert all(len(b) == 1 for b in batches)  # 700+1+700 > 1200
    assert len(batches) == 10
    small = list(make_batches(["ab", "cd", "ef"], batch_bytes=1200))
    assert small == [["ab", "cd", "ef"]]
    capped = list(make_batches(["a"] * 300, max_records=255))
    assert [len(b) for b in capped] == [255, 45]
    with pytest.raises(ValueError):
        list(make_batches(["y" * 5000]))
