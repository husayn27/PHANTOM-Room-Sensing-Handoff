import json

import pytest

from phantom_csi_rate_study import analyze, parse_csi


def csi_line(seq, device_us, n=4):
    head = f"CSI_DATA,{seq},1a:00:00:00:00:00,-60,11,1,0,0,1,1,0,0,0,0,-96,0,11,0,{device_us},0,47,1,{n},1"
    return (head + ',"[' + ",".join(["3"]*n) + ']"\r\n').encode()


def write(capture, name, rows):
    raw, index, offset = bytearray(), [], 0
    for host_ns, data in rows:
        raw.extend(data)
        index.append(json.dumps([host_ns, offset, len(data)]))
        offset += len(data)
    (capture/f"{name}.bin").write_bytes(bytes(raw))
    (capture/f"{name}.chunks.jsonl").write_text("\n".join(index) + "\n")


def build(tmp_path, drop_seqs=(), fw_drops=0):
    capture = tmp_path/"cap"
    capture.mkdir()
    (capture/"capture.json").write_text(json.dumps(dict(rx_baud=921600, tx_reset_monotonic_ns=0)))
    s = 1_000_000_000
    stages = [(5, 0, 0), (10, 50, 10*s)]  # rate, start count, start host time
    tx = [(stages[0][2], b"PHANTOM_CSI_RATE_V1,5,100,0,0\n"),
          (stages[1][2], b"PHANTOM_CSI_RATE_V1,10,10000100,50,0\n")]
    rx = []
    seq, host, dev = 0, s//100, 1_000_000
    for rate, _, t0 in stages:
        for _ in range(rate*10):
            if seq not in drop_seqs:
                rx.append((host + 3_000_000, csi_line(seq, dev)))
            seq += 1
            host += s//rate
            dev += 1_000_000//rate
    for k in range(200):
        tx.append((k*s//10 + 1, b"PHANTOM_UART_V1,0,1,aa\n"))
        rx.append((k*s//10 + 2, b"PHANTOM_UART_V1,0,1,aa\n"))
        rx.append((k*s//10 + 3, b"PHANTOM_AUX_V1,0,1,0,214,66,-65,0,0\n"))
    if fw_drops:
        rx.append((15*s, f"PHANTOM_CSI_DROP,{fw_drops}\n".encode()))
    rx.sort(key=lambda r: r[0])
    tx.sort(key=lambda r: r[0])
    write(capture, "tx", tx)
    write(capture, "rx", rx)
    return capture


def test_clean_two_stage_sweep(tmp_path):
    result = analyze(build(tmp_path))
    a, b = result["stages"]
    assert (a["nominal_hz"], a["expected_packets"], a["received_packets"]) == (5, 50, 50)
    assert (b["nominal_hz"], b["expected_packets"], b["received_packets"]) == (10, 100, 100)
    assert a["loss_fraction"] == 0 and b["loss_fraction"] == 0
    assert b["device_rate_hz"] == pytest.approx(10, rel=1e-6)
    assert b["excess_latency_ms"]["p99"] == pytest.approx(0, abs=1e-3)
    assert a["reliable"] and b["reliable"]
    assert result["highest_reliable_hz"] == 10


def test_loss_and_firmware_drops_fail_stage(tmp_path):
    result = analyze(build(tmp_path, drop_seqs=range(60, 70), fw_drops=10))
    b = result["stages"][1]
    assert b["received_packets"] == 90 and b["loss_fraction"] == pytest.approx(.1)
    assert b["max_gap_packets"] == 10 and b["firmware_queue_drops"] == 10
    assert set(b["failed_criteria"]) >= {"loss", "firmware queue drops"}
    assert result["highest_reliable_hz"] == 5


def b64_line(seq, payload):
    import base64
    import zlib
    head = f"CSI_B64,{seq},-60,11,1,0,0,0,-96,11,0,123456,{len(payload)},1,"
    crc = zlib.crc32(payload, zlib.crc32(head.encode()))
    return f"{head}{crc:08x},{base64.b64encode(payload).decode()}".encode()


def test_parse_compact_line_checks_crc():
    payload = bytes(range(256))
    p = parse_csi(b64_line(3, payload))
    assert (p["seq"], p["length"], p["values"][255]) == (3, 256, -1)
    corrupted = bytearray(b64_line(3, payload))
    corrupted[-10] = ord("A") if corrupted[-10] != ord("A") else ord("B")
    with pytest.raises(ValueError):
        parse_csi(bytes(corrupted))


def test_live_parser_decodes_compact_and_csv_identically():
    from phantom_hardware import CSIParser, CSI_HEADER
    signed = [((i * 37) % 256) - 128 for i in range(256)]
    payload = bytes(v & 0xFF for v in signed)
    csv_line = csi_line(9, 123456, 256).replace(b'"[' + b",".join([b"3"]*256) + b']"',
                                                 b'"[' + ",".join(map(str, signed)).encode() + b']"')
    sensor = dict(identity="e0:8c:fe:e6:79:d0", identity_method="operator-port-map", csi_header=CSI_HEADER)
    (_, a), = CSIParser(sensor).feed(csv_line)
    (_, b), = CSIParser(sensor).feed(b64_line(9, payload) + b"\n")
    assert a == b and a["sequence"] == 9
    with pytest.raises(ValueError):
        CSIParser(sensor).feed(b64_line(9, payload).replace(b"CSI_B64,9,", b"CSI_B64,8,") + b"\n")
    with pytest.raises(ValueError):
        CSIParser(sensor).feed(b64_line(9, payload)[:-8] + b"AAAAAAAA\n")


def test_parse_csi_rejects_truncated_line():
    good = csi_line(7, -5).rstrip(b"\r\n")
    assert parse_csi(good)["device_us"] == 2**32 - 5
    with pytest.raises(ValueError):
        parse_csi(good[:-6] + b']"')
