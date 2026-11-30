"""Tests for phantom_wireless (PHW1 datagram protocol). stdlib + pytest only."""

import socket
import struct
import threading
import time

import pytest

import phantom_wireless as pw

KEY = b"0123456789abcdef"  # 16-byte test key
MAC_A = "30:76:f5:94:40:f8"
MAC_B = "e0:8c:fe:e6:79:d0"
MAC_A_BYTES = bytes.fromhex(MAC_A.replace(":", ""))


def wait_for(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if cond():
                return True
        except (KeyError, IndexError, AssertionError):
            pass
        time.sleep(0.005)
    return False


# --- encode/decode round trip ------------------------------------------------

def test_round_trip_single_and_multiline():
    lines = [
        "CSI_B64,1,-42,0,0,0,0,-90,11,0,123456,256,0,abcd,QUJD",
        "PHANTOM_UART_V1,7,654321,deadbeef",
        "PHANTOM_AUX_V1,3,654400,0,10,-20,255,0,1800",
    ]
    dg = pw.encode(KEY, MAC_A, 42, 123456789, lines)
    rec = pw.decode(KEY, dg)
    assert rec["node_mac"] == MAC_A
    assert rec["payload_seq"] == 42
    assert rec["device_us"] == 123456789
    assert rec["lines"] == lines


def test_header_field_offsets_exact_bytes():
    dg = pw.encode(KEY, MAC_A, 0x01020304, 0x0102030405060708, ["X"])
    # fixed 24-byte header: magic(4) ver(1) mac(6) seq(4 LE) device_us(8 LE) count(1)
    assert dg[0:4] == b"PHW1"
    assert dg[4] == 1
    assert dg[5:11] == MAC_A_BYTES
    assert dg[11:15] == struct.pack("<I", 0x01020304)
    assert dg[15:23] == struct.pack("<q", 0x0102030405060708)
    assert dg[23] == 1
    assert dg[24:25] == b"X"
    assert len(dg) == 24 + 1 + pw.TAG_SIZE


def test_seq_and_device_us_preserved_extremes():
    dg = pw.encode(KEY, MAC_B, 0xFFFFFFFF, -1, ["L"])
    rec = pw.decode(KEY, dg)
    assert rec["payload_seq"] == 0xFFFFFFFF
    assert rec["device_us"] == -1


# --- failure classes ----------------------------------------------------------

def test_bad_magic_rejected():
    dg = bytearray(pw.encode(KEY, MAC_A, 1, 1, ["L"]))
    dg[0:4] = b"XXXX"
    with pytest.raises(pw.BadMagicError):
        pw.decode(KEY, dg)


def test_bad_version_rejected():
    dg = bytearray(pw.encode(KEY, MAC_A, 1, 1, ["L"]))
    dg[4] = 9
    # re-tag so the failure is the version check, not the tag check
    body = bytes(dg[:-pw.TAG_SIZE])
    dg[-pw.TAG_SIZE:] = pw._tag(KEY, body)
    with pytest.raises(pw.BadVersionError):
        pw.decode(KEY, bytes(dg))


def test_bad_tag_rejected():
    dg = bytearray(pw.encode(KEY, MAC_A, 1, 1, ["L"]))
    dg[-1] ^= 0xFF
    with pytest.raises(pw.BadTagError):
        pw.decode(KEY, bytes(dg))
    # wrong key also fails the tag check
    with pytest.raises(pw.BadTagError):
        pw.decode(b"fedcba9876543210", pw.encode(KEY, MAC_A, 1, 1, ["L"]))


def test_truncated_rejected():
    dg = pw.encode(KEY, MAC_A, 1, 1, ["L"])
    with pytest.raises(pw.TruncatedError):
        pw.decode(KEY, dg[: pw.HEADER_SIZE + pw.TAG_SIZE - 1])
    with pytest.raises(pw.TruncatedError):
        pw.decode(KEY, b"")


def test_oversize_rejected():
    big = "x" * (pw.MAX_DATAGRAM)  # definitely too large
    with pytest.raises(pw.OversizeError):
        pw.encode(KEY, MAC_A, 1, 1, [big])
    with pytest.raises(pw.OversizeError):
        pw.decode(KEY, b"\x00" * (pw.MAX_DATAGRAM + 1))


def test_non_utf8_rejected():
    dg = bytearray(pw.encode(KEY, MAC_A, 1, 1, ["L"]))
    dg[pw.HEADER_SIZE] = 0xFF  # invalid UTF-8 byte in payload
    body = bytes(dg[:-pw.TAG_SIZE])
    dg[-pw.TAG_SIZE:] = pw._tag(KEY, body)
    with pytest.raises(pw.PayloadError):
        pw.decode(KEY, bytes(dg))


def test_record_count_mismatch_rejected():
    dg = bytearray(pw.encode(KEY, MAC_A, 1, 1, ["a", "b"]))
    dg[23] = 3  # claim 3 records, payload has 2
    body = bytes(dg[:-pw.TAG_SIZE])
    dg[-pw.TAG_SIZE:] = pw._tag(KEY, body)
    with pytest.raises(pw.PayloadError):
        pw.decode(KEY, bytes(dg))


def test_empty_lines_rejected():
    with pytest.raises(pw.EmptyLinesError):
        pw.encode(KEY, MAC_A, 1, 1, [])


# --- key handling -------------------------------------------------------------

def test_key_required_and_min_length():
    for fn in (lambda: pw.encode(None, MAC_A, 1, 1, ["L"]),
               lambda: pw.decode(None, b"x" * 40),
               lambda: pw.Receiver(None, lambda *a: None)):
        with pytest.raises(pw.KeyError_):
            fn()
    with pytest.raises(pw.KeyError_):
        pw.encode(b"short", MAC_A, 1, 1, ["L"])


def test_key_from_env_hex_and_raw(monkeypatch):
    monkeypatch.setenv("PHANTOM_SENSOR_KEY", "00" * 16)
    assert pw.key_from_env() == b"\x00" * 16
    monkeypatch.setenv("PHANTOM_SENSOR_KEY", "a-raw-string-key-1234")
    assert pw.key_from_env() == b"a-raw-string-key-1234"
    monkeypatch.delenv("PHANTOM_SENSOR_KEY")
    with pytest.raises(pw.KeyError_):
        pw.key_from_env()
    monkeypatch.setenv("PHANTOM_SENSOR_KEY", "short")
    with pytest.raises(pw.KeyError_):
        pw.key_from_env()


# --- UDP loopback through Receiver -------------------------------------------

def _collect():
    got = []
    ev = threading.Event()

    def cb(host_ns, node_mac, seq, device_us, lines):
        got.append((host_ns, node_mac, seq, device_us, lines))
        ev.set()

    return got, ev, cb


def test_udp_loopback_end_to_end():
    got, ev, cb = _collect()
    with pw.Receiver(KEY, cb, bind="127.0.0.1", port=0) as rx:
        send = pw.sender(KEY, ("127.0.0.1", rx.port), MAC_A)
        send(111, ["CSI_B64,1,-42,0,0,0,0,-90,11,0,123456,256,0,abcd,QUJD",
                   "PHANTOM_UART_V1,7,654321,deadbeef"])
        send(222, ["PHANTOM_AUX_V1,3,654400,0,10,-20,255,0,1800"])
        assert wait_for(lambda: len(got) == 2)
        send.close()
    assert got[0][1] == MAC_A
    assert got[0][2] == 0 and got[0][3] == 111
    assert len(got[0][4]) == 2
    assert got[0][4][0].startswith("CSI_B64,")
    assert got[0][4][1].startswith("PHANTOM_UART_V1,")
    assert got[1][2] == 1 and got[1][3] == 222
    assert got[1][4] == ["PHANTOM_AUX_V1,3,654400,0,10,-20,255,0,1800"]
    assert isinstance(got[0][0], int) and got[0][0] > 0  # host_ns
    st = rx.stats_snapshot()[MAC_A]
    assert st["received"] == 2 and st["last_device_us"] == 222
    assert st["last_seen"] is not None


def test_bad_tag_counted_not_delivered():
    got, ev, cb = _collect()
    with pw.Receiver(KEY, cb, bind="127.0.0.1", port=0) as rx:
        dg = bytearray(pw.encode(b"fedcba9876543210", MAC_A, 0, 1, ["L"]))
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(bytes(dg), ("127.0.0.1", rx.port))
        send = pw.sender(KEY, ("127.0.0.1", rx.port), MAC_A)
        send(1, ["ok"])
        assert wait_for(lambda: len(got) == 1)
        assert wait_for(lambda: rx.stats_snapshot()[MAC_A]["bad_tag"] == 1)
        send.close()
        s.close()
    assert got[0][4] == ["ok"]


def test_bad_format_counted():
    got, ev, cb = _collect()
    with pw.Receiver(KEY, cb, bind="127.0.0.1", port=0) as rx:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(b"garbage", ("127.0.0.1", rx.port))  # truncated
        assert wait_for(lambda: rx.stats_snapshot()["unknown"]["bad_format"] == 1)
        s.close()
    assert got == []


def test_duplicate_detection():
    got, ev, cb = _collect()
    with pw.Receiver(KEY, cb, bind="127.0.0.1", port=0) as rx:
        dg = pw.encode(KEY, MAC_A, 5, 100, ["L"])
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.sendto(dg, ("127.0.0.1", rx.port))
        s.sendto(dg, ("127.0.0.1", rx.port))  # exact duplicate
        assert wait_for(lambda: rx.stats_snapshot()[MAC_A]["duplicates"] == 1)
        s.close()
    st = rx.stats_snapshot()[MAC_A]
    assert st["received"] == 1 and len(got) == 1


def test_sequence_gaps_two_interleaved_nodes():
    got, ev, cb = _collect()
    with pw.Receiver(KEY, cb, bind="127.0.0.1", port=0) as rx:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        dest = ("127.0.0.1", rx.port)
        # Node A: seq 0, then 3 (gap of 2). Node B: seq 0, 1, 4 (gap of 2).
        for mac, seq in [(MAC_A, 0), (MAC_B, 0), (MAC_A, 3), (MAC_B, 1), (MAC_B, 4)]:
            s.sendto(pw.encode(KEY, mac, seq, seq * 10, [f"{mac}:{seq}"]), dest)
        assert wait_for(lambda: len(got) == 5)
        s.close()
    snap = rx.stats_snapshot()
    assert snap[MAC_A]["received"] == 2 and snap[MAC_A]["sequence_gaps"] == 2
    assert snap[MAC_B]["received"] == 3 and snap[MAC_B]["sequence_gaps"] == 2
    assert snap[MAC_A]["duplicates"] == 0 and snap[MAC_B]["duplicates"] == 0
    assert snap[MAC_B]["last_device_us"] == 40
