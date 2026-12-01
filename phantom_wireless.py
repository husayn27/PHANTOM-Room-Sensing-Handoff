"""PHANTOM wireless telemetry protocol (Phase 2), datagram format v1 ("PHW1").

Host-side module for the wireless transition described in
docs/PHANTOM_WIRELESS_ARCHITECTURE.md sections 5-7. It frames the SAME
line-oriented text records the firmware already emits over UART
(``CSI_B64,...``, ``PHANTOM_UART_V1,...``, ``PHANTOM_AUX_V1,...``) inside
HMAC-tagged UDP datagrams, so downstream parsers (CSIParser, BridgeDecoder,
Peripherals) consume the lines unchanged.

Datagram layout (all integers little-endian, fixed 21-byte header):

    offset  size  field
    0       4     magic: ASCII "PHW1"
    4       1     version: uint8, must be 1
    5       6     node_mac: node factory MAC, 6 raw bytes
    11      4     payload_seq: uint32, per-node datagram sequence
    15      8     device_us: int64, node-side timestamp (microseconds)
    23      1     record_count: uint8, number of line records (>= 1)
    24      N     payload: newline-joined UTF-8 line records (no trailing \n)
    24+N    12    tag: HMAC-SHA256(key, header+payload), truncated to 12 bytes

Total datagram size must be <= MAX_DATAGRAM (2048 bytes).

Key handling: the pre-shared key comes only from the env var
PHANTOM_SENSOR_KEY (hex string of >= 16 bytes, or raw string >= 16 bytes)
via :func:`key_from_env`. encode/decode/Receiver all require an explicit
key argument; there is no default key anywhere.

Stdlib only; Raspberry Pi 5 compatible.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import socket
import struct
import threading
import time
from collections import defaultdict, deque

MAGIC = b"PHW1"
VERSION = 1
HEADER_FORMAT = "<4sB6sIqB"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 24 bytes
TAG_SIZE = 12
MAX_DATAGRAM = 2048
REPLAY_WINDOW = 1024
MIN_KEY_BYTES = 16
DEFAULT_PORT = 5077


# --- exception hierarchy -----------------------------------------------------

class WirelessError(Exception):
    """Base class for all phantom_wireless failures."""


class KeyError_(WirelessError):
    """Missing or too-short pre-shared key."""


class OversizeError(WirelessError):
    """Datagram exceeds MAX_DATAGRAM bytes."""


class TruncatedError(WirelessError):
    """Datagram shorter than header + tag, or header truncated."""


class BadMagicError(WirelessError):
    """Magic bytes are not 'PHW1'."""


class BadVersionError(WirelessError):
    """Unsupported protocol version."""


class BadTagError(WirelessError):
    """HMAC tag does not match (authentication failure)."""


class PayloadError(WirelessError):
    """Payload is not valid UTF-8 or record_count mismatches."""


class EmptyLinesError(WirelessError):
    """encode() called with an empty lines list."""


# --- key handling ------------------------------------------------------------

def validate_key(key: bytes) -> bytes:
    if key is None:
        raise KeyError_("explicit pre-shared key is required (env PHANTOM_SENSOR_KEY)")
    if not isinstance(key, (bytes, bytearray)):
        raise KeyError_("key must be bytes")
    if len(key) < MIN_KEY_BYTES:
        raise KeyError_(f"key too short: {len(key)} bytes (min {MIN_KEY_BYTES})")
    return bytes(key)


def key_from_env(env_var: str = "PHANTOM_SENSOR_KEY") -> bytes:
    """Load the pre-shared key from the environment.

    Accepts a hex string (with optional colons/spaces) of >= 16 bytes, or a
    raw string of >= 16 characters (encoded as UTF-8).
    """
    raw = os.environ.get(env_var)
    if not raw:
        raise KeyError_(f"environment variable {env_var} is not set")
    cleaned = raw.replace(":", "").replace(" ", "")
    if len(cleaned) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
        try:
            return validate_key(bytes.fromhex(cleaned))
        except ValueError:
            pass
    return validate_key(raw.encode("utf-8"))


# --- encode / decode ---------------------------------------------------------

def _tag(key: bytes, body: bytes) -> bytes:
    return hmac.new(key, body, hashlib.sha256).digest()[:TAG_SIZE]


def _mac_bytes(node_mac) -> bytes:
    """Accept 6 raw bytes or 'aa:bb:cc:dd:ee:ff' string."""
    if isinstance(node_mac, (bytes, bytearray)):
        b = bytes(node_mac)
        if len(b) != 6:
            raise ValueError("node_mac must be 6 bytes")
        return b
    parts = str(node_mac).split(":")
    if len(parts) != 6:
        raise ValueError(f"bad MAC string: {node_mac!r}")
    return bytes(int(p, 16) for p in parts)


def encode(key: bytes, node_mac, seq: int, device_us: int, lines) -> bytes:
    """Encode a batch of line records into one PHW1 datagram."""
    key = validate_key(key)
    if not lines:
        raise EmptyLinesError("lines must contain at least one record")
    payload = "\n".join(lines).encode("utf-8")
    header = struct.pack(HEADER_FORMAT, MAGIC, VERSION, _mac_bytes(node_mac),
                         seq & 0xFFFFFFFF, int(device_us), len(lines))
    body = header + payload
    if len(body) + TAG_SIZE > MAX_DATAGRAM:
        raise OversizeError(
            f"datagram would be {len(body) + TAG_SIZE} bytes (max {MAX_DATAGRAM})")
    return body + _tag(key, body)


def decode(key: bytes, datagram: bytes) -> dict:
    """Decode and authenticate one PHW1 datagram.

    Returns a dict with keys: node_mac (str), node_mac_bytes, payload_seq,
    device_us, lines (list of str). Raises a specific WirelessError subclass
    per failure class.
    """
    key = validate_key(key)
    if len(datagram) > MAX_DATAGRAM:
        raise OversizeError(f"datagram is {len(datagram)} bytes (max {MAX_DATAGRAM})")
    if len(datagram) < HEADER_SIZE + TAG_SIZE:
        raise TruncatedError(
            f"datagram is {len(datagram)} bytes (min {HEADER_SIZE + TAG_SIZE})")
    body, tag = datagram[:-TAG_SIZE], datagram[-TAG_SIZE:]
    magic, version, mac_b, seq, device_us, count = struct.unpack(
        HEADER_FORMAT, body[:HEADER_SIZE])
    if magic != MAGIC:
        raise BadMagicError(f"bad magic {magic!r}")
    if version != VERSION:
        raise BadVersionError(f"unsupported version {version}")
    if not hmac.compare_digest(tag, _tag(key, body)):
        raise BadTagError("HMAC tag mismatch")
    payload = body[HEADER_SIZE:]
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as e:
        raise PayloadError(f"payload is not valid UTF-8: {e}")
    lines = text.split("\n") if text else []
    if count < 1 or len(lines) != count:
        raise PayloadError(
            f"record_count {count} does not match {len(lines)} payload lines")
    return {
        "node_mac": ":".join(f"{b:02x}" for b in mac_b),
        "node_mac_bytes": mac_b,
        "payload_seq": seq,
        "device_us": device_us,
        "lines": lines,
    }


# --- clock offset estimation --------------------------------------------------

class ClockOffset:
    """EWMA estimator mapping a node's free-running µs clock to host ns.

    Tracks the offset (host_ns - device_us*1000) with an exponential moving
    average, plus an EWMA of the instantaneous drift (offset change per host
    second, in ns/s). Round-trip time is a placeholder until sync beacons
    exist (docs/PHANTOM_CSI_INTEGRITY.md section 5); it is always None here.
    """

    def __init__(self, alpha: float = 0.1):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.offset_ns = None
        self.drift_ns_per_s = 0.0
        self.samples = 0
        self.last_rtt_ns = None
        self._last_host_ns = None
        self._last_offset_ns = None

    def update(self, host_ns: int, device_us: int):
        offset = host_ns - device_us * 1000
        if self.offset_ns is None:
            self.offset_ns = float(offset)
        else:
            a = self.alpha
            self.offset_ns = a * offset + (1 - a) * self.offset_ns
            if self._last_host_ns is not None and host_ns > self._last_host_ns:
                dt_s = (host_ns - self._last_host_ns) / 1e9
                inst = (offset - self._last_offset_ns) / dt_s
                self.drift_ns_per_s = a * inst + (1 - a) * self.drift_ns_per_s
        self._last_host_ns = host_ns
        self._last_offset_ns = offset
        self.samples += 1

    def estimate_host_ns(self, device_us: int):
        """Best current host-ns estimate for a device timestamp."""
        if self.offset_ns is None:
            return None
        return device_us * 1000 + self.offset_ns

    def state(self) -> dict:
        return dict(offset_ns=self.offset_ns, drift_ns_per_s=self.drift_ns_per_s,
                    samples=self.samples, last_rtt_ns=self.last_rtt_ns)


# --- sender ------------------------------------------------------------------

def sender(key: bytes, addr, node_mac):
    """Return a function that ships line batches as PHW1 datagrams to addr.

    ``addr`` is a (host, port) tuple. The returned callable takes
    (device_us, lines) and increments its own payload sequence per call.
    Used by tests and later by a firmware-parity harness.
    """
    key = validate_key(key)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    state = {"seq": 0}

    def send(device_us: int, lines):
        dg = encode(key, node_mac, state["seq"], device_us, lines)
        sock.sendto(dg, tuple(addr))
        state["seq"] += 1

    send.close = sock.close  # convenience for tests
    return send


# --- receiver ----------------------------------------------------------------

class Receiver:
    """UDP PHW1 receiver with a background thread and per-node stats.

    Yields decoded records to ``callback(host_ns, node_mac, payload_seq,
    device_us, lines)``. Duplicates (same (node_mac, payload_seq) within the
    last REPLAY_WINDOW seqs per node) and malformed/unauthenticated datagrams
    are counted, not delivered.
    """

    def __init__(self, key: bytes, callback, bind: str = "127.0.0.1",
                 port: int = DEFAULT_PORT):
        self.key = validate_key(key)
        self.callback = callback
        self.bind = bind
        self.port = port
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((bind, port))
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._seen = defaultdict(lambda: deque(maxlen=REPLAY_WINDOW))
        self._last_seq = {}
        self.stats = defaultdict(lambda: {
            "received": 0, "bad_tag": 0, "bad_format": 0, "duplicates": 0,
            "sequence_gaps": 0, "last_device_us": None, "last_seen": None,
            "last_bytes": None,
        })

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        try:
            # nudge the recvfrom so the loop exits promptly
            self._sock.sendto(b"", (self.bind, self.port))
        except OSError:
            pass
        if self._thread:
            self._thread.join(timeout=2)
        self._sock.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _loop(self):
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                dg, _addr = self._sock.recvfrom(MAX_DATAGRAM * 2)
            except socket.timeout:
                continue
            except OSError:
                break
            # Monotonic receipt stamp: journals live in the same clock domain as
            # the serial Commission (time.monotonic_ns), which the live Studio
            # tailer (phantom_live8.accept) requires. Wall clock here silently
            # starved live inference (every event read as "in the future").
            host_ns = time.monotonic_ns()
            if not dg:
                continue
            self._handle(dg, host_ns)

    def _handle(self, dg: bytes, host_ns: int):
        # Peek at the node MAC for stats attribution, ignoring errors.
        node = "unknown"
        if len(dg) >= HEADER_SIZE + TAG_SIZE:
            try:
                mac_b = struct.unpack(HEADER_FORMAT, dg[:HEADER_SIZE])[2]
                node = ":".join(f"{b:02x}" for b in mac_b)
            except struct.error:
                pass
        try:
            rec = decode(self.key, dg)
        except BadTagError:
            with self._lock:
                self.stats[node]["bad_tag"] += 1
            return
        except WirelessError:
            with self._lock:
                self.stats[node]["bad_format"] += 1
            return
        node = rec["node_mac"]
        seq = rec["payload_seq"]
        with self._lock:
            st = self.stats[node]
            seen = self._seen[node]
            if seq in seen:
                st["duplicates"] += 1
                return
            seen.append(seq)
            last = self._last_seq.get(node)
            if last is not None and seq > last + 1:
                st["sequence_gaps"] += seq - last - 1
            if last is None or seq > last:
                self._last_seq[node] = seq
            st["received"] += 1
            st["last_device_us"] = rec["device_us"]
            st["last_seen"] = host_ns
            st["last_bytes"] = len(dg)
        self.callback(host_ns, node, seq, rec["device_us"], rec["lines"])

    def stats_snapshot(self) -> dict:
        with self._lock:
            return {node: dict(st) for node, st in self.stats.items()}


# --- main --------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="PHANTOM PHW1 UDP receiver (debug)")
    ap.add_argument("--bind", default="127.0.0.1",
                    help="bind address (default 127.0.0.1; use 0.0.0.0 for LAN)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help=f"UDP port (default {DEFAULT_PORT})")
    args = ap.parse_args(argv)

    key = key_from_env()

    def on_record(host_ns, node_mac, seq, device_us, lines):
        print(f"[{node_mac}] seq={seq} device_us={device_us} lines={len(lines)}")

    rx = Receiver(key, on_record, bind=args.bind, port=args.port).start()
    print(f"listening on {args.bind}:{rx.port}")
    try:
        while True:
            time.sleep(5)
            snap = rx.stats_snapshot()
            if snap:
                print(json.dumps(snap, indent=2, sort_keys=True))
    except KeyboardInterrupt:
        pass
    finally:
        rx.stop()


if __name__ == "__main__":
    main()
