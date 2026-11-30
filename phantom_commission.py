"""One real LD2410C via the approved ESP32 bridge; no classifier or fake streams.

Uses PHANTOM's journal, integrity, metadata and loopback HTTP infrastructure.
This distinct commissioning schema is not accepted by six-stream model trainers.
"""
import argparse
from collections import deque
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import re
import signal
import threading
import time

from phantom_ld2410 import LD2410Parser, decode_frame
from phantom_recording import ZERO, append_entry, read_chain, sha, validate_metadata, write_new, identifier
from phantom_hardware import CSIParser, CSI_HEADER
from phantom_studio import handler
from phantom_peripherals import Peripherals, PeripheralDecoder, PROFILE, SENSORS

SCHEMA = "phantom-commissioning-v1"
EXPECTED_MAC = "30:76:f5:94:40:f8"
UNAVAILABLE = {
    "csi1": "Connected ESP32 transmits CSI packets; no CSI receiver is connected to this run",
    "radar2": "Not commissioned",
    "accelerometer1": "Not commissioned",
    "light1": "Not commissioned",
}


class BridgeDecoder:
    def __init__(self, expected_mac=EXPECTED_MAC):
        if not re.fullmatch(r"[0-9a-f]{2}(?::[0-9a-f]{2}){5}", expected_mac):
            raise ValueError("Explicit bridge factory MAC required")
        self.expected_mac = expected_mac
        self.radar = LD2410Parser()
        self.previous_sequence = self.previous_us = None
        self.chunk_gaps = 0

    def feed(self, line):
        if len(line) > 2048:
            raise ValueError("Oversized serial line")
        if line.startswith(b"PHANTOM_BRIDGE_V1,"):
            if line.decode("ascii").split(",")[1] != self.expected_mac:
                raise OSError("Bridge identity mismatch")
            return []
        if line.startswith(b"PHANTOM_UART_FAULT,"):
            raise OSError("ESP32 reports UART overflow/framing fault; reconnect into new segment")
        if not line.startswith(b"PHANTOM_UART_V1,"):
            return []
        if not line.endswith(b"\n"):
            raise ValueError("Truncated bridge line")
        _, seq, clock, encoded = line.strip().split(b",", 3)
        seq, clock = int(seq), int(clock)
        if seq < 0 or clock < 0:
            raise ValueError("Invalid bridge clock/sequence")
        if self.previous_sequence is not None:
            if seq <= self.previous_sequence or clock <= self.previous_us:
                raise OSError("Bridge reset/nonmonotonic data; explicit new segment required")
            if seq != self.previous_sequence+1:
                self.chunk_gaps += seq-self.previous_sequence-1
                self.radar = LD2410Parser()  # Never join a partial frame across lost bytes.
        raw = bytes.fromhex(encoded.decode("ascii"))
        if not 1 <= len(raw) <= 128:
            raise ValueError("Invalid bridge chunk length")
        self.previous_sequence, self.previous_us = seq, clock
        return [dict(bridge_chunk_sequence=seq, bridge_receipt_us=clock,
                     raw_hex=frame.hex(), values=values)
                for frame, values in self.radar.feed(raw)]


class Commission:
    def __init__(self, root, serial_port, serial_factory=None, clock=time.monotonic_ns,
                 expected_mac=EXPECTED_MAC, sensor_id="radar1", csi_enabled=False,
                 cohort="tx-radar-passive-v1", clock_domain=None, peripherals_enabled=False,
                 auto_reconnect=False, host_baud=115200, transport="serial"):
        if host_baud not in (115200, 460800, 921600, 1000000, 2000000):
            raise ValueError("Unsupported explicit host baud")
        self.host_baud = host_baud
        self.transport = transport
        identifier(sensor_id)
        identifier(cohort)
        BridgeDecoder(expected_mac)
        self.expected_mac, self.sensor_id, self.csi_enabled = expected_mac, sensor_id, csi_enabled
        self.peripherals = Peripherals(peripherals_enabled)
        self.root, self.serial_port, self.clock = Path(root), serial_port, clock
        self.root.mkdir(parents=True, exist_ok=False)
        self.serial_factory = serial_factory
        self.lock, self.done = threading.RLock(), threading.Event()
        self.worker = None
        self.auto_reconnect = auto_reconnect
        self.recovery_blocked = False
        self.closed = False
        self.connected = False
        self.epoch = self.frames = self.rejected = 0
        self.last = None
        self.csi_last = None
        self.csi_frames = 0
        self.csi_gaps = 0
        self.csi_recent = deque(maxlen=600)
        self.csi_parser = self.make_csi_parser()
        self.last_error = None
        self.recent = deque(maxlen=600)
        self.index, self.previous = 0, ZERO
        self.decoder = BridgeDecoder(expected_mac)
        self.status = "DISCONNECTED"
        self.journal = (self.root/"events.jsonl").open("x")
        self.raw = (self.root/"serial.bin").open("xb")
        self.metadata = dict(session="C6-S01", room="UNASSIGNED", recording=self.root.name,
                             cohort=cohort, operator="OP01", mode="LIVE",
                             activity="UNLABELED", count=None, empty_reference=False,
                             notes="Raw commissioning; room survey and participants not assigned")
        validate_metadata(self.metadata)
        write_new(self.root/"session.json", dict(
            schema=SCHEMA, metadata=self.metadata, clock_domain=clock_domain or secrets.token_hex(16),
            hardware=dict(bridge_mac=expected_mac, serial_port=serial_port, host_baud=host_baud,
                          transport=transport,
                          radar_model="HLK-LD2410C", pcb_revision="V1.1",
                          radar_uart_baud=256000, rx_gpio=16,
                          radar_firmware_version=None, physical_sync_verified=False,
                          identity_basis="Operator wiring map plus verified ESP32 preflash MAC"),
            peripherals=PROFILE if peripherals_enabled else {},
            available_profile=[sensor_id]+(["csi1"] if csi_enabled else [])+
                              (list(SENSORS) if peripherals_enabled else []),
            unavailable_streams={k: v for k, v in UNAVAILABLE.items()
                                 if k != sensor_id and not (k == "csi1" and csi_enabled)
                                 and not (peripherals_enabled and k in SENSORS)},
            training_ready=False, model=None))
        self.event("start", dict(session_sha256=sha(self.root/"session.json")))

    def make_csi_parser(self):
        return CSIParser(dict(identity=self.expected_mac, identity_method="operator-port-map",
                              csi_header=CSI_HEADER)) if self.csi_enabled else None

    def event(self, kind, payload):
        with self.lock:
            self.previous = append_entry(self.journal, self.index, self.previous, kind, payload)
            self.index += 1

    def status_now(self):
        if not self.connected:
            return "DISCONNECTED"
        if self.last is None:
            return "WAITING"
        return "AVAILABLE" if self.clock()-self.last["host_ns"] <= 1_000_000_000 else "STALE"

    def update_status(self):
        with self.lock:
            status = self.status_now()
            if status != self.status:
                self.status = status
                self.event("health", dict(epoch=self.epoch, status=status, host_ns=self.clock()))

    def connect(self):
        with self.lock:
            if self.closed or self.done.is_set() or (self.worker and self.worker.is_alive()):
                raise ValueError("Already running or closed")
            self.recovery_blocked = False
            self.new_segment("Operator connect")
            self.worker = threading.Thread(target=self.run_reader, daemon=True)
            self.worker.start()

    def new_segment(self, reason):
        """Reset all per-device timing state, never the append-only journal."""
        self.epoch += 1
        self.last = self.csi_last = None
        self.csi_recent.clear()
        self.csi_parser = self.make_csi_parser()
        self.peripherals.reset()
        self.recent.clear()
        self.decoder = BridgeDecoder(self.expected_mac)
        self.event("segment", dict(epoch=self.epoch, host_ns=self.clock(), reason=reason))

    def route_line(self, line, now):
        """Route one received line record (without trailing newline) to the
        peripherals, CSI, and radar decoders, journaling the resulting events.
        Shared verbatim by the serial and UDP transports; ``now`` is the host
        receipt timestamp in this commission's clock domain."""
        try:
            with self.lock:
                auxiliary = self.peripherals.feed(bytes(line)+b"\n", now, self.epoch)
                if auxiliary is not None:
                    self.event("peripheral_packet", auxiliary)
                elif self.peripherals.enabled and line.startswith(b"PHANTOM_AUX_FAULT,"):
                    self.event("peripheral_fault", dict(
                        epoch=self.epoch, host_ns=now, reason=self.peripherals.fault))
            if line.startswith(b"PHANTOM_CSI_DROP,"):
                raise OSError("CSI firmware output queue overflow; explicit new segment required")
            if line.startswith(b"PHANTOM_NODE_HEALTH,"):
                fields = line.decode("ascii", "replace").strip().split(",")
                if len(fields) != 11:
                    raise ValueError("Malformed node-health record")
                (_, seq, device_us, uptime_s, heap_free, heap_min, rssi,
                 assoc_s, tele_drops, csi_drops, uart_faults) = fields
                with self.lock:
                    self.event("node_health", dict(
                        epoch=self.epoch, host_ns=now, sequence=int(seq),
                        device_us=int(device_us), uptime_s=int(uptime_s),
                        heap_free=int(heap_free), heap_min=int(heap_min),
                        rssi=None if rssi == "NA" else int(rssi),
                        association_uptime_s=int(assoc_s),
                        telemetry_drops=int(tele_drops), csi_drops=int(csi_drops),
                        uart_faults=int(uart_faults)))
            if self.csi_parser and line.startswith((b"CSI_DATA,", b"type,", b"CSI_B64,", b"type_b64,")):
                for raw_line, point in self.csi_parser.feed(bytes(line)+b"\n"):
                    with self.lock:
                        if self.csi_last is not None:
                            self.csi_gaps += max(0, point["sequence"]-self.csi_last["sequence"]-1)
                        packet = dict(point, sensor="csi1", host_ns=now,
                                      epoch=self.epoch, identity=self.expected_mac,
                                      raw_hex=raw_line.hex())
                        self.event("csi_packet", packet)
                        self.csi_frames += 1
                        self.csi_last = packet
                        self.csi_recent.append(now)
            reports = self.decoder.feed(bytes(line)+b"\n")
            with self.lock:
                for report in reports:
                    packet = dict(report, sensor=self.sensor_id, host_ns=now,
                                  epoch=self.epoch, host_frame_sequence=self.frames,
                                  radar_device_us=None,
                                  timing="Host receipt and bridge chunk receipt, not radar measurement time")
                    self.event("packet", packet)
                    self.frames += 1
                    self.last = packet
                    self.recent.append(now)
                    self.last_error = None
        except (ValueError, UnicodeError) as exc:
            with self.lock:
                self.rejected += 1
                self.event("reject", dict(epoch=self.epoch, host_ns=now, reason=str(exc)))

    def run_reader(self):
        delay = .5
        while not self.done.is_set():
            before = self.frames
            self.receive()
            if not self.auto_reconnect or self.recovery_blocked or self.done.wait(delay):
                return
            with self.lock:
                self.new_segment(self.last_error or "Serial disconnected")
            delay = .5 if self.frames > before else min(5., delay*2)

    def receive(self):
        import serial
        port = None
        try:
            factory = self.serial_factory or serial.Serial
            port = factory(port=None, baudrate=self.host_baud, timeout=.1, exclusive=True,
                           rtscts=False, dsrdtr=False, xonxoff=False)
            port.dtr = False
            port.rts = False
            port.port = self.serial_port
            port.open()
            with self.lock:
                self.connected = True
                self.event("connection", dict(epoch=self.epoch, state="connected", host_ns=self.clock()))
            pending = bytearray()
            last_received = self.clock()
            while not self.done.is_set():
                chunk = port.read(min(max(port.in_waiting, 1), 4096))
                now = self.clock()
                if chunk:
                    last_received = now
                    with self.lock:
                        offset = self.raw.tell()
                        self.raw.write(chunk)
                        self.raw.flush()
                        self.event("raw_receipt", dict(epoch=self.epoch, host_ns=now,
                                                       offset=offset, length=len(chunk)))
                    pending.extend(chunk)
                    if len(pending) > 8192:
                        raise OSError("Serial stream exceeds bounded line buffer")
                    while b"\n" in pending:
                        line, _, pending = pending.partition(b"\n")
                        self.route_line(line, now)
                if now-last_received > 2_000_000_000:
                    raise OSError("Serial silent over 2 s; reopen in new segment")
                self.update_status()
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
                self.recovery_blocked = any(s in str(exc) for s in
                    ("identity mismatch", "header mismatch"))
                self.event("fault", dict(epoch=self.epoch, host_ns=self.clock(), reason=str(exc)))
        finally:
            if port:
                port.close()
            with self.lock:
                self.connected = False
                self.event("connection", dict(epoch=self.epoch, state="disconnected", host_ns=self.clock()))
                self.update_status()

    def state(self):
        with self.lock:
            now = self.clock()
            status = self.status_now()
            age = (now-self.last["host_ns"])/1e9 if self.last else None
            recent = [t for t in self.recent if now-5_000_000_000 <= t <= now]
            rate = ((len(recent)-1)/((recent[-1]-recent[0])/1e9)
                    if len(recent) > 1 and recent[-1] > recent[0] else None)
            csi_age = (now-self.csi_last["host_ns"])/1e9 if self.csi_last else None
            csi_status = ("UNAVAILABLE" if not self.csi_enabled else
                          "DISCONNECTED" if not self.connected else "WAITING" if csi_age is None else
                          "STALE" if csi_age > 1 else "AVAILABLE")
            csi_recent = [t for t in self.csi_recent if now-5_000_000_000 <= t <= now]
            csi_rate = ((len(csi_recent)-1)/((csi_recent[-1]-csi_recent[0])/1e9)
                        if len(csi_recent) > 1 and csi_recent[-1] > csi_recent[0] else None)
            return dict(schema=SCHEMA, mode="LIVE", root=str(self.root.resolve()),
                        sensor=self.sensor_id, bridge_mac=self.expected_mac, serial_port=self.serial_port,
                        transport=self.transport,
                        prediction="UNKNOWN", confidence=None, status=status, age_s=age,
                        report_hz=rate, frames=self.frames, rejected=self.rejected, epoch=self.epoch,
                        values=self.last["values"] if status == "AVAILABLE" else None,
                        unavailable={k: v for k, v in UNAVAILABLE.items()
                                     if k != self.sensor_id and not (k == "csi1" and self.csi_enabled)
                                     and not (self.peripherals.enabled and k in SENSORS)},
                        error=self.last_error,
                        auto_reconnect=self.auto_reconnect,
                        recovery_blocked=self.recovery_blocked,
                        peripherals=self.peripherals.state(self.connected, now),
                        csi=dict(status=csi_status, frames=self.csi_frames, age_s=csi_age,
                                 sequence_gaps=self.csi_gaps,
                                 report_hz=csi_rate, receiver_mac=self.expected_mac if self.csi_enabled else None,
                                 values=self.csi_last["values"] if csi_status == "AVAILABLE" else None),
                        bad_frames=self.decoder.radar.bad_frames,
                        unsupported_frames=self.decoder.radar.unsupported_frames,
                        discarded_bytes=self.decoder.radar.discarded_bytes,
                        bridge_chunk_gaps=self.decoder.chunk_gaps,
                        exact_radar_packet_loss=None, radar_clock_drift=None,
                        sealed=self.closed,
                        can_reconnect=not self.closed and (not self.worker or not self.worker.is_alive()))

    def action(self, action, body):
        if self.done.is_set():
            raise ValueError("Collector is stopping")
        if action == "reconnect":
            self.connect()
        elif action == "stop":
            self.close()
        elif action == "annotate":
            meta = dict(self.metadata, activity=body["activity"], count=body["count"],
                        participants=body["participants"], room=body["room"],
                        notes=body.get("notes", ""))
            validate_metadata(meta)
            self.event("operator_annotation", dict(host_ns=self.clock(), epoch=self.epoch, metadata=meta))
        else:
            raise ValueError("Unknown action")
        return self.state()

    def close(self):
        self.done.set()
        if self.worker:
            self.worker.join(3)
            if self.worker.is_alive():
                raise OSError("Reader did not stop; preserve incomplete run")
        with self.lock:
            if self.closed:
                return
            self.event("stop", dict(host_ns=self.clock(), frames=self.frames,
                                   csi_frames=self.csi_frames, epochs=self.epoch,
                                   peripheral_samples=self.peripherals.samples))
            self.raw.flush()
            import os
            os.fsync(self.raw.fileno())
            self.raw.close()
            self.journal.close()
            self.closed = True
            write_new(self.root/"manifest.json", dict(
                schema=SCHEMA, frames=self.frames, csi_frames=self.csi_frames, epochs=self.epoch,
                peripheral_samples=self.peripherals.samples,
                final_chain_sha256=self.previous, training_ready=False,
                files={n: sha(self.root/n) for n in ("session.json", "events.jsonl", "serial.bin")}))


def inspect_run(root):
    root = Path(root)
    doc = json.loads((root/"session.json").read_text())
    if doc["schema"] != SCHEMA:
        raise ValueError("Not a commissioning recording")
    manifest = json.loads((root/"manifest.json").read_text())
    if set(manifest["files"]) != {"session.json", "events.jsonl", "serial.bin"}:
        raise ValueError("Unexpected recording files")
    for name, expected in manifest["files"].items():
        if sha(root/name) != expected:
            raise ValueError("Recording checksum mismatch")
    entries = read_chain(root/"events.jsonl")
    if (not entries or entries[0]["kind"] != "start" or entries[-1]["kind"] != "stop"
            or entries[-1]["sha256"] != manifest["final_chain_sha256"]
            or entries[0]["payload"]["session_sha256"] != sha(root/"session.json")):
        raise ValueError("Incomplete/invalid journal boundaries")
    count = 0
    csi_count = 0
    csi_parser = None
    csi_epoch = None
    peripheral_count = 0
    peripheral_epoch = None
    peripheral_decoder = None
    offset = 0
    for e in entries:
        payload = e["payload"]
        if e["kind"] == "peripheral_packet":
            if set(doc.get("peripherals", {})) != set(SENSORS):
                raise ValueError("Peripheral telemetry without declared profile")
            if peripheral_epoch != payload["epoch"]:
                peripheral_epoch = payload["epoch"]
                peripheral_decoder = PeripheralDecoder()
            decoded = peripheral_decoder.feed(bytes.fromhex(payload["raw_hex"]))
            if decoded is None or any(decoded[k] != payload[k] for k in decoded):
                raise ValueError("Peripheral raw/decoded provenance mismatch")
            peripheral_count += 1
        if e["kind"] == "packet":
            if decode_frame(bytes.fromhex(payload["raw_hex"])) != payload["values"]:
                raise ValueError("Decoded report does not match raw frame")
            if payload["host_frame_sequence"] != count:
                raise ValueError("Frame sequence mismatch")
            count += 1
        if e["kind"] == "raw_receipt":
            if payload["offset"] != offset or payload["length"] <= 0:
                raise ValueError("Raw receipt coverage mismatch")
            offset += payload["length"]
        if e["kind"] == "csi_packet":
            if csi_epoch != payload["epoch"]:
                csi_epoch = payload["epoch"]
                csi_parser = CSIParser(dict(identity=doc["hardware"]["bridge_mac"],
                                            identity_method="operator-port-map", csi_header=CSI_HEADER))
            decoded = csi_parser.feed(bytes.fromhex(payload["raw_hex"]))
            if (len(decoded) != 1 or any(decoded[0][1][k] != payload[k]
                                        for k in ("values", "sequence", "device_us"))
                    or payload["identity"] != doc["hardware"]["bridge_mac"]):
                raise ValueError("CSI raw/decoded provenance mismatch")
            csi_count += 1
    if (count != manifest["frames"] or csi_count != manifest.get("csi_frames", 0)
            or peripheral_count != manifest.get("peripheral_samples", 0)
            or offset != (root/"serial.bin").stat().st_size):
        raise ValueError("Recording count/size mismatch")
    return dict(schema=SCHEMA, verified=True, frames=count, csi_frames=csi_count, epochs=manifest["epochs"],
                peripheral_samples=peripheral_count, training_ready=False, prediction="UNKNOWN")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("root", type=Path)
    serve.add_argument("--serial-port", required=True)
    serve.add_argument("--http-port", type=int, default=8772)
    serve.add_argument("--allow-hardware-open", action="store_true")
    check = sub.add_parser("inspect")
    check.add_argument("root", type=Path)
    args = p.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect_run(args.root), indent=2))
        return
    if not args.allow_hardware_open:
        p.error("--allow-hardware-open is required")
    app = Commission(args.root, args.serial_port)
    server = None
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port),
                                     handler(app, secrets.token_hex(24),
                                             Path(__file__).with_name("phantom_commission.html")))
        server.daemon_threads = True
        app.connect()
        print(f"PHANTOM LIVE radar http://127.0.0.1:{args.http_port}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        app.close()


if __name__ == "__main__":
    main()
