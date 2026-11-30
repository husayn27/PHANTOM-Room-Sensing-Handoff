"""Opt-in passive six-port transport. Import/preflight never opens a device."""
import csv
import json
from pathlib import Path
import re
import threading
import time

from csi_packet import COMPACT_HEADER, compact_row, decode
from csi_serial import receiver_mac
from phantom_ld2450 import BAUD, LD2450Parser
from phantom_recording import encode, example_config, validate_config, validate_packet

CSI_HEADER = "type,id,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,ampdu_cnt,channel,secondary_channel,local_timestamp,ant,sig_len,rx_format,len,first_word,data".split(",")


def template():
    config = example_config()
    config["clock_domain"] = "REPLACE-with-host-boot-and-run-id"
    config["hardware"] = dict(tx_factory_mac="30:76:f5:94:40:f8", channel=11,
                              csi_firmware_cohort="fixed-scale-shift0", mapping_approved=False)
    for s in config["sensors"]:
        s.update(identity=("e0:8c:fe:e6:79:d0" if s["id"] == "csi1" else "REPLACE-"+s["id"]),
                 port="/dev/REPLACE-"+s["id"], timing_uncertainty_s=1.,
                 timing_verified=False, mapping_evidence="REPLACE-with-physical-port-map-evidence",
                 rate_hz=5 if s["kind"] == "csi" else 10,
                 transport="esp-csi-csv-v1" if s["kind"] == "csi" else "hlk-ld2450-periodic-v1",
                 baud=115200 if s["kind"] == "csi" else BAUD,
                 identity_method="boot-banner" if s["kind"] == "csi" else "operator-port-map",
                 csi_header=CSI_HEADER if s["kind"] == "csi" else None)
    return config


def validate_hardware(config):
    validate_config(config)
    if config.get("hardware", {}).get("mapping_approved") is not True:
        raise ValueError("Operator approval of physical device/port mapping required")
    if "REPLACE" in encode(config):
        raise ValueError("Uncommissioned template placeholders remain")
    if config["hardware"].get("channel") != 11:
        raise ValueError("Existing approved CSI channel must remain 11")
    ports = set()
    for s in config["sensors"]:
        if not isinstance(s["port"], str) or not s["port"].startswith("/dev/"):
            raise ValueError("Explicit local serial device path required")
        resolved = str(Path(s["port"]).resolve())
        if resolved in ports:
            raise ValueError("Duplicate serial port")
        ports.add(resolved)
        if not isinstance(s.get("mapping_evidence"), str) or not s["mapping_evidence"].strip():
            raise ValueError("Physical mapping evidence required")
        if s["kind"] == "csi":
            if (s["transport"] != "esp-csi-csv-v1" or s["baud"] != 115200
                    or not re.fullmatch(r"[0-9a-f]{2}(?::[0-9a-f]{2}){5}", s["identity"])
                    or s["identity"] == "1a:00:00:00:00:00"
                    or s["identity_method"] not in ("boot-banner", "operator-port-map")
                    or s.get("csi_header") != CSI_HEADER):
                raise ValueError("Unsupported CSI identity/format/baud")
        elif (s["transport"] != "hlk-ld2450-periodic-v1" or s["baud"] != BAUD
              or s["identity_method"] != "operator-port-map"):
            raise ValueError("Only documented default LD2450 periodic reports are supported")
    return config


class CSIParser:
    def __init__(self, sensor):
        self.sensor = sensor
        self.identity = sensor["identity"] if sensor["identity_method"] == "operator-port-map" else None
        self.buffer = bytearray()
        self.last_raw, self.last_sequence, self.epoch = None, None, 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        if len(self.buffer) > 32768:
            self.buffer.clear()
            raise ValueError("CSI line exceeds bounded buffer")
        reports = []
        while b"\n" in self.buffer:
            line, _, rest = self.buffer.partition(b"\n")
            self.buffer = bytearray(rest)
            text = line.decode("utf-8", errors="strict").strip()
            observed = receiver_mac(text, self.sensor["identity"])
            if observed:
                self.identity = observed
            if text.startswith("type,"):
                if next(csv.reader([text])) != self.sensor["csi_header"]:
                    raise OSError("CSI firmware header mismatch")
            if text.startswith("type_b64,") and text.split(",") != COMPACT_HEADER:
                raise OSError("CSI compact firmware header mismatch")
            if not text.startswith(("CSI_DATA,", "CSI_B64,")):
                continue
            if self.identity is None:
                continue
            if text.startswith("CSI_B64,"):
                point = decode(compact_row(text))
            else:
                fields = next(csv.reader([text]))
                if len(fields) != len(self.sensor["csi_header"]):
                    raise ValueError("CSI column mismatch")
                point = decode(dict(zip(self.sensor["csi_header"], fields)))
            raw = point["device_us"]
            # The deployed ESP-IDF CSI CSV uses %d for uint32_t timestamp.
            # Preserve its exact 32 bits, including the signed half of the cycle.
            if -2**31 <= raw < 0:
                raw += 2**32
            if not 0 <= raw < 2**32 or point["channel"] != 11:
                raise ValueError("Invalid CSI device clock or channel")
            if self.last_raw is not None and raw < self.last_raw:
                if self.last_raw-raw > 2**31:
                    self.epoch += 2**32
                else:
                    raise OSError("CSI device reset; explicit new run required")
            if self.last_sequence is not None and point["id"] < self.last_sequence:
                raise OSError("CSI sequence reset; explicit new run required")
            self.last_raw, self.last_sequence = raw, point["id"]
            reports.append((bytes(line)+b"\n", dict(sequence=point["id"], device_us=self.epoch+raw,
                       values={k: point[k] for k in ("spectrum", "rssi", "channel")})))
        return reports


class HardwareTransport:
    """One reader per port; no writes, reset pulses, retries, or auto-reconnect."""
    def __init__(self, config, on_packet, on_fault, on_raw, serial_factory=None):
        self.config = validate_hardware(config)
        self.on_packet, self.on_fault, self.on_raw = on_packet, on_fault, on_raw
        self.serial_factory = serial_factory
        self.done = threading.Event()
        self.threads = []

    def start(self, allow_hardware_open=False):
        if allow_hardware_open is not True:
            raise ValueError("Hardware opening requires --allow-hardware-open")
        if self.threads or self.done.is_set():
            raise ValueError("Transport cannot restart")
        if self.serial_factory is None:
            import serial
            self.serial_factory = serial.Serial
        for s in self.config["sensors"]:
            thread = threading.Thread(target=self._reader, args=(s,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def _reader(self, sensor):
        port = None
        parser = CSIParser(sensor) if sensor["kind"] == "csi" else LD2450Parser()
        sequence, last_host = 0, None
        opened = time.monotonic()
        last_received = opened
        try:
            port = self.serial_factory(port=None, baudrate=sensor["baud"], timeout=.05,
                                       bytesize=8, parity="N", stopbits=1,
                                       xonxoff=False, rtscts=False, dsrdtr=False, exclusive=True)
            port.dtr = False
            port.rts = False
            port.port = sensor["port"]
            port.open()
            while not self.done.is_set():
                chunk = port.read(1 if sensor["kind"] == "csi" else 30)
                now = time.monotonic_ns()
                if chunk:
                    self.on_raw(sensor["id"], chunk, now)
                    try:
                        before_bad = (parser.bad_frames, parser.discarded_bytes) if sensor["kind"] == "mmwave" else None
                        reports = parser.feed(chunk)
                        if before_bad and (parser.bad_frames, parser.discarded_bytes) != before_bad:
                            self.on_fault(sensor["id"], "LD2450 discarded framing bytes; no checksum available", now, False)
                    except (ValueError, UnicodeError, KeyError) as exc:
                        self.on_fault(sensor["id"], "malformed: "+str(exc), now, False)
                        reports = []
                    for raw, report in reports:
                        if last_host is not None and now <= last_host:
                            self.on_fault(sensor["id"], "coalesced reports lack distinct receipt timestamps", now, False)
                            continue
                        if sensor["kind"] == "mmwave":
                            report = dict(sequence=sequence, device_us=None, values=report,
                                          sequence_origin="host_received_frames", loss_observable=False)
                            sequence += 1
                        packet = dict(report, sensor=sensor["id"], identity=sensor["identity"],
                                      host_ns=now, clock_domain=self.config["clock_domain"],
                                      raw_hex=raw.hex(), transport=sensor["transport"],
                                      identity_method=sensor["identity_method"])
                        validate_packet(packet, self.config)
                        self.on_packet(packet)
                        last_host = now
                        last_received = time.monotonic()
                if time.monotonic()-last_received > (10. if last_host is None else 2.):
                    raise OSError("Startup identity/data timeout" if last_host is None else "Stale stream over 2 s")
        except Exception as exc:
            self.done.set()
            self.on_fault(sensor["id"], str(exc), time.monotonic_ns(), True)
        finally:
            if port is not None:
                port.close()

    def stop(self):
        self.done.set()
        for thread in self.threads:
            thread.join(timeout=3)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("A serial reader did not stop; do not seal recording")
