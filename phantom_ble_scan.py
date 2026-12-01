#!/usr/bin/env python3
"""phantom-hardware HDI Phase 2: host-side BLE observation path.

The opt-in telemetry path that works day one with no firmware change: the
acquisition laptop scans BLE advertisements; enrolled devices run the
documented advertiser (manufacturer data marker b"PHDI" + enrolled id).
Identity comes from the payload marker ONLY - BLE MACs rotate and are never
stored or used as identity (Phase 17).

Components: payload parsing, an ObservationSink that validates and journals
phantom-hdi-device-obs-v1 records, and HostBleScanner (optional bleak
dependency; clear failure when absent). ESP32-side BLE scanning is the
investigated alternative tracked by the coexistence benchmark.
"""
import json
import os
import threading
import time

from device_registry import ADV_MARKER, DEVICE_IDS, validate_observation

OBSERVER_ID = "host-ble"


def encode_payload(enrolled_id):
    """The bytes an enrolled client advertises (documented for the phone/
    laptop advertiser setup): b'PHDI' + ASCII enrolled id."""
    if enrolled_id not in DEVICE_IDS:
        raise ValueError(f"enrolled_id must be one of {DEVICE_IDS}")
    return ADV_MARKER + enrolled_id.encode("ascii")


def parse_payload(manufacturer_data):
    """Manufacturer data bytes -> enrolled id, or None. Rotation-safe:
    only the payload is inspected, never the MAC."""
    if not manufacturer_data:
        return None
    raw = b"".join(manufacturer_data.values()) \
        if isinstance(manufacturer_data, dict) else bytes(manufacturer_data)
    if not raw.startswith(ADV_MARKER):
        return None
    tail = raw[len(ADV_MARKER):].decode("ascii", errors="ignore").strip("\x00 ")
    return tail if tail in DEVICE_IDS else None


class ObservationSink:
    """Append-only jsonl sink for validated device observations."""

    def __init__(self, path, registry, clock=time.time_ns):
        self.path = path
        self.registry = registry
        self.clock = clock
        self.lock = threading.Lock()
        self.n_written = 0
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def record(self, enrolled_id, rssi, observer_id=OBSERVER_ID, t_ns=None):
        """Validate + journal one observation. Unknown or unenrolled ids are
        dropped silently (uninvolved devices are never persisted)."""
        known = enrolled_id in self.registry.active()
        if not known:
            return False
        rec = {"schema": "phantom-hdi-device-obs-v1",
               "t_ns": int(t_ns if t_ns is not None else self.clock()),
               "observer_id": observer_id, "enrolled_id": enrolled_id,
               "rssi": int(rssi)}
        validate_observation(rec)
        with self.lock:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.n_written += 1
        return True


class HostBleScanner:
    """bleak-based background scanner. Requires `pip install bleak`;
    __init__ fails loudly with guidance when bleak is absent so the setup
    wizard can surface it as a readiness item instead of crashing later."""

    def __init__(self, sink):
        try:
            import bleak  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "HostBleScanner needs the optional 'bleak' dependency "
                "(pip install bleak). Without it, device observation is "
                "unavailable from the host; mark devices unsupported or "
                "install bleak.") from exc
        self.sink = sink
        self._scanner = None
        self._loop = None
        self._thread = None
        self.running = False

    def _on_adv(self, device, adv_data):
        eid = parse_payload(getattr(adv_data, "manufacturer_data", None))
        if eid is not None:
            self.sink.record(eid, getattr(adv_data, "rssi", -100),
                             observer_id=OBSERVER_ID)

    def start(self):
        import asyncio
        from bleak import BleakScanner

        def run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._scanner = BleakScanner(detection_callback=self._on_adv)
            self._loop.run_until_complete(self._scanner.start())
            self.running = True
            while self.running:
                self._loop.run_until_complete(asyncio.sleep(0.2))
            self._loop.run_until_complete(self._scanner.stop())

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)
        return self
