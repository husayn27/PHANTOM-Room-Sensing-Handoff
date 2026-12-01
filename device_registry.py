#!/usr/bin/env python3
"""phantom-hardware HDI Phase 2+17: enrolled device registry.

Opt-in device enrollment for the Human & Device Intelligence studio.
Privacy design (binding):
- Pseudonymous enrolled IDs (PHONE-01..03, LAPTOP-01..03) chosen at
  enrollment; the registry never stores names, MAC addresses as identity, or
  any personal data. BLE MACs rotate and are explicitly NOT used as identity:
  identity comes from an opt-in advertised payload marker (manufacturer data
  "PHDI" + enrolled id) that only our enrolled clients emit.
- Device TYPE (phone/laptop) is operator-supplied enrollment metadata, never
  model-inferred. Code and docs must not claim type inference.
- Unenroll removes the device; delete_data removes its observations. Both are
  explicit controls (Phase 17).
- No identity correlation: a device id must never be used to infer which
  PERSON carries it (docs/PRIVACY.md).

Compatibility model: enrollment records a compatibility check result -
unknown -> checking -> supported | unsupported, with the chosen telemetry
method (ble_adv | wifi_client | none). Ordinary devices are NOT assumed to
advertise stable identifiers; unsupported is a first-class, honest outcome.

Measurement schema (phantom-hdi-device-obs-v1): observations arrive from
observers (host-ble or ESP32 nodes N1..N4) as
{t_ns, observer_id, enrolled_id, rssi, payload_ok} and are aggregated into
per-interval presence + missing-observation masks + quality. Predictions
(presence/zone/motion) are computed by separate estimators; this module owns
enrollment and observation bookkeeping only.
"""
import json
import os
import re
import threading
import time

SCHEMA = "phantom-hdi-device-registry-v1"
OBS_SCHEMA = "phantom-hdi-device-obs-v1"

DEVICE_IDS = ("PHONE-01", "PHONE-02", "PHONE-03",
              "LAPTOP-01", "LAPTOP-02", "LAPTOP-03")
DEVICE_TYPES = ("phone", "laptop")
TELEMETRY_METHODS = ("ble_adv", "wifi_client", "none")
COMPAT_STATES = ("unknown", "checking", "supported", "unsupported")

# opt-in advertising payload marker (BLE manufacturer data prefix).
# BLE company identifier 0xFFFF is reserved for internal/testing use - the
# physical protocol document must assign a final value before acquisition
# (MEASURE/PROCUREMENT item, flagged).
ADV_MARKER = b"PHDI"
BLE_COMPANY_ID_PLACEHOLDER = 0xFFFF

_ID_RE = re.compile(r"^(PHONE|LAPTOP)-0[123]$")


class DeviceRegistry:
    """Thread-safe JSON-persisted registry. One file per deployment."""

    def __init__(self, path, clock=time.time):
        self.path = path
        self.clock = clock
        self.lock = threading.RLock()
        self.devices = {}
        self._load()

    # ---------------------------------------------------------- persistence
    def _load(self):
        if os.path.exists(self.path):
            with open(self.path) as fh:
                d = json.load(fh)
            if d.get("schema") != SCHEMA:
                raise ValueError(f"unsupported registry schema {d.get('schema')}")
            self.devices = d.get("devices", {})

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"schema": SCHEMA, "devices": self.devices}, fh, indent=1)
        os.replace(tmp, self.path)

    # ---------------------------------------------------------- enrollment
    def enroll(self, device_id, device_type, consent=True, notes=""):
        with self.lock:
            if not _ID_RE.match(device_id or ""):
                raise ValueError(f"device_id must be one of {DEVICE_IDS}")
            if device_type not in DEVICE_TYPES:
                raise ValueError(f"device_type must be one of {DEVICE_TYPES}")
            expected = "phone" if device_id.startswith("PHONE") else "laptop"
            if device_type != expected:
                raise ValueError(f"{device_id} must be type {expected}")
            if not consent:
                raise ValueError("enrollment requires explicit consent")
            if device_id in self.devices:
                raise ValueError(f"{device_id} already enrolled")
            self.devices[device_id] = {
                "device_id": device_id,
                "device_type": device_type,       # operator-supplied, never inferred
                "consent": True,
                "enrolled_at": self.clock(),
                "compat_status": "unknown",
                "telemetry_method": "none",
                "compat_detail": {},
                "notes": notes,
                "unenrolled": False,
            }
            self._save()
            return dict(self.devices[device_id])

    def set_compatibility(self, device_id, status, method=None, detail=None):
        with self.lock:
            d = self._get(device_id)
            if status not in COMPAT_STATES:
                raise ValueError(f"status must be one of {COMPAT_STATES}")
            d["compat_status"] = status
            if method is not None:
                if method not in TELEMETRY_METHODS:
                    raise ValueError(f"method must be one of {TELEMETRY_METHODS}")
                d["telemetry_method"] = method
            if detail:
                d["compat_detail"].update(detail)
                d["compat_detail"]["checked_at"] = self.clock()
            self._save()
            return dict(d)

    def unenroll(self, device_id):
        """Phase 17 control: explicit unenrollment. Observations are NOT
        deleted here (call delete_data); the record is tombstoned so the
        journal of what was collected remains auditable."""
        with self.lock:
            d = self._get(device_id)
            d["unenrolled"] = True
            d["unenrolled_at"] = self.clock()
            d["telemetry_method"] = "none"
            self._save()
            return dict(d)

    def _get(self, device_id):
        d = self.devices.get(device_id)
        if d is None:
            raise ValueError(f"unknown device {device_id}")
        return d

    # ---------------------------------------------------------- views
    def active(self):
        with self.lock:
            return {k: dict(v) for k, v in self.devices.items()
                    if not v.get("unenrolled")}

    def supported(self):
        return {k: v for k, v in self.active().items()
                if v["compat_status"] == "supported"
                and v["telemetry_method"] != "none"}

    def state(self):
        with self.lock:
            devs = {k: dict(v) for k, v in self.devices.items()}
            return {"schema": SCHEMA, "devices": devs,
                    "n_enrolled": sum(1 for v in devs.values()
                                      if not v.get("unenrolled")),
                    "n_supported": len(self.supported()),
                    "expected_ids": list(DEVICE_IDS)}


def compatibility_check_protocol():
    """The declared enrollment-time compatibility procedure (host executes
    the steps; results are recorded via set_compatibility). Returned as data
    so the workspace renders it and docs stay in sync."""
    return {
        "schema": "phantom-hdi-compat-check-v1",
        "steps": [
            {"id": "advertise", "actor": "device",
             "instruction": ("Start the opt-in advertiser (BLE manufacturer "
                             "data marker PHDI + enrolled id, ~4 Hz) or the "
                             "Wi-Fi telemetry client pointed at the host."),
             "pass": "host observer sees the enrolled id"},
            {"id": "stability", "actor": "host", "duration_s": 120,
             "instruction": ("Observe advertisements for 2 minutes; measure "
                             "observation rate and payload stability. BLE MAC "
                             "rotation is expected and irrelevant - identity "
                             "is the payload marker."),
             "pass": ">=1 observation/s median and payload marker intact"},
            {"id": "spatial", "actor": "host", "duration_s": 60,
             "instruction": ("Walk the device through two zones; check that "
                             "per-observer RSSI ordering changes plausibly."),
             "pass": "RSSI varies across zones (no fixed value)"},
        ],
        "outcomes": {
            "supported": "all steps pass -> telemetry_method ble_adv or wifi_client",
            "unsupported": ("any step fails -> telemetry_method none; the "
                            "device is excluded from device trials and that "
                            "is recorded, not worked around"),
        },
        "notes": [
            "Ordinary devices do NOT continuously advertise stable identifiers; "
            "the opt-in advertiser exists precisely because of that.",
            "BLE MAC rotation: never key identity on the MAC.",
            "If the acquisition host laptop is also LAPTOP-0x, its location is "
            "FIXED at the host desk; it is not a movable experimental device "
            "during its host duties.",
        ],
    }


# ---------------------------------------------------------- observations
def validate_observation(rec):
    """phantom-hdi-device-obs-v1 record validator."""
    for k in ("t_ns", "observer_id", "enrolled_id", "rssi"):
        if k not in rec:
            raise ValueError(f"observation missing {k}")
    if not _ID_RE.match(rec["enrolled_id"]):
        raise ValueError(f"bad enrolled_id {rec['enrolled_id']}")
    if not (-110 <= rec["rssi"] <= 0):
        raise ValueError("rssi out of plausible range")
    return rec


def interval_masks(observations, enrolled_ids, t0_ns, t1_ns, interval_s=1.0,
                   min_rate_hz=0.5):
    """Per-device missing-observation mask over [t0, t1): expected intervals
    vs intervals with >=1 observation. Returns presence mask, coverage
    fraction and a 0..1 quality per device (coverage x rate-adequacy)."""
    n = max(1, int((t1_ns - t0_ns) / (interval_s * 1e9)))
    seen = {d: [0] * n for d in enrolled_ids}
    for rec in observations:
        d = rec["enrolled_id"]
        if d not in seen:
            continue
        i = int((rec["t_ns"] - t0_ns) / (interval_s * 1e9))
        if 0 <= i < n:
            seen[d][i] += 1
    out = {}
    for d in enrolled_ids:
        obs = seen[d]
        mask = [c > 0 for c in obs]
        coverage = sum(mask) / n
        rate = sum(obs) / max(1e-9, (t1_ns - t0_ns) / 1e9)
        quality = round(coverage * min(1.0, rate / min_rate_hz), 3)
        out[d] = {"mask": mask, "coverage": round(coverage, 3),
                  "rate_hz": round(rate, 3), "quality": quality,
                  "schema": OBS_SCHEMA}
    return out
