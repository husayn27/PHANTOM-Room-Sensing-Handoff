#!/usr/bin/env python3
"""HDI device registry tests (no hardware, no real device data)."""
import json

import pytest

from device_registry import (DeviceRegistry, compatibility_check_protocol,
                             interval_masks, validate_observation)


def _reg(tmp_path):
    return DeviceRegistry(str(tmp_path / "devices.json"), clock=lambda: 1000.0)


def test_enroll_and_persist(tmp_path):
    r = _reg(tmp_path)
    d = r.enroll("PHONE-01", "phone", consent=True)
    assert d["compat_status"] == "unknown" and d["telemetry_method"] == "none"
    r2 = _reg(tmp_path)  # reload from disk
    assert "PHONE-01" in r2.active()
    assert r2.state()["n_enrolled"] == 1


def test_enroll_validation(tmp_path):
    r = _reg(tmp_path)
    with pytest.raises(ValueError):
        r.enroll("PHONE-09", "phone")
    with pytest.raises(ValueError):
        r.enroll("PHONE-01", "laptop")        # type/id mismatch
    with pytest.raises(ValueError):
        r.enroll("LAPTOP-01", "laptop", consent=False)  # consent required
    r.enroll("PHONE-01", "phone")
    with pytest.raises(ValueError):
        r.enroll("PHONE-01", "phone")          # duplicate


def test_compatibility_and_supported(tmp_path):
    r = _reg(tmp_path)
    r.enroll("PHONE-01", "phone")
    r.enroll("LAPTOP-02", "laptop")
    r.set_compatibility("PHONE-01", "supported", method="ble_adv",
                        detail={"rate_hz": 3.7})
    r.set_compatibility("LAPTOP-02", "unsupported", method="none",
                        detail={"reason": "no stable advertiser"})
    assert set(r.supported()) == {"PHONE-01"}
    with pytest.raises(ValueError):
        r.set_compatibility("PHONE-01", "bogus")
    assert r.active()["LAPTOP-02"]["compat_status"] == "unsupported"


def test_unenroll_tombstones(tmp_path):
    r = _reg(tmp_path)
    r.enroll("PHONE-01", "phone")
    r.set_compatibility("PHONE-01", "supported", method="ble_adv")
    r.unenroll("PHONE-01")
    assert r.state()["n_enrolled"] == 0
    assert r.supported() == {}
    assert r.devices["PHONE-01"]["unenrolled"] is True  # auditable record


def test_observation_validation_and_masks():
    good = {"t_ns": 1_000_000_000, "observer_id": "N2",
            "enrolled_id": "PHONE-01", "rssi": -62}
    assert validate_observation(good) is good
    with pytest.raises(ValueError):
        validate_observation({"t_ns": 1})
    with pytest.raises(ValueError):
        validate_observation(dict(good, rssi=-200))
    with pytest.raises(ValueError):
        validate_observation(dict(good, enrolled_id="PHONE-07"))
    obs = [dict(good, t_ns=1_000_000_000 + i * 2_000_000_000)
           for i in range(5)]  # every 2 s for 10 s
    out = interval_masks(obs, ["PHONE-01", "LAPTOP-01"],
                         1_000_000_000, 11_000_000_000, interval_s=1.0)
    assert out["PHONE-01"]["coverage"] == 0.5
    assert out["LAPTOP-01"]["coverage"] == 0.0
    assert out["LAPTOP-01"]["quality"] == 0.0
    assert out["PHONE-01"]["schema"] == "phantom-hdi-device-obs-v1"


def test_compat_protocol_documented():
    p = compatibility_check_protocol()
    assert p["schema"] == "phantom-hdi-compat-check-v1"
    assert len(p["steps"]) == 3
    assert "unsupported" in p["outcomes"]
