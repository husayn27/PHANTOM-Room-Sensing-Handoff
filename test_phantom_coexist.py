#!/usr/bin/env python3
"""Coexistence bench + BLE observation tests (simulated fixtures only -
marked simulated, never mixed into measurement reports)."""
import json

import pytest

from device_registry import DeviceRegistry
from phantom_ble_scan import ObservationSink, encode_payload, parse_payload
from phantom_coexist_bench import (VERDICT_DEGRADED, VERDICT_INCONCLUSIVE,
                                   VERDICT_OK, compare, phase_stats, run)


def _samples(hzs):
    return [{"t": i * 0.5, "hz": h} for i, h in enumerate(hzs)]


def test_phase_stats_aggregates():
    st = phase_stats(_samples([20.0] * 10 + [None]))
    assert st["hz_mean"] == 20.0 and st["n_valid"] == 10 and st["n_samples"] == 11
    st = phase_stats(_samples([10, 20, 20, 20, 20, 20, 20, 20, 20, 20]))
    assert st["hz_p10"] == 10


def test_compare_verdicts():
    base = {"hz_mean": 20.0}
    assert compare(base, {"hz_mean": 19.6})["verdict"] == VERDICT_OK
    assert compare(base, {"hz_mean": 17.0})["verdict"] == VERDICT_DEGRADED
    assert compare(base, {"hz_mean": 18.9})["verdict"] == VERDICT_DEGRADED  # >5% drop
    assert compare({}, {"hz_mean": 20.0})["verdict"] == VERDICT_INCONCLUSIVE


def test_run_two_phase_with_fake_sampler():
    calls = []

    def fake_sampler(url, dur, clock=None, sleep=None):
        calls.append(url)
        return _samples([20.0] * 8) if len(calls) == 1 else _samples([19.8] * 8)

    rep = run("http://fake", phase_s=1, sampler=fake_sampler)
    assert rep["schema"] == "phantom-hdi-coexist-bench-v1"
    assert rep["kind"] == "MEASUREMENT"
    assert rep["phases"][1]["phase"] == "csi_only_repeat"   # no BLE controller
    assert rep["comparison"]["verdict"] == VERDICT_OK

    class FakeBle:
        def start(self): self.started = True
        def stop(self): self.stopped = True

    rep = run("http://fake", phase_s=1, sampler=fake_sampler,
              ble_controller=FakeBle())
    assert rep["phases"][1]["phase"] == "csi_ble"


def test_payload_roundtrip_and_mac_blindness():
    raw = encode_payload("PHONE-02")
    assert parse_payload(raw) == "PHONE-02"
    assert parse_payload(b"\x00\x11random") is None
    assert parse_payload(None) is None
    assert parse_payload(encode_payload("LAPTOP-03")) == "LAPTOP-03"
    with pytest.raises(ValueError):
        encode_payload("PHONE-09")


def test_observation_sink_privacy(tmp_path):
    reg = DeviceRegistry(str(tmp_path / "dev.json"))
    reg.enroll("PHONE-01", "phone")
    sink = ObservationSink(str(tmp_path / "obs.jsonl"), reg, clock=lambda: 5)
    assert sink.record("PHONE-01", -55) is True
    assert sink.record("LAPTOP-01", -60) is False      # not enrolled: dropped
    assert sink.n_written == 1
    rec = json.loads(open(sink.path).readline())
    assert rec["enrolled_id"] == "PHONE-01"
    assert "mac" not in rec and "address" not in rec    # MAC never persisted
    with pytest.raises(ValueError):
        sink.record("PHONE-01", -500)                   # implausible RSSI
