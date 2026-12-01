#!/usr/bin/env python3
"""NEW-I provider tests. SIMULATED registry/health only."""
import json

from phantom_multilink_ui import (MultilinkProvider, link_status,
                                  topology_phase)
from phantom_multilink import NodeRegistry


def _registry(tmp_path, roles=("trx", "trx", "trx", "trx")):
    nodes = [{"node_id": i + 1, "mac": f"aa:bb:cc:00:00:0{i + 1}",
              "role": r, "position": ""} for i, r in enumerate(roles)]
    p = tmp_path / "registry.json"
    p.write_text(json.dumps({"schema": "phantom-multilink-registry-v1",
                             "nodes": nodes}))
    return str(p)


def _health(tx, rx, hz, loss=0.0):
    return {(tx, rx): {"packets": 100, "achieved_hz": hz, "loss_rate": loss,
                       "dup_rate": 0.0, "rssi_mean": -55.0, "rssi_p10": -60.0,
                       "first_word_invalid_frac": 0.0, "crc_bad_frac": 0.0}}


def test_topology_phases(tmp_path):
    for roles, phase in ((("tx", "rx", "rx", "rx"), "T1"),
                         (("tx", "tx", "rx", "rx"), "T2"),
                         (("trx",) * 4, "T3")):
        reg = NodeRegistry.load(_registry(tmp_path, roles))
        assert topology_phase(reg) == phase


def test_snapshot_full_t3(tmp_path):
    health = {}
    for tx in (1, 2, 3, 4):
        for rx in (1, 2, 3, 4):
            if tx != rx:
                health.update(_health(tx, rx, 25.0))
    prov = MultilinkProvider(registry_path=_registry(tmp_path),
                             health_fn=lambda: health,
                             room_xy={1: (0, 0), 2: (6, 0), 3: (0, 8),
                                      4: (6, 8)})
    snap = prov.snapshot(input_source="LIVE_HARDWARE", is_simulated=False)
    assert snap["available"] and snap["topology"] == "T3"
    assert snap["n_links"] == 12 and snap["n_present"] == 12
    assert snap["data_kind"] == "live" and not snap["is_simulated"]
    assert all(l["status"] == "ok" for l in snap["links"])
    assert snap["nodes"][3]["xy"] == (6, 8)
    assert snap["target_hz"] == 25.0


def test_snapshot_degraded_and_missing_links(tmp_path):
    health = _health(1, 2, 25.0, loss=0.6)          # bad
    health.update(_health(1, 3, 10.0))              # rate warn (T3 target 25)
    prov = MultilinkProvider(registry_path=_registry(tmp_path),
                             health_fn=lambda: health)
    snap = prov.snapshot()
    by_id = {l["link_id"]: l for l in snap["links"]}
    assert by_id["N1->N2"]["status"] == "bad"
    assert by_id["N1->N3"]["status"] == "warn"
    assert not by_id["N2->N1"]["present"]           # no health data -> absent
    assert snap["n_present"] == 2
    assert snap["data_kind"] == "replay"            # default input_source


def test_unavailable_without_registry():
    prov = MultilinkProvider(registry_path=None)
    snap = prov.snapshot(input_source="SIMULATED_LIVE", is_simulated=True)
    assert snap["available"] is False
    assert snap["data_kind"] == "simulated" and snap["is_simulated"]
    assert "Phase-10" in snap["note"]


def test_link_status_thresholds():
    base = {"achieved_hz": 25.0, "loss_rate": 0.0, "dup_rate": 0.0,
            "first_word_invalid_frac": 0.0, "crc_bad_frac": 0.0}
    assert link_status(dict(base), target_hz=25.0)["status"] == "ok"
    assert link_status(dict(base, loss_rate=0.3),   # quality 0.4 -> warn
                       target_hz=25.0)["status"] == "warn"
    assert link_status(dict(base, loss_rate=0.6),
                       target_hz=25.0)["status"] == "bad"
    assert link_status(dict(base, achieved_hz=10.0),
                       target_hz=25.0)["status"] == "warn"


def test_registry_hot_reload(tmp_path):
    path = _registry(tmp_path, roles=("tx", "rx", "rx", "rx"))
    prov = MultilinkProvider(registry_path=path)
    assert prov.snapshot()["topology"] == "T1"
    import os, time
    time.sleep(0.01)
    _registry(tmp_path)  # rewrite as T3 (same path)
    os.utime(path, (time.time() + 1, time.time() + 1))
    assert prov.snapshot()["topology"] == "T3"
