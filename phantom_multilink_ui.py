#!/usr/bin/env python3
"""phantom-hardware NEW-I: studio multilink panel provider.

Builds the JSON snapshot for the /multilink studio page: four-node topology,
per-link health and quality, drift alarms, and an explicit data-kind banner
(live / replay / simulated / none) mirroring the app's input_source
conventions (LIVE_HARDWARE / REPLAY / SIMULATED_LIVE). The provider never
fabricates link data: without a registry or health feed it reports
available=False and the panel shows "Phase-10 pending".
"""
import json
import time

from phantom_multilink import NodeRegistry, quality_score

SCHEMA = "phantom-multilink-ui-v1"

# health -> display status thresholds (declared; MEASURE-calibrated in Phase-10)
RATE_WARN_FRAC = 0.7   # achieved < 70% of target -> warn
QUALITY_WARN = 0.6
QUALITY_BAD = 0.3

TOPOLOGY_PHASE = {(1, 3): "T1", (2, 2): "T2", (4, 4): "T3"}


def topology_phase(registry):
    n_tx = len(registry.tx_nodes())
    n_rx = len(registry.rx_nodes())
    return TOPOLOGY_PHASE.get((n_tx, n_rx), f"custom-{n_tx}tx-{n_rx}rx")


def link_status(health_entry, target_hz=None):
    """Declared status mapping: ok / warn / bad from quality + rate."""
    q = quality_score(health_entry)
    rate_ok = True
    if target_hz:
        rate_ok = health_entry.get("achieved_hz", 0.0) >= RATE_WARN_FRAC * target_hz
    if q < QUALITY_BAD or health_entry.get("loss_rate", 0.0) > 0.5:
        status = "bad"
    elif q < QUALITY_WARN or not rate_ok:
        status = "warn"
    else:
        status = "ok"
    return {"quality": q, "status": status}


class MultilinkProvider:
    """registry_path: NodeRegistry JSON (None -> unavailable).
    health_fn: callable -> LinkHealth.report() dict (None -> no live feed).
    watcher: RepositionWatcher or None. target_hz per topology from NEW-A."""

    TARGET_HZ = {"T1": 100.0, "T2": 50.0, "T3": 25.0}

    def __init__(self, registry_path=None, health_fn=None, watcher=None,
                 room_xy=None, clock=None):
        self.registry_path = registry_path
        self.health_fn = health_fn
        self.watcher = watcher
        self.room_xy = room_xy or {}
        self.clock = clock or time.time
        self._registry = None
        self._registry_mtime = None

    def _load_registry(self):
        if not self.registry_path:
            return None
        try:
            import os
            mtime = os.path.getmtime(self.registry_path)
            if self._registry is None or mtime != self._registry_mtime:
                self._registry = NodeRegistry.load(self.registry_path)
                self._registry_mtime = mtime
            return self._registry
        except Exception:
            return None

    def snapshot(self, input_source="REPLAY", is_simulated=False):
        """input_source: app's LIVE_HARDWARE / REPLAY / SIMULATED_LIVE."""
        reg = self._load_registry()
        data_kind = {"LIVE_HARDWARE": "live",
                     "REPLAY": "replay",
                     "SIMULATED_LIVE": "simulated"}.get(input_source, "unknown")
        base = {"schema": SCHEMA, "ts": self.clock(),
                "data_kind": data_kind, "is_simulated": bool(is_simulated)}
        if reg is None:
            return dict(base, available=False,
                        note="No four-node registry configured - Phase-10 pending")
        phase = topology_phase(reg)
        health = {}
        if self.health_fn is not None:
            try:
                health = self.health_fn() or {}
            except Exception:
                health = {}
        target = self.TARGET_HZ.get(phase)
        links = []
        for tx, rx in reg.expected_links():
            lid = reg.link_id(tx, rx)
            h = health.get((tx, rx)) or health.get(lid) or \
                health.get(f"{tx},{rx}") or health.get(str((tx, rx)))
            entry = {"link_id": lid, "tx": tx, "rx": rx, "present": h is not None}
            if h is not None:
                entry.update(h)
                entry.update(link_status(h, target_hz=target))
            links.append(entry)
        alarms = []
        if self.watcher is not None:
            for lid, s in self.watcher.status().items():
                if s.get("alarmed"):
                    alarms.append({"link": lid, "kind": "reposition_drift"})
        nodes = [{"node_id": n.node_id, "role": n.role, "position": n.position,
                  "xy": self.room_xy.get(n.node_id)}
                 for n in reg.nodes.values()]
        return dict(base, available=True, topology=phase, target_hz=target,
                    nodes=nodes, links=links, alarms=alarms,
                    n_links=len(links),
                    n_present=sum(1 for l in links if l["present"]))


def load_provider_from_app(app, registry_path=None, health_fn=None,
                           watcher=None, room=None):
    """Wire the provider to an app instance (called once from phantom_app)."""
    return MultilinkProvider(registry_path=registry_path, health_fn=health_fn,
                             watcher=watcher, room_xy=room)
