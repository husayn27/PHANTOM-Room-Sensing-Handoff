"""PHANTOM multi-link acquisition framework (design: docs/PHANTOM_MULTILINK_ARCHITECTURE.md).

Generalizes the two-node collector path to an arbitrary set of sensing nodes
and directional links. Host-side only; no firmware here. All quantities that
depend on physical hardware are inputs, never fabricated: the MockNode in
test_phantom_multilink.py produces SIMULATED streams for integration tests,
clearly marked as such.

Core pieces:
- NodeRegistry: node_id <-> factory MAC <-> role/position tag (JSON).
- LinkRecord: one CSI measurement on one directional link.
- PacketMatcher: sequence-keyed grouping of records that share a transmission
  ((tx_id, tx_seq) heard by several receivers = one synchronized event).
- LinkHealth: per-link rate/loss/duplicate/RSSI/quality accounting.
- LinkGrid: per-link uniform time grid with the Ph2 mask conventions
  (gaps > 0.5 s are invalid, never interpolated into measured content).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np

SCHEMA = "phantom-multilink-v1"
LINK_FS = 20.0            # per-link grid rate (Hz); matches single-link FS
GAP_S = 0.5               # mask convention: gaps longer than this are invalid


# ---------------------------------------------------------------- registry
@dataclass
class Node:
    node_id: int            # 1..4
    mac: str                # factory MAC "aa:bb:..."
    role: str               # "tx", "rx", "trx"
    position: str = ""      # free-form room-geometry tag (NEW-E)


class NodeRegistry:
    def __init__(self, nodes):
        self.nodes = {n.node_id: n for n in nodes}
        self.by_mac = {n.mac.lower(): n for n in nodes}

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls([Node(**n) for n in d["nodes"]])

    def save(self, path):
        json.dump({"schema": SCHEMA,
                   "nodes": [asdict(n) for n in self.nodes.values()]},
                  open(path, "w"), indent=1)

    def link_id(self, tx_id, rx_id):
        return f"N{tx_id}->N{rx_id}"

    def tx_nodes(self):
        return [n.node_id for n in self.nodes.values() if n.role in ("tx", "trx")]

    def rx_nodes(self):
        return [n.node_id for n in self.nodes.values() if n.role in ("rx", "trx")]

    def expected_links(self):
        return [(t, r) for t in self.tx_nodes() for r in self.rx_nodes() if t != r]


# ---------------------------------------------------------------- records
@dataclass
class LinkRecord:
    """One CSI measurement on one directional link (per the directive schema)."""
    tx_id: int
    rx_id: int
    tx_seq: int             # transmitter packet sequence number (payload offset 15)
    rx_device_us: int       # receiver-local timestamp (µs)
    host_ns: int            # collector receipt time
    rssi: int
    amp: np.ndarray = None        # complex I/Q magnitude per carrier (optional)
    iq: np.ndarray = None         # complex64 I/Q per carrier (optional)
    phase_ok: bool = False        # same-device inter-carrier reference available
    channel: int = 11
    mcs: int = 0
    noise_floor: int = 0
    first_word_invalid: bool = False
    crc_ok: bool = True

    @property
    def link(self):
        return (self.tx_id, self.rx_id)


# ---------------------------------------------------------------- matcher
@dataclass
class MatchGroup:
    key: tuple                      # (tx_id, tx_seq)
    records: list = field(default_factory=list)
    closed: bool = False
    complete: bool = False          # heard by every expected RX


class PacketMatcher:
    """Groups LinkRecords by (tx_id, tx_seq). Time never enters grouping:
    correctness comes from the shared sequence number, so clock error only
    shifts display timelines, not group membership."""

    def __init__(self, expected_rx, timeout_s=0.5):
        self.expected_rx = set(expected_rx)
        self.timeout_s = timeout_s
        self.open: dict[tuple, MatchGroup] = {}
        self.closed_groups: list[MatchGroup] = []
        self.orphans: list[LinkRecord] = []
        self.dups = 0

    def add(self, rec: LinkRecord):
        key = (rec.tx_id, rec.tx_seq)
        grp = self.open.get(key)
        if grp is None:
            grp = MatchGroup(key=key)
            self.open[key] = grp
        elif any(r.rx_id == rec.rx_id for r in grp.records):
            self.dups += 1
            return
        grp.records.append(rec)
        if set(r.rx_id for r in grp.records) >= self.expected_rx:
            grp.complete = True
        self._sweep(rec.host_ns)

    def _sweep(self, now_ns):
        stale = [k for k, grp in self.open.items()
                 if (now_ns - max(r.host_ns for r in grp.records)) > self.timeout_s * 1e9]
        for k in stale:
            grp = self.open.pop(k)
            grp.closed = True
            self.closed_groups.append(grp)
            if not grp.complete:
                self.orphans.extend(grp.records)

    def flush(self):
        for k in list(self.open):
            grp = self.open.pop(k)
            grp.closed = True
            self.closed_groups.append(grp)
            if not grp.complete:
                self.orphans.extend(grp.records)

    def loss_report(self):
        """Per-link: expected vs observed group membership."""
        per_link = {}
        for grp in self.closed_groups:
            heard = {r.rx_id for r in grp.records}
            for rx in self.expected_rx:
                k = (grp.key[0], rx)
                a, b = per_link.get(k, (0, 0))
                per_link[k] = (a + (1 if rx in heard else 0), b + 1)
        return {k: {"received": a, "expected": b,
                    "loss_rate": round(1 - a / b, 4) if b else None}
                for k, (a, b) in sorted(per_link.items())}


# ---------------------------------------------------------------- link health
class LinkHealth:
    """Per-link streaming health: achieved rate, gaps, dups, RSSI, quality."""

    def __init__(self):
        self.stats = {}

    def add(self, rec: LinkRecord):
        s = self.stats.setdefault(rec.link, {
            "n": 0, "gaps": 0, "dups": 0, "last_seq": None,
            "rssi": [], "first_word_invalid": 0, "crc_bad": 0,
            "t_first": None, "t_last": None})
        s["n"] += 1
        if s["last_seq"] is not None:
            gap = rec.tx_seq - s["last_seq"]
            if gap > 1:
                s["gaps"] += int(gap - 1)
            elif gap <= 0:
                s["dups"] += 1
        s["last_seq"] = max(rec.tx_seq, s["last_seq"] or rec.tx_seq)
        s["rssi"].append(rec.rssi)
        s["first_word_invalid"] += bool(rec.first_word_invalid)
        s["crc_bad"] += not rec.crc_ok
        t = rec.host_ns / 1e9
        s["t_first"] = t if s["t_first"] is None else min(t, s["t_first"])
        s["t_last"] = t if s["t_last"] is None else max(t, s["t_last"])

    def report(self):
        out = {}
        for link, s in sorted(self.stats.items()):
            dur = max(1e-9, (s["t_last"] or 0) - (s["t_first"] or 0))
            total_expected = s["n"] + s["gaps"]
            rssi = np.asarray(s["rssi"], dtype=float)
            out[link] = {
                "packets": s["n"],
                "achieved_hz": round(s["n"] / dur, 2),
                "loss_rate": round(s["gaps"] / total_expected, 4) if total_expected else 0.0,
                "dup_rate": round(s["dups"] / max(1, s["n"]), 4),
                "rssi_mean": round(float(rssi.mean()), 1),
                "rssi_p10": round(float(np.percentile(rssi, 10)), 1),
                "first_word_invalid_frac": round(s["first_word_invalid"] / max(1, s["n"]), 4),
                "crc_bad_frac": round(s["crc_bad"] / max(1, s["n"]), 4),
            }
        return out


# ---------------------------------------------------------------- per-link grids
class LinkGrid:
    """Uniform time grid per link, Ph2 mask conventions."""

    def __init__(self, fs=LINK_FS, gap_s=GAP_S):
        self.fs = fs
        self.gap_s = gap_s

    def build(self, t_ns, values):
        """t_ns: timestamps (any consistent clock, sorted); values: (n, d).
        -> (grid_t, grid_v, mask); NaN where invalid (gaps > gap_s)."""
        t_ns = np.asarray(t_ns, dtype=np.int64)
        values = np.asarray(values)
        n = int((t_ns[-1] - t_ns[0]) / 1e9 * self.fs)
        if n < 2:
            return None, None, None
        grid = t_ns[0] + np.arange(n) * (1e9 / self.fs)
        cols = [np.interp(grid, t_ns, values[:, j].astype(float))
                for j in range(values.shape[1])]
        gv = np.stack(cols, axis=1)
        mask = np.ones(n, bool)
        gaps = np.where(np.diff(t_ns) > self.gap_s * 1e9)[0]
        for g in gaps:
            a = int((t_ns[g] - t_ns[0]) / 1e9 * self.fs)
            b = int((t_ns[g + 1] - t_ns[0]) / 1e9 * self.fs)
            mask[max(0, a - 1):min(n, b + 1)] = False
        return grid, gv, mask


def quality_score(health_entry):
    """0..1 link quality from a LinkHealth.report() entry; simple, declared,
    monotone in loss/dups/invalid records. Calibrated against MEASURE items
    during the Phase-10 protocol."""
    h = health_entry
    score = 1.0
    score -= min(0.6, h["loss_rate"] * 2.0)
    score -= min(0.2, h["dup_rate"] * 2.0)
    score -= min(0.1, h["first_word_invalid_frac"])
    score -= min(0.1, h["crc_bad_frac"])
    return round(max(0.0, score), 3)
