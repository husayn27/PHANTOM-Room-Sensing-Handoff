"""Integration tests for the multi-link acquisition framework.

All data here is SIMULATED (MockNode streams) for software integration testing
only, per the mission directive: mocked multi-link data never represents
genuine independent multi-link physical measurements and never feeds any
performance claim.
"""
import numpy as np

from phantom_multilink import (GAP_S, LinkGrid, LinkHealth, LinkRecord,
                               NodeRegistry, PacketMatcher, quality_score)


class MockNode:
    """SIMULATED TX/RX pair for integration tests (not a physical measurement)."""

    def __init__(self, tx_id, rx_ids, rate_hz=25.0, loss=0.0, dup=0.0,
                 clock_offset_us=0, seed=0):
        self.tx_id = tx_id
        self.rx_ids = rx_ids
        self.dt_us = 1e6 / rate_hz
        self.loss = loss
        self.dup = dup
        self.offset = clock_offset_us
        self.rng = np.random.RandomState(seed)

    def stream(self, n_packets, host0_ns=1_000_000_000):
        """-> list[LinkRecord] across receivers, interleaved by host time."""
        out = []
        for seq in range(n_packets):
            dev_us = int(seq * self.dt_us)
            for rx in self.rx_ids:
                if self.rng.rand() < self.loss:
                    continue
                jitter = self.rng.randint(0, 3000)
                host_ns = host0_ns + int((dev_us + self.offset) * 1000) + jitter * 1000
                rec = LinkRecord(tx_id=self.tx_id, rx_id=rx, tx_seq=seq,
                                 rx_device_us=dev_us, host_ns=host_ns,
                                 rssi=-55 + int(self.rng.randn() * 3))
                out.append(rec)
                if self.rng.rand() < self.dup:
                    out.append(LinkRecord(**{**rec.__dict__}))
        out.sort(key=lambda r: r.host_ns)
        return out


def registry_t3():
    from phantom_multilink import Node
    return NodeRegistry(nodes=[
        Node(node_id=i, mac=f"aa:00:00:00:00:0{i}", role="trx", position=f"corner{i}")
        for i in range(1, 5)])


def test_registry_links():
    reg = registry_t3()
    assert len(reg.expected_links()) == 12          # 4 trx -> 6 pairs x 2 directions
    assert reg.link_id(1, 2) == "N1->N2"
    reg.save("/tmp/nodes-test.json")
    reg2 = NodeRegistry.load("/tmp/nodes-test.json")
    assert reg2.by_mac["aa:00:00:00:00:01"].node_id == 1


def test_matcher_groups_and_loss():
    rxs = [2, 3, 4]
    m = PacketMatcher(expected_rx=rxs, timeout_s=0.05)
    tx = MockNode(1, rxs, loss=0.2, seed=1)
    recs = tx.stream(200)
    for r in recs:
        m.add(r)
    m.flush()
    loss = m.loss_report()
    assert set(loss) == {(1, 2), (1, 3), (1, 4)}
    for k, v in loss.items():
        assert 0.0 <= v["loss_rate"] <= 1.0
        # packets lost on EVERY receiver leave no matcher trace (global TX loss
        # is tracked separately by the health layer via sequence gaps)
        assert 150 <= v["expected"] <= 200
        assert v["received"] <= v["expected"]
    # grouping correctness: every group has unique rx_ids
    for grp in m.closed_groups:
        assert len({r.rx_id for r in grp.records}) == len(grp.records)


def test_matcher_complete_vs_orphan():
    m = PacketMatcher(expected_rx=[2, 3], timeout_s=0.05)
    base = 1_000_000_000
    m.add(LinkRecord(tx_id=1, rx_id=2, tx_seq=0, rx_device_us=0, host_ns=base, rssi=-50))
    m.add(LinkRecord(tx_id=1, rx_id=3, tx_seq=0, rx_device_us=0, host_ns=base + 1000, rssi=-50))
    m.add(LinkRecord(tx_id=1, rx_id=2, tx_seq=1, rx_device_us=40000, host_ns=base + 40_000_000,
                     rssi=-50))
    m.flush()
    assert m.closed_groups[0].complete
    assert not m.closed_groups[1].complete
    assert len(m.orphans) == 1


def test_duplicates_counted_not_grouped():
    m = PacketMatcher(expected_rx=[2], timeout_s=0.01)
    r = LinkRecord(tx_id=1, rx_id=2, tx_seq=0, rx_device_us=0, host_ns=1_000_000_000, rssi=-50)
    m.add(r)
    m.add(LinkRecord(**{**r.__dict__}))
    m.flush()
    assert m.dups == 1
    assert len(m.closed_groups[0].records) == 1


def test_link_health_report():
    h = LinkHealth()
    tx = MockNode(1, [2, 3], loss=0.1, seed=2)
    for r in tx.stream(400):
        h.add(r)
    rep = h.report()
    e = rep[(1, 2)]
    assert 0.05 < e["loss_rate"] < 0.2
    assert e["achieved_hz"] > 20
    assert quality_score(e) > 0.7
    assert set(rep) == {(1, 2), (1, 3)}


def test_grid_mask_conventions():
    grid = LinkGrid()
    t = np.arange(0, 10_000_000_000, 50_000_000, dtype=np.int64)   # 20 Hz, 10 s
    t = np.concatenate([t[:100], t[110:]])                          # 0.55 s hole
    v = np.random.rand(len(t), 4)
    gt, gv, mask = grid.build(t, v)
    assert gv.shape[0] == mask.shape[0]
    hole = mask[95:112]
    assert not hole.all()           # invalidated region exists around the gap
    assert mask[:90].all()          # intact region fully valid


def test_t1_backward_compatibility():
    """T1 with one RX must reduce to the current two-node semantics: one link,
    one record per tx_seq, no matcher loss."""
    m = PacketMatcher(expected_rx=[2], timeout_s=0.05)
    tx = MockNode(1, [2], loss=0.0, seed=3)
    for r in tx.stream(100):
        m.add(r)
    m.flush()
    rep = m.loss_report()
    assert rep[(1, 2)]["loss_rate"] == 0.0
    assert all(g.complete for g in m.closed_groups)


def test_quality_score_bounds():
    bad = {"loss_rate": 0.5, "dup_rate": 0.2, "first_word_invalid_frac": 0.2,
           "crc_bad_frac": 0.2}
    good = {"loss_rate": 0.0, "dup_rate": 0.0, "first_word_invalid_frac": 0.0,
            "crc_bad_frac": 0.0}
    assert quality_score(good) == 1.0
    assert 0.0 <= quality_score(bad) < 0.3
