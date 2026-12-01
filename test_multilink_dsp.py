#!/usr/bin/env python3
"""NEW-C tests. All streams are SIMULATED (synthetic CSI), never measured data;
they validate mechanics only and support no performance claim."""
import numpy as np

from multilink_dsp import (CrossLinkAssembler, align_windows, link_windows,
                           qualities_from_health, win_l2)
from phantom_multilink import LinkGrid, LinkRecord


def rec(tx, rx, seq, t_ns, amp, rssi=-60):
    return LinkRecord(tx_id=tx, rx_id=rx, tx_seq=seq, rx_device_us=t_ns // 1000,
                      host_ns=t_ns, rssi=rssi, amp=np.asarray(amp, dtype=float))


def test_win_l2_gain_invariance():
    a = np.random.RandomState(0).rand(20, 56) + 0.1
    g = np.random.RandomState(1).uniform(0.5, 100.0, size=(20, 1))
    assert np.allclose(win_l2(a), win_l2(g * a))
    assert np.allclose(np.linalg.norm(win_l2(a), axis=1), 1.0)
    assert np.allclose(win_l2(np.zeros((2, 56))), 0.0)  # zero rows safe


def test_link_windows_mask_and_coverage():
    grid = LinkGrid(fs=50, gap_s=0.1)
    n_c = 56
    recs = []
    t = 1_000_000_000
    for i in range(100):
        t += 20_000_000  # 50 Hz
        if 40 <= i < 60:  # 0.4 s gap -> masked out
            continue
        recs.append(rec(1, 2, i, t, np.full(n_c, 1.0 + i * 0.001)))
    ws, starts, cover = link_windows(recs, grid, n_samples=25, hop=25)
    assert ws.shape[1:] == (25, n_c)
    assert len(ws) >= 1
    assert np.all(cover >= 0.9)
    # windows spanning the gap are excluded: max window end before gap or
    # min start after gap (gap begins ~ t0 + 40*20ms)
    gap_t = 1_000_000_000 + 40 * 20_000_000
    for s, w in zip(starts, ws):
        assert s + 25 * 20_000_000 <= gap_t + 30_000_000 or s > gap_t


def test_align_windows_tolerance_and_uniqueness():
    rng = np.random.RandomState(2)
    base = 1_000_000_000
    by_link = {}
    for link in ((1, 2), (1, 3), (2, 3)):
        ws = rng.rand(5, 10, 56)
        starts = base + np.arange(5) * 1_000_000_000 + rng.randint(0, 5_000_000, 5)
        cover = np.ones(5)
        by_link[link] = (ws, starts.astype(np.int64), cover)
    # drop link (2,3) window 2 entirely
    ws, st, cv = by_link[(2, 3)]
    by_link[(2, 3)] = (np.delete(ws, 2, axis=0), np.delete(st, 2), np.delete(cv, 2))
    groups = align_windows(by_link, tol_ns=10_000_000)
    assert len(groups) == 5
    for gi, grp in enumerate(groups):
        if gi == 2:
            assert set(grp.windows) == {(1, 2), (1, 3)}
        else:
            assert set(grp.windows) == {(1, 2), (1, 3), (2, 3)}
    # each window used at most once per link across groups
    seen = {(l, id(w[0])) for g in groups for l, w in g.windows.items()}
    assert len(seen) == sum(len(g.windows) for g in groups)


def test_assembler_fixed_dim_missing_links():
    links = ["N1->N2", "N1->N3", "N2->N3", "N2->N4"]
    asm = CrossLinkAssembler(links, feat_dim=8)
    assert asm.dim == 4 * 8 + 3 * 4
    rng = np.random.RandomState(3)
    full = {l: rng.rand(8) for l in links}
    v1 = asm.assemble(full)
    v2 = asm.assemble({links[0]: full[links[0]], links[2]: full[links[2]]})
    assert v1.shape == v2.shape == (asm.dim,)
    # mask block
    assert np.allclose(v1[32:36], 1.0)
    assert np.allclose(v2[32:36], [1, 0, 1, 0])
    # with one present link: wmean == the vector itself, wstd == 0
    v3 = asm.assemble({links[1]: full[links[1]]})
    assert np.allclose(v3[:8], full[links[1]])
    assert np.allclose(v3[8:16], 0.0)
    # weighted mean correctness with qualities
    q = {links[0]: 1.0, links[1]: 0.0}  # second link zero-weight -> ignored in mean
    v4 = asm.assemble({links[0]: full[links[0]], links[1]: full[links[1]]}, quality=q)
    assert np.allclose(v4[:8], full[links[0]])
    # dominant one-hot = largest energy present link
    big = np.zeros(8)
    big[0] = 5.0
    v5 = asm.assemble({links[0]: full[links[0]], links[3]: big})
    assert v5[32 + 8 + 3] == 1.0  # links[3] index in dominant block
    # absent everything -> zeros, dim unchanged
    assert np.allclose(asm.assemble({}), 0.0)
    # determinism
    assert np.allclose(asm.assemble(full), asm.assemble(full))


def test_qualities_from_health():
    rep = {(1, 2): {"loss_rate": 0.0, "dup_rate": 0.0, "first_word_invalid_frac": 0.0,
                    "crc_bad_frac": 0.0},
           (1, 3): {"loss_rate": 0.2, "dup_rate": 0.0, "first_word_invalid_frac": 0.0,
                    "crc_bad_frac": 0.0}}
    q = qualities_from_health(rep)
    assert q[(1, 2)] == 1.0
    assert 0.0 <= q[(1, 3)] < 1.0
