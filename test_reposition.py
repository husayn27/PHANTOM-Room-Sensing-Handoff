#!/usr/bin/env python3
"""NEW-G reposition tests. SIMULATED streams only."""
import numpy as np

from reposition import RepositionWatcher, reference_from_empty


def _windows(rng, base, gain=1.0, n=8, shift=0.0):
    ws = []
    for _ in range(n):
        w = base[None, :] * (1 + 0.02 * rng.rand(20, 56))
        if shift:
            w = np.roll(w, int(shift), axis=1)  # multipath shape change
        ws.append(w * gain)
    return ws


def test_stable_room_no_alarm():
    rng = np.random.RandomState(0)
    base = rng.rand(56) + 0.5
    ref = reference_from_empty(_windows(rng, base))
    w = RepositionWatcher({("1->2",): None} and {"L": ref}, threshold=0.05,
                          sustain=3)
    for i in range(10):
        r = w.update("L", _windows(rng, base, n=1)[0], now_ns=i * 10**9)
    assert not r["alarmed"] and r["consecutive_bad"] == 0
    assert r["drift"] < 0.05


def test_reposition_alarms_after_sustain():
    rng = np.random.RandomState(1)
    base = rng.rand(56) + 0.5
    ref = reference_from_empty(_windows(rng, base))
    w = RepositionWatcher({"L": ref}, threshold=0.02, sustain=3)
    alarms = []
    for i in range(6):  # shifted multipath every check
        r = w.update("L", _windows(rng, base, n=1, shift=7)[0],
                     now_ns=i * 10**9)
        alarms.append(r["alarmed"])
    assert alarms[:2] == [False, False]  # sustain gate
    assert alarms[2] is True
    # cooldown suppresses immediate re-alarm
    assert alarms[3] is False


def test_gain_change_alone_does_not_drift():
    # win_l2 invariance: pure gain change (AGC) must NOT trigger the alarm
    rng = np.random.RandomState(2)
    base = rng.rand(56) + 0.5
    ref = reference_from_empty(_windows(rng, base))
    w = RepositionWatcher({"L": ref}, threshold=0.02, sustain=2)
    r = None
    for i in range(5):
        r = w.update("L", _windows(rng, base, gain=37.0, n=1)[0],
                     now_ns=i * 10**9)
    assert r["drift"] < 0.02 and not r["alarmed"]


def test_unknown_link_ignored():
    w = RepositionWatcher({"L": np.ones(56)})
    assert w.update("OTHER", np.ones((4, 56))) is None
