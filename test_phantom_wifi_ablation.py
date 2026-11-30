"""Synthetic checks for the ablation helpers: masking, occupancy rates, sustained detection."""
import numpy as np
import pytest

import phantom_adaptive as A
import phantom_wifi_ablation as W


def fake_evidence():
    ex = {s: dict(p=np.array([.2, .3, .5]), info=dict(presence=1.), reason=None) for s in A.EXPERTS}
    return dict(experts=ex, context=dict(light=dict(state="STABLE"), accelerometer=None, flags=["LIGHTING_CHANGING"]))


def test_mask_evidence_selects_experts_and_context():
    ev = fake_evidence()
    m = W.mask_evidence(ev, ("csi1",), context=False)
    assert m["experts"]["csi1"]["p"] is not None
    assert all(m["experts"][r]["p"] is None for r in A.RADARS)
    assert m["context"] == W.EMPTY_CONTEXT
    m2 = W.mask_evidence(ev, A.RADARS, context=True)
    assert m2["experts"]["csi1"]["p"] is None
    assert m2["context"]["flags"] == ["LIGHTING_CHANGING"]
    assert ev["experts"]["radar1"]["p"] is not None  # input untouched


def test_masked_expert_fuses_like_absent_expert():
    ev = fake_evidence()
    p_masked, _ = A.fuse(W.mask_evidence(ev, A.RADARS, context=False), "adaptive", A.FUSION)
    absent = dict(experts={r: ev["experts"][r] for r in A.RADARS}, context=dict(W.EMPTY_CONTEXT))
    p_absent, _ = A.fuse(absent, "adaptive", A.FUSION)
    np.testing.assert_allclose(p_masked, p_absent)


def test_occupancy_rates():
    y = [0, 0, 0, 0, 1, 1, 2, 2]
    pred = [0, 0, 1, 1, 0, 1, 2, 2]
    m = W.summarize(y, pred)
    assert m["occupancy_fpr"] == .5
    assert m["occupancy_fnr"] == .25
    assert m["occupancy_accuracy"] == .625
    assert m["per_class"]["STATIONARY"]["recall"] == .5
    assert m["stationary_recall"] == .5
    assert m["confusion_matrix"][0][1] == 2 and m["confusion_matrix"][1][0] == 1


def test_first_sustained_requires_hold_and_start():
    times = [i*.4 for i in range(9)]  # 0 .. 3.2
    matches = [False, True, False, True, True, True, True, True, True]
    assert W.first_sustained(times, matches, 0., 2.) == pytest.approx(1.2)
    assert W.first_sustained(times, matches, 2., 2.) is None  # trial ends before the hold completes
    assert W.first_sustained([i*.4 for i in range(6)], [True]*6, .4, 2.) is None  # cannot confirm a 2 s hold
    assert W.first_sustained([i*.4 for i in range(9)], [True]*9, .8, 2.) == pytest.approx(.8)
