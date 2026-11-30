"""Synthetic checks for the fusion variants study: gating rules, degradation transforms,
missing-evidence handling, and the disagreement counters. No recordings or engines involved."""
import numpy as np
import pytest

import phantom_adaptive as A
import phantom_wifi_ablation as W
import phantom_fusion_study as F


def ev(radar1=(.9, .05, .05), radar2=(.9, .05, .05), csi=(.45, .30, .25)):
    """Evidence where radars say EMPTY and CSI leans occupied (occupancy confidence 0.55)."""
    def e(p):
        return dict(p=None if p is None else np.array(p), info={}, reason=None if p else "gone")
    return dict(experts=dict(radar1=e(radar1), radar2=e(radar2), csi1=e(csi)),
                context=dict(W.EMPTY_CONTEXT))


class FakeModel:
    def __init__(self, p):
        self.p = np.asarray(p)

    def predict_proba(self, x):
        return self.p[None, :]


class FakeEngine:
    """Engine.decide shell around A.fuse so gating tests exercise the real adaptive rule."""

    def __init__(self):
        self.cfg = dict(A.FUSION)

    def decide(self, evidence, strategy="adaptive"):
        p, basis = A.fuse(evidence, strategy, self.cfg)
        label = "UNKNOWN" if p is None else A.CLASSES[int(np.argmax(p))]
        return dict(label=label, basis=basis)


def test_drop_experts_nulls_only_targets():
    out = F.drop_experts(ev(), ("radar1",))
    assert out["experts"]["radar1"]["p"] is None
    assert out["experts"]["radar2"]["p"] is not None and out["experts"]["csi1"]["p"] is not None


def test_degrade_csi_shifts_toward_occupied_and_is_deterministic():
    base = ev(csi=(.8, .1, .1))  # CSI says EMPTY
    d1 = F.degrade_csi(base)
    d2 = F.degrade_csi(base)
    np.testing.assert_allclose(d1["experts"]["csi1"]["p"], d2["experts"]["csi1"]["p"])
    p = d1["experts"]["csi1"]["p"]
    assert p.sum() == pytest.approx(1.)
    assert float(1-p[0]) > .2  # occupied mass rises from 0.2 toward the false-occupied mode
    neutral = F.degrade_csi(ev(csi=(.34, .33, .33)))["experts"]["csi1"]["p"]
    assert float(1-neutral[0]) > .5  # a neutral CSI becomes occupied-leaning under the noise model
    np.testing.assert_allclose(p, (1-F.CSI_NOISE_ALPHA)*np.array([.8, .1, .1])+F.CSI_NOISE_ALPHA*np.array(F.CSI_NOISE_Q_BAD))
    assert base["experts"]["csi1"]["p"][0] == .8  # input untouched


def test_apply_scenario_combines_drop_and_degrade():
    out = F.apply_scenario(ev(), F.SCENARIOS["csi_degraded"])
    assert all(out["experts"][s]["p"] is not None for s in A.EXPERTS)
    out = F.apply_scenario(ev(), F.SCENARIOS["both_radar_dropped"])
    assert all(out["experts"][r]["p"] is None for r in A.RADARS)
    assert out["experts"]["csi1"]["p"] is not None


def test_reliability_gate_drops_only_low_confidence_csi():
    assert F.gate_reliability(ev(csi=(.45, .3, .25)), .8)["experts"]["csi1"]["p"] is None  # conf .55 < .8
    assert F.gate_reliability(ev(csi=(.45, .3, .25)), .5)["experts"]["csi1"]["p"] is not None
    assert F.gate_reliability(ev(csi=(.02, .9, .08)), .8)["experts"]["csi1"]["p"] is not None  # confident EMPTY
    assert F.gate_reliability(ev(csi=None), .8)["experts"]["csi1"]["p"] is None  # stays missing


def test_reliability_gate_fixes_single_radar_blindspot_case():
    engine = FakeEngine()
    one_radar = F.drop_experts(ev(radar1=(.9, .05, .05), radar2=None, csi=(.3, .2, .5)), ("radar2",))
    assert engine.decide(one_radar)["label"] != "EMPTY"  # deployed blindspot compensation trusts CSI
    gated = F.gate_reliability(one_radar, .8)
    assert engine.decide(gated)["label"] == "EMPTY"  # gate rejects the uncertain CSI


def test_env_shift_gate_uses_training_reference():
    center, scale = np.zeros(4), np.ones(4)
    fold = dict(csi_center=center, csi_scale=scale, csi_dist_threshold=2.)
    near = F.gate_env_shift(ev(), dict(csi1=np.array([.5, .5, .5, .5]), radar1=None, radar2=None), fold)
    far = F.gate_env_shift(ev(), dict(csi1=np.array([5., 5., 5., 5.]), radar1=None, radar2=None), fold)
    assert near["experts"]["csi1"]["p"] is not None
    assert far["experts"]["csi1"]["p"] is None


def test_confidence_weighted_prefers_confident_expert_and_unknown_when_empty():
    assert F.decide_confidence_weighted(ev(csi=(.1, .1, .8), radar1=(.34, .33, .33), radar2=None)) == 2
    assert F.decide_confidence_weighted(ev(csi=(.34, .33, .33), radar1=(.9, .05, .05), radar2=None)) == 0
    assert F.decide_confidence_weighted(F.drop_experts(ev(), A.EXPERTS)) == F.UNKNOWN


def test_stack_features_missing_flags():
    x = F.stack_evidence(ev(csi=None, radar2=None))
    assert x.shape == (3*3+3+1,)
    np.testing.assert_allclose(x[:3], [.9, .05, .05])
    np.testing.assert_allclose(x[3:6], 0)  # radar2 missing -> zeros
    assert x[9] == 0 and x[10] == 1 and x[11] == 1  # missing flags radar1/radar2/csi1


def test_missing_evidence_maps_to_unknown_never_empty():
    engine, fold = FakeEngine(), dict(tau=.5, csi_center=np.zeros(4), csi_scale=np.ones(4),
                                      csi_dist_threshold=1., lr=None)
    missing = F.drop_experts(ev(), A.EXPERTS)
    for v in ("deployed_adaptive", "confidence_weighted", "reliability_gated", "env_shift_gated"):
        assert F.predict(v, missing, {}, engine, fold) == F.UNKNOWN
    class LR:  # learned fusion must short-circuit before the model when nothing is available
        def predict(self, x):
            raise AssertionError("must not be called with no experts")
    assert F.predict("learned_late_fusion", missing, {}, engine, dict(fold, lr=LR())) == F.UNKNOWN


def test_tune_tau_selects_threshold_that_fixes_false_occupied():
    engine = FakeEngine()
    # Single radar sees EMPTY correctly; CSI says occupied with confidence .55 on EMPTY rows
    # (blindspot compensation would import it) and confidently STATIONARY on occupied rows.
    probs = dict(radar1=np.array([[.9, .05, .05]]*4+[[.15, .15, .7]]*2),
                 radar2=np.array([None]*6, dtype=object),
                 csi1=np.array([[.42, .03, .55]]*2+[[.05, .5, .45]]*2+[[.02, .08, .9]]*2))
    y = np.array([0, 0, 1, 1, 2, 2])
    tau_lo, f1_lo = F.tune_tau(engine, probs, y, grid=(.5,))
    assert tau_lo == .5 and f1_lo < 1.  # ungated: CSI false-occupied votes hurt
    tau, f1 = F.tune_tau(engine, probs, y, grid=(.5, .6, .95))
    assert tau == .6  # rejects the .55-confidence false-occupied votes, keeps the .9-confidence ones
    assert f1 == 1.


def test_disagreement_rows_and_gate_flags():
    records = [dict(block=1, trial="T1", end_ns=1, label=0, csi_dist=3.,
                    ev=ev(csi=(.3, .4, .3))),          # CSI occupied (.7), radars empty, truth EMPTY
               dict(block=1, trial="T2", end_ns=2, label=1, csi_dist=.1,
                    ev=ev(csi=(.3, .4, .3))),          # same disagreement but CSI correct
               dict(block=1, trial="T3", end_ns=3, label=0, csi_dist=.1,
                    ev=ev(csi=(.8, .1, .1)))]          # no disagreement
    folds = {1: dict(tau=.8, csi_dist_threshold=2.)}
    rows = F.disagreement_rows(records, folds)
    assert len(rows) == 2
    false_occ = [r for r in rows if r["trial"] == "T1"][0]
    assert false_occ["csi_says_occupied"] and not false_occ["csi_correct"]
    assert false_occ["reliability_gate_would_reject"]  # conf .7 < .8
    assert false_occ["env_shift_gate_would_reject"]    # dist 3 > 2
    other = [r for r in rows if r["trial"] == "T2"][0]
    assert other["csi_correct"] and not other["env_shift_gate_would_reject"]
