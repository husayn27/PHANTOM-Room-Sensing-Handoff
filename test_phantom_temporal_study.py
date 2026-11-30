"""Synthetic-changepoint tests for the Phase 9 temporal-reasoning primitives in phantom_temporal_study.py.

Every sequence here is synthetic with known changepoints; no recordings, engines or serial ports are involved.
"""
import numpy as np
import pytest

from phantom_temporal_study import (cusum_states, dual_timescale_states, false_transitions, fit_hmm,
                                    spr_states, sustained_latency, viterbi)

HOP = 0.4


def changepoint_probs(n1, n2, hi=.9, lo=.1, noise=.02, seed=0):
    """Per-hop P(occupied): ~lo for n1 hops, ~hi for n2 hops (known changepoint at n1)."""
    rng = np.random.default_rng(seed)
    p1 = np.clip(rng.normal(lo, noise, n1), 1e-3, 1-1e-3)
    p2 = np.clip(rng.normal(hi, noise, n2), 1e-3, 1-1e-3)
    return np.concatenate([p1, p2])


# --------------------------------------------------------------- dual timescale

def test_dual_timescale_detects_known_entry_and_exit():
    short = np.concatenate([np.full(10, .1), np.full(20, .9), np.full(15, .1)])
    long = np.concatenate([np.full(10, .1), np.full(28, .95), np.full(7, .2)])  # long lags the exit
    out = dual_timescale_states(short, long, enter_hi=.5, exit_lo=.5, hops=2, long_exit=.9)
    assert not out[:11].any(), "no occupied before the changepoint + 1 hop"
    assert out[11], "entry declared 1 hop after the changepoint (hops=2: indices 10 and 11)"
    assert out[11:31].all(), "occupied throughout the known occupied segment"
    # exit: short drops at index 30, but long stays high until index 37, so exit needs long <= .9
    assert out[33], "still occupied while the long window says occupied (exit blocked)"
    assert not out[39], "exit declared once the long estimator also falls"
    assert not out[-1]


def test_dual_timescale_blocks_exit_while_long_window_high():
    short = np.concatenate([np.full(5, .9), np.full(10, .05)])  # short says clearly empty
    long = np.full(15, .99)                                     # long window still occupied
    out = dual_timescale_states(short, long, hops=1, long_exit=.9)
    assert out[:5].all() and out[5:].all(), "no exit while long P(occ) > long_exit"


def test_dual_timescale_nan_holds_state():
    short = np.array([.1, .1, .9, np.nan, .9, .9, .1, .1])
    long = np.where(np.isnan(short), np.nan, short)
    out = dual_timescale_states(short, long, hops=2, long_exit=.9)
    assert not out[4], "NaN hop breaks the consecutive-entry run"
    assert out[5] and out[6], "entry declared once two consecutive high hops follow the NaN"
    assert not out[-1], "exit declared after two consecutive low hops"


# ------------------------------------------------------------------ SPR

def test_spr_crosses_thresholds_at_known_changepoints():
    p = changepoint_probs(10, 20, hi=.9, lo=.1)
    p = np.concatenate([p, np.full(15, .1)])
    out = spr_states(p, up=3., down=3.)
    first_true = int(np.argmax(out))
    # accumulator starts clamped at -3 after the low segment; +~2.2/hop crosses +3 on the 2nd-3rd high hop
    assert 10 <= first_true <= 12, f"entry near changepoint, got {first_true}"
    assert out[12:29].all()
    last_seg = np.where(~out)[0]
    assert last_seg[-1] == len(out)-1, "exit declared after the second changepoint"


def test_spr_no_flip_on_persistent_low_probability():
    out = spr_states(np.full(50, .05), up=3., down=3.)
    assert not out.any()


def test_spr_clamps_accumulator_between_flips():
    # Long strongly-empty stretch: entry after the changepoint must not be delayed by accumulated negative llr.
    p = np.concatenate([np.full(200, .01), np.full(5, .95)])
    out = spr_states(p, up=3., down=3.)
    assert int(np.argmax(out)) <= 202, "clamped accumulator recovers quickly after a long quiet stretch"


def test_spr_nan_adds_nothing():
    p = np.array([.1, .1, .9, .9, np.nan, .9, .9])
    out = spr_states(p, up=2., down=2.)
    assert out[-1]


# ------------------------------------------------------------------ HMM

def synthetic_hmm_data(seed=1):
    rng = np.random.default_rng(seed)
    centers = np.array([[.85, .1, .05], [.1, .8, .1], [.1, .15, .75]])
    labels = np.repeat([0, 1, 2], 60)
    probs = np.clip(rng.normal(centers[labels], .03), 1e-3, 1)
    probs = probs/probs.sum(1, keepdims=True)
    return probs, labels, centers


def test_fit_hmm_and_viterbi_recover_known_segments():
    probs, labels, centers = synthetic_hmm_data()
    model = fit_hmm(probs, labels, stay=.95)
    # decode a sequence with known changepoints: EMPTY x15, WALKING x10, STATIONARY x15
    rng = np.random.default_rng(2)
    truth = np.repeat([0, 2, 1], [15, 10, 15])
    obs = np.clip(rng.normal(centers[truth], .03), 1e-3, 1)
    obs = obs/obs.sum(1, keepdims=True)
    path = viterbi(model, obs)
    assert (path == truth).mean() > .9, "Viterbi recovers the known segments"
    assert set(path) == {0, 1, 2}


def test_viterbi_stay_penalty_smooths_transitions():
    probs, labels, centers = synthetic_hmm_data()
    switches = lambda path: int((np.diff(path) != 0).sum())
    hi_counts, lo_counts = [], []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        truth = np.repeat([0, 2, 1], [15, 10, 15])
        obs = np.clip(rng.normal(centers[truth], .2), 1e-3, 1)  # noisy emissions
        obs = obs/obs.sum(1, keepdims=True)
        hi_counts.append(switches(viterbi(fit_hmm(probs, labels, stay=.98), obs)))
        lo_counts.append(switches(viterbi(fit_hmm(probs, labels, stay=.40), obs)))
    assert np.mean(hi_counts) < np.mean(lo_counts), "higher stay probability yields fewer transitions"
    assert np.mean(hi_counts) <= 4, "high-stay path stays close to the two true changepoints"


def test_viterbi_nan_row_keeps_prior_state():
    probs, labels, centers = synthetic_hmm_data()
    model = fit_hmm(probs, labels, stay=.95)
    obs = np.tile(centers[1], (8, 1))
    obs[4] = np.nan
    path = viterbi(model, obs)
    assert (path == 1).all()


# ------------------------------------------------------------------ CUSUM

def test_cusum_entry_and_exit_at_known_changepoints():
    motion = np.concatenate([np.full(10, .01), np.full(15, .10), np.full(15, .01)])
    out = cusum_states(motion, k=.03, h_enter=.1, h_exit=.1)
    first = int(np.argmax(out))
    # upward increments .07/hop -> h=.1 crossed on the 2nd high-motion hop
    assert first in (10, 11), f"entry near changepoint, got {first}"
    # downward increments .02/hop -> h=.1 crossed 5 hops after the downward changepoint (index 25)
    drops = np.where(~out[first:])[0]
    assert len(drops) and first+drops[0] in (28, 29, 30), "exit after the downward changepoint"


def test_cusum_no_trigger_on_steady_motion():
    rng = np.random.default_rng(3)
    out = cusum_states(rng.normal(.02, .002, 60), k=.03, h_enter=.1, h_exit=.1)
    assert not out.any()
    out_hi = cusum_states(rng.normal(.10, .002, 60), k=.03, h_enter=.1, h_exit=.1)
    assert out_hi[:2].any() and out_hi[-1], "rises once and never false-exits on steady high motion"


def test_cusum_reference_level_controls_sensitivity():
    motion = np.concatenate([np.full(6, .05), np.full(12, .06)])
    low_k = cusum_states(motion, k=.04, h_enter=.1, h_exit=.1)
    high_k = cusum_states(motion, k=.07, h_enter=.1, h_exit=.1)
    assert low_k.any() and not high_k.any(), "motion above k triggers entry, below k never does"


# ------------------------------------------------------------------ shared helpers

def test_sustained_latency_hold_rule():
    times = np.arange(0, 20, HOP)   # 50 hops, 0..19.6 s
    occ = np.zeros(len(times), bool)
    occ[25:27] = True               # 10.0-10.4 s blip: not sustained for 2 s
    occ[30:] = True                 # sustained occupancy from 12.0 s
    assert sustained_latency(times, occ, 2.0, want=True, hold_s=2.) == pytest.approx(10.0)
    assert sustained_latency(times, occ, 18.0, want=True, hold_s=2.) is None, "too late to confirm 2 s hold"
    # exit (want=False): room is vacant at the cue; detection on the first hop at/after the cue
    assert sustained_latency(times, occ, 1.5, want=False, hold_s=2.) == pytest.approx(0.1)
    assert sustained_latency(times, occ, 13.0, want=False, hold_s=2.) is None, "occupied forever after 13 s"


def test_false_transitions_counts_rising_edges():
    assert false_transitions([False, True, True, False, True]) == 2
    assert false_transitions([False]*10) == 0
    assert false_transitions([]) == 0
