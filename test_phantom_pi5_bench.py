"""Tests for phantom_pi5_bench.py (20261130-pi5bench-01).

Synthetic-only: no recordings, no serial, no live processes. Small windows and
reps=2 keep the suite fast while exercising the real code paths.
"""
import numpy as np

import phantom_pi5_bench as bench

RESULT_KEYS = {"bench", "label", "window", "repetitions", "statistic",
               "representations_ms", "representations_ms_per_4s_window",
               "live_diagnostics"}
DIAG_KEYS = {"total_ms", "internal_compute_ms", "phase_decode_ms",
             "phase_packets", "periodic_ms", "periodic_status",
             "periodic_elapsed_ms_reported"}


def _run(pts, reps=2):
    return bench.run_bench(pts, reps=reps)


def test_output_schema_stable():
    r = _run(bench.synthetic_points(n=160, seed=1))
    assert RESULT_KEYS <= set(r)
    assert DIAG_KEYS <= set(r["live_diagnostics"])
    assert r["bench"] == "20261130-pi5bench-01"
    assert r["statistic"] == "median"
    assert set(r["representations_ms"]) == set(r["representations_ms_per_4s_window"])


def test_all_timings_positive():
    r = _run(bench.synthetic_points(n=160, seed=2))
    assert all(v > 0 for v in r["representations_ms"].values())
    assert all(v > 0 for v in r["representations_ms_per_4s_window"].values())
    d = r["live_diagnostics"]
    assert d["total_ms"] > 0
    assert d["internal_compute_ms"] > 0


def test_synthetic_points_deterministic():
    a = bench.synthetic_points(n=50, seed=7)
    b = bench.synthetic_points(n=50, seed=7)
    assert a == b
    assert [p["host_ns"] for p in a] == sorted(p["host_ns"] for p in a)


def test_decode_iq_handles_missing_raw():
    pts = bench.synthetic_points(n=40, seed=3)
    iq, phase, kept = bench.decode_iq(pts)
    assert kept == []
    assert iq.size == 0 or len(iq) == 0
    assert phase is None


def test_window_arrays_shapes():
    pts = bench.synthetic_points(n=80, seed=4)
    t_s, amp = bench.window_arrays(pts)
    assert t_s.shape == (80,)
    assert amp.shape == (80, 56)
    assert np.isclose(t_s[0], 0.0)
    assert np.all(np.diff(t_s) > 0)
