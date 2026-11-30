"""Cycle-3 Phase 15: Pi 5 readiness benchmarks for the Wi-Fi additions.

MAC-MEASURED timings (Apple Silicon, Python 3.14) of the cycle-3 live additions:
  1. phantom_csi_reps.py per-representation fit/transform on a REAL 30 s, 20 Hz
     window from the sustained-20 Hz soak (kind=="csi_packet").
  2. phantom_wifi.diagnostics on the same window, including the phase decode
     (phantom_csi20.iq_from_line per packet + sanitize_phase_iq) and
     phantom_periodic.analyze_window — total and per-component ms.
  3. phantom_periodic.analyze_window standalone.

Deterministic: fixed packet selection (last contiguous 30 s segment), fixed
repetition count, median-of-N timings. stdlib + numpy + scipy only.

Usage: python3 phantom_pi5_bench.py [--reps N] [--window-s 30] [--out PATH]
Writes experiments/wifi-research/20261130-pi5bench-01/results.json by default.
"""
import argparse
import json
import os
import time

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
EVENTS = os.path.join(
    REPO, "recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz",
    "radar2", "events.jsonl")
OUT_DIR = os.path.join(REPO, "experiments/wifi-research/20261130-pi5bench-01")

BENCH = "20261130-pi5bench-01"
GAP_NS = 1_000_000_000          # contiguity break, mirrors phantom_wifi.diagnostics


def load_window(events_path=EVENTS, window_s=30.0):
    """Last contiguous ~window_s segment of csi_packet events -> point dicts.

    Point shape matches what phantom_wifi.diagnostics consumes live:
    host_ns, epoch, sequence, values.spectrum, raw_hex.
    """
    pts = []
    with open(events_path) as f:
        for line in f:
            ev = json.loads(line)
            if ev.get("kind") != "csi_packet":
                continue
            p = ev["payload"]
            vals = p.get("values") or {}
            if "spectrum" not in vals:
                continue
            pts.append({
                "host_ns": p["host_ns"],
                "epoch": p.get("epoch"),
                "sequence": p.get("sequence", len(pts)),
                "values": {"spectrum": vals["spectrum"]},
                "raw_hex": p.get("raw_hex"),
            })
    if not pts:
        raise ValueError("no csi_packet events with spectra found")
    end_ns = pts[-1]["host_ns"]
    pts = [p for p in pts if end_ns - window_s * 1e9 < p["host_ns"] <= end_ns]
    start = 0
    for i in range(1, len(pts)):
        if (pts[i]["host_ns"] - pts[i - 1]["host_ns"] > GAP_NS
                or pts[i].get("epoch") != pts[i - 1].get("epoch")):
            start = i
    return pts[start:]


def decode_iq(pts):
    """Phase-decode path: iq_from_line per packet + sanitize_phase_iq."""
    from phantom_csi20 import iq_from_line, sanitize_phase_iq
    rows = []
    kept = []
    for p in pts:
        raw = p.get("raw_hex")
        if not raw:
            continue
        try:
            rows.append(iq_from_line(bytes.fromhex(raw)))
            kept.append(p)
        except Exception:
            continue
    iq = np.asarray(rows, dtype=np.complex128)
    phase = sanitize_phase_iq(iq) if len(iq) >= 20 else None
    return iq, phase, kept


def window_arrays(pts):
    t_s = (np.array([p["host_ns"] for p in pts], dtype=float)
           - pts[0]["host_ns"]) / 1e9
    amp = np.array([p["values"]["spectrum"] for p in pts], dtype=float)
    return t_s, amp


def _median_ms(fn, reps):
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    return samples[len(samples) // 2]


def run_bench(pts, reps=7):
    import phantom_csi_reps as reps_mod
    import phantom_periodic
    import phantom_wifi

    t_s, amp = window_arrays(pts)
    iq, phase, _ = decode_iq(pts)
    if iq.ndim != 2 or iq.shape[0] < 20:
        # No decodable raw payloads (e.g. synthetic test points): deterministic
        # I/Q stand-in so the iq-dependent representations are still exercised.
        iq = amp.astype(np.complex128) * np.exp(
            1j * np.linspace(0.0, 0.5, amp.shape[1]))
        phase = None
    iq56 = (iq[:, [k % 64 for k in reps_mod.CARRIERS]]
            if iq.shape[1] == 64 else iq)
    fs = reps_mod.FS
    n_win = len(list(reps_mod._windowed(amp, iq56, fs,
                                        reps_mod.WINDOW_S, reps_mod.HOP_S)))

    # 1. Representation fit/transform cost (motion-index series over the window).
    rep_ms = {}
    for name in reps_mod.REPRESENTATIONS:
        rep_ms[name] = _median_ms(
            lambda n=name: reps_mod.motion_index_series(n, amp, iq56, fs), reps)

    # 2. Live diagnostics path: total plus per-component breakdown.
    end_ns = pts[-1]["host_ns"]
    diag_total_ms = _median_ms(lambda: phantom_wifi.diagnostics(pts, end_ns), reps)
    internal = sorted(
        float(phantom_wifi.diagnostics(pts, end_ns).get("compute_ms", 0.0))
        for _ in range(reps))
    internal_median = internal[len(internal) // 2]
    diag = phantom_wifi.diagnostics(pts, end_ns)
    phase_decode_ms = _median_ms(lambda: decode_iq(pts), reps)
    periodic_ms = _median_ms(
        lambda: phantom_periodic.analyze_window(t_s, amp, phase, reps_mod.FS),
        reps)

    return {
        "bench": BENCH,
        "label": "MAC-MEASURED (Apple Silicon, Python %s); Pi 5 figures are ESTIMATE" % os.sys.version.split()[0],
        "window": {
            "source": os.path.relpath(EVENTS, REPO),
            "packets": len(pts),
            "duration_s": round(float(t_s[-1] - t_s[0]), 3),
            "reps_window_s": reps_mod.WINDOW_S,
            "reps_hop_s": reps_mod.HOP_S,
            "reps_windows_per_call": n_win,
        },
        "repetitions": reps,
        "statistic": "median",
        "representations_ms": {k: round(v, 3) for k, v in sorted(rep_ms.items())},
        "representations_ms_per_4s_window": {
            k: round(v / max(1, n_win), 4) for k, v in sorted(rep_ms.items())},
        "live_diagnostics": {
            "total_ms": round(diag_total_ms, 3),
            "internal_compute_ms": round(internal_median, 3),
            "phase_decode_ms": round(phase_decode_ms, 3),
            "phase_packets": diag.get("phase", {}).get("packets"),
            "periodic_ms": round(periodic_ms, 3),
            "periodic_status": diag.get("periodic", {}).get("status"),
            "periodic_elapsed_ms_reported": diag.get("periodic", {}).get("elapsed_ms"),
        },
    }


def synthetic_points(n=200, seed=0):
    """Small deterministic synthetic point list for tests."""
    rng = np.random.default_rng(seed)
    base_ns = 1_700_000_000_000_000_000
    pts = []
    for i in range(n):
        pts.append({
            "host_ns": base_ns + i * 50_000_000,
            "epoch": 1,
            "sequence": i,
            "values": {"spectrum": (100 + rng.normal(0, 5, 56)).tolist()},
            "raw_hex": None,
        })
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--events", default=EVENTS)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "results.json"))
    args = ap.parse_args()
    pts = load_window(args.events, args.window_s)
    result = run_bench(pts, reps=args.reps)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
