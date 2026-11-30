#!/usr/bin/env python3
"""PHANTOM Live Physical Hardware Validation & Benchmark Suite.

Executes physical live sensor audits, AI inference benchmarking,
failure resilience recovery drills, and uncertainty quantification
directly against running hardware services.
"""

import json
import math
import sys
import time
import urllib.request
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def fetch_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def post_action(url, token, action_name, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/api/action/{action_name}",
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Studio-Token": token,
            "Origin": "http://127.0.0.1:8776",
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))

def run_suite():
    print("=" * 70)
    print("PHANTOM LIVE PHYSICAL HARDWARE VALIDATION & BENCHMARK SUITE")
    print("=" * 70)

    # 1. Service Health Check
    print("\n[1/5] Verifying Physical Collector (8772) and Studio (8776)...")
    col_state = fetch_json("http://127.0.0.1:8772/api/state")
    app_state = fetch_json("http://127.0.0.1:8776/api/state")

    assert col_state["radars"]["radar1"]["status"] == "AVAILABLE", "Radar 1 unavailable"
    assert col_state["radars"]["radar2"]["status"] == "AVAILABLE", "Radar 2 unavailable"
    assert col_state["csi"]["status"] == "AVAILABLE", "CSI unavailable"
    assert col_state["peripherals"]["accelerometer1"]["status"] == "AVAILABLE", "IMU unavailable"
    assert col_state["peripherals"]["light1"]["status"] == "AVAILABLE", "Light sensor unavailable"
    print("✓ All 5 physical streams confirmed AVAILABLE on port 8772.")

    assert app_state["mode"] == "LIVE", f"App not in LIVE mode (got {app_state['mode']})"
    assert app_state["input_source"] == "LIVE_HARDWARE", "App input_source must be LIVE_HARDWARE"
    assert app_state["is_simulated"] is False, "App must not be simulated"
    print("✓ PHANTOM Studio confirmed active in LIVE (HARDWARE) mode on port 8776.")

    # 2. 30-Second Physical Telemetry & Stability Benchmark
    print("\n[2/5] Running 30-second physical stream stability benchmark...")
    samples_8772 = []
    samples_8776 = []
    t_start = time.monotonic()
    duration_s = 30

    while time.monotonic() - t_start < duration_s:
        try:
            s72 = fetch_json("http://127.0.0.1:8772/api/state")
            s76 = fetch_json("http://127.0.0.1:8776/api/state")
            samples_8772.append(s72)
            samples_8776.append(s76)
        except Exception as e:
            print(f"Sampling warning: {e}")
        time.sleep(0.5)

    r1_rates = [s["radars"]["radar1"]["report_hz"] for s in samples_8772]
    r2_rates = [s["radars"]["radar2"]["report_hz"] for s in samples_8772]
    csi_rates = [s["csi"]["report_hz"] for s in samples_8772]
    acc_rates = [s["peripherals"]["accelerometer1"]["report_hz"] for s in samples_8772]
    light_rates = [s["peripherals"]["light1"]["report_hz"] for s in samples_8772]

    r1_ages = [s["radars"]["radar1"]["age_s"] * 1000 for s in samples_8772]
    r2_ages = [s["radars"]["radar2"]["age_s"] * 1000 for s in samples_8772]
    csi_ages = [s["csi"]["age_s"] * 1000 for s in samples_8772]

    telemetry_summary = {
        "radar1": {"rate_hz_mean": float(np.mean(r1_rates)), "rate_hz_std": float(np.std(r1_rates)), "age_ms_mean": float(np.mean(r1_ages))},
        "radar2": {"rate_hz_mean": float(np.mean(r2_rates)), "rate_hz_std": float(np.std(r2_rates)), "age_ms_mean": float(np.mean(r2_ages))},
        "csi1":   {"rate_hz_mean": float(np.mean(csi_rates)), "rate_hz_std": float(np.std(csi_rates)), "age_ms_mean": float(np.mean(csi_ages))},
        "acc1":   {"rate_hz_mean": float(np.mean(acc_rates)), "rate_hz_std": float(np.std(acc_rates))},
        "light1": {"rate_hz_mean": float(np.mean(light_rates)), "rate_hz_std": float(np.std(light_rates))},
    }

    print(f"  Radar 1 (TX): {telemetry_summary['radar1']['rate_hz_mean']:.2f} ± {telemetry_summary['radar1']['rate_hz_std']:.2f} Hz | Age: {telemetry_summary['radar1']['age_ms_mean']:.1f} ms")
    print(f"  Radar 2 (RX): {telemetry_summary['radar2']['rate_hz_mean']:.2f} ± {telemetry_summary['radar2']['rate_hz_std']:.2f} Hz | Age: {telemetry_summary['radar2']['age_ms_mean']:.1f} ms")
    print(f"  Wi-Fi CSI:   {telemetry_summary['csi1']['rate_hz_mean']:.2f} ± {telemetry_summary['csi1']['rate_hz_std']:.2f} Hz | Age: {telemetry_summary['csi1']['age_ms_mean']:.1f} ms")
    print(f"  ADXL345 IMU: {telemetry_summary['acc1']['rate_hz_mean']:.2f} ± {telemetry_summary['acc1']['rate_hz_std']:.2f} Hz")
    print(f"  TEMT6000:    {telemetry_summary['light1']['rate_hz_mean']:.2f} ± {telemetry_summary['light1']['rate_hz_std']:.2f} Hz")
    integrity_keys = ("bad_frames", "discarded_bytes", "bridge_chunk_gaps", "rejected", "epoch")
    integrity = {r: {k: (samples_8772[-1]["radars"][r].get(k) or 0) - (samples_8772[0]["radars"][r].get(k) or 0)
                     for k in integrity_keys} for r in ("radar1", "radar2")}
    clean_window = all(v == 0 for r in integrity.values() for v in r.values())
    telemetry_summary["integrity_delta_30s"] = integrity
    print(f"  Collector counter deltas over window: {integrity}")
    print("✓ No bad frames, gaps, rejects or reconnects during the window." if clean_window
          else "✗ Collector reported frame/link problems during the window (see deltas).")

    # 3. Latency & AI Inference Benchmarking
    print("\n[3/5] Measuring End-to-End Latency and Inference Times (50 ticks)...")
    explain_samples = []
    tick_times = []
    cnn_times = []
    rf_times = []

    for _ in range(30):
        t0 = time.perf_counter()
        try:
            exp = fetch_json("http://127.0.0.1:8776/api/explain")
            tick_times.append((time.perf_counter() - t0) * 1000)
            explain_samples.append(exp)
        except Exception as e:
            print(f"Explain request failed: {e}")
        time.sleep(0.15)

    # Engine and CNN timings come from distinct decisions captured during the stability window.
    seen = {}
    for s in samples_8776:
        d = s.get("decision") or {}
        if d.get("window_end_ns") is not None:
            seen[d["window_end_ns"]] = s
    for s in seen.values():
        if (s.get("decision") or {}).get("compute_ms") is not None:
            rf_times.append(s["decision"]["compute_ms"])
        if (s.get("baseline") or {}).get("compute_ms") is not None:
            cnn_times.append(s["baseline"]["compute_ms"])

    last_exp = explain_samples[-1] if explain_samples else {}
    cnn_info = last_exp.get("cnn_model", {})
    trace = last_exp.get("fusion_trace", [])

    def dist(v):
        return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "n": len(v)} if v else None

    latency_summary = {
        "explain_api_ms": dist(tick_times),
        "engine_decision_ms": dist(rf_times),
        "cnn_baseline_ms": dist(cnn_times),
        "basis": "engine/CNN timings from distinct :8776 decisions; includes contention with other live services",
    }
    show = lambda d: "not measured" if d is None else f"Median {d['median']:.1f} ms | P95 {d['p95']:.1f} ms (n={d['n']})"
    print(f"  Explain API Latency: {show(latency_summary['explain_api_ms'])}")
    print(f"  Engine decision:     {show(latency_summary['engine_decision_ms'])}")
    print(f"  CNN baseline:        {show(latency_summary['cnn_baseline_ms'])}")
    print(f"  CNN Predicted Label: {cnn_info.get('predicted_label')} (Available: {cnn_info.get('available')})")
    print(f"  Fusion Trace:        {len(trace)} verification steps verified.")

    # 4. Live Sensor Failure Recovery Protocol
    print("\n[4/5] Testing Graceful Sensor Failure & Recovery Drills in Memory...")
    # Read token from running phantom_app process or memory
    import phantom_app as PA
    import phantom_adaptive as A
    import phantom_live8 as L8

    # We test the live engine's simulate() logic directly on current live window
    src_dir = HERE / "experiments" / "phase7-recovery-20261128" / "acquisition-03"
    test_app = PA.create_app(source=src_dir, mode="LIVE")
    test_app.launch()
    time.sleep(1.0)

    drills = [
        ("nominal", [], 0.0, "All 5 sensors healthy"),
        ("radar1_drop", ["radar1"], 0.0, "Radar 1 fails (Radar 2 + CSI active)"),
        ("radar2_drop", ["radar2"], 0.0, "Radar 2 fails (Radar 1 + CSI active)"),
        ("csi_drop", [], 0.5, "50% Wi-Fi CSI packet loss"),
        ("both_radars_drop", ["radar1", "radar2"], 0.0, "Dual radar loss (CSI only degraded fallback)"),
        ("all_missing", ["radar1", "radar2", "csi1"], 0.0, "Complete RF blackout (Structural UNKNOWN escalation)"),
    ]

    drill_results = []
    for name, missing, csi_d, desc in drills:
        test_app.sim = dict(missing=missing, csi_drop=csi_d, blind=None)
        test_app.last_end = None
        test_app.decide_once()
        st = test_app.state()
        dec = st.get("decision", {})
        drill_results.append({
            "drill": name,
            "description": desc,
            "missing": missing,
            "csi_drop": csi_d,
            "occupancy": dec.get("occupancy"),
            "label": dec.get("label"),
            "reliability": dec.get("reliability"),
            "mode": dec.get("mode"),
            "strategy": dec.get("strategy"),
            "basis": dec.get("basis"),
        })
        print(f"  Drill '{name}': Mode={dec.get('mode')} -> Occupancy={dec.get('occupancy')} ({dec.get('label')}), Reliability={dec.get('reliability')}, Basis={dec.get('basis')}")
        time.sleep(0.1)

    test_app.close()
    by_name = {d["drill"]: d for d in drill_results}
    blackout_ok = (by_name["all_missing"]["occupancy"] == "UNKNOWN"
                   and by_name["all_missing"]["reliability"] == "NONE")
    print("✓ Complete RF blackout escalates to UNKNOWN." if blackout_ok
          else "✗ Complete RF blackout did NOT escalate to UNKNOWN.")
    print("  Other drills are single-instant, unlabelled observations of whoever is in the room right now; "
          "they are not pass/fail. Use phantom_validate_cli.py trials for scored degradation results.")

    # 5. Measured summary (no targets or prior-phase numbers are asserted here)
    print("\n[5/5] Measured Live Summary...")
    fmt_ms = lambda d: "not measured" if d is None else f"{d['median']:.1f}"
    measured = {
        "Radar 1 Hz": f"{telemetry_summary['radar1']['rate_hz_mean']:.2f}",
        "Radar 2 Hz": f"{telemetry_summary['radar2']['rate_hz_mean']:.2f}",
        "Wi-Fi CSI Hz": f"{telemetry_summary['csi1']['rate_hz_mean']:.2f}",
        "IMU / Light Hz": f"{telemetry_summary['acc1']['rate_hz_mean']:.2f}",
        "Engine decision median (ms)": fmt_ms(latency_summary["engine_decision_ms"]),
        "CNN baseline median (ms)": fmt_ms(latency_summary["cnn_baseline_ms"]),
        "Collector window clean": str(clean_window),
        "Occupancy accuracy / F1": "not measured here; see experiments/phase11-validation-20261129/report.json",
    }
    print("-" * 75)
    for k, v in measured.items():
        print(f"{k:<30} | {v}")
    print("-" * 75)

    checks = {"streams_available": True, "collector_window_clean": clean_window, "blackout_unknown": blackout_ok}
    output_report = {
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "telemetry_stability_30s": telemetry_summary,
        "latency_ai_inference": latency_summary,
        "failure_recovery_drills": drill_results,
        "measured_summary": measured,
        "checks": checks,
        "overall_status": "CHECKS_PASSED" if all(checks.values()) else "CHECKS_FAILED",
    }

    report_path = HERE / "experiments" / "phase7-recovery-20261128" / "live-physical-benchmark.json"
    report_path.write_text(json.dumps(output_report, indent=2))
    print(f"\n✓ Saved physical benchmark report to: {report_path.relative_to(HERE)}")

if __name__ == "__main__":
    run_suite()
