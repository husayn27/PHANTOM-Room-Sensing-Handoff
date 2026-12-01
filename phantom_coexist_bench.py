#!/usr/bin/env python3
"""phantom-hardware HDI Phase 3: radio coexistence benchmark (MEASURE).

Measures whether BLE scanning degrades Wi-Fi CSI acquisition on the four-
ESP32 deployment. CSI is PRIMARY and must never silently degrade: this
harness quantifies the impact and refuses to draw conclusions without data.

Design: sample the collector's /api/state during timed phases
("csi_only" baseline, then "csi_ble" with a BLE scanner active), and
compare CSI report rate, rate stability (p10), and sequence-loss estimates.
The BLE scanner is injected (host-side via bleak, or an ESP32 firmware
variant): this module owns the measurement, not the scanner. ESP32-side BLE
scan firmware is a separate, gated, hardware-tested deliverable - host-side
scanning (the acquisition laptop) has no ESP32 radio impact by construction
and is the reference configuration.

Every report is marked MEASUREMENT with the exact observer setup; simulated
fixtures in tests are labeled simulated and never mixed into reports.
"""
import json
import time
import urllib.request

SCHEMA = "phantom-hdi-coexist-bench-v1"

VERDICT_OK = "NO MEASURABLE DEGRADATION"
VERDICT_DEGRADED = "CSI DEGRADED UNDER BLE"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"


def sample_collector(url, duration_s, clock=time.monotonic, sleep=time.sleep,
                     poll_s=0.5):
    """Poll {url}/api/state for duration_s; return per-poll csi report_hz
    and (if present) cumulative sequence-loss counters. Hardware-only path;
    tests inject a fake fetcher."""
    samples = []
    t0 = clock()
    while clock() - t0 < duration_s:
        try:
            with urllib.request.urlopen(url + "/api/state", timeout=3) as r:
                d = json.load(r)
            csi = d.get("csi") or {}
            samples.append({"t": clock() - t0,
                            "hz": csi.get("report_hz"),
                            "loss": csi.get("seq_loss_total"),
                            "sync_res_ms": csi.get("sync_residual_ms")})
        except Exception:
            samples.append({"t": clock() - t0, "hz": None})
        sleep(poll_s)
    return samples


def phase_stats(samples):
    """Aggregate one phase: mean/p10 rate over valid samples, loss delta,
    sample coverage. Values are None-safe (missing keys -> excluded)."""
    hz = sorted(s["hz"] for s in samples if s.get("hz") is not None)
    out = {"n_samples": len(samples), "n_valid": len(hz)}
    if hz:
        out["hz_mean"] = round(sum(hz) / len(hz), 2)
        out["hz_p10"] = round(hz[max(0, int(0.1 * (len(hz) - 1)))], 2)
    losses = [s["loss"] for s in samples if s.get("loss") is not None]
    if len(losses) >= 2:
        out["seq_loss_delta"] = losses[-1] - losses[0]
    res = [s["sync_res_ms"] for s in samples if s.get("sync_res_ms") is not None]
    if res:
        out["sync_res_ms_mean"] = round(sum(res) / len(res), 2)
    return out


def compare(baseline, treatment, rate_floor_hz=18.0, degrade_frac=0.05):
    """Verdict logic. DEGRADED if the treatment mean drops by more than
    degrade_frac vs baseline OR below the collector's 18 Hz healthy floor.
    INCONCLUSIVE when either phase lacks valid samples."""
    if not baseline.get("hz_mean") or not treatment.get("hz_mean"):
        return {"verdict": VERDICT_INCONCLUSIVE,
                "reason": "missing CSI rate samples in at least one phase"}
    drop = (baseline["hz_mean"] - treatment["hz_mean"]) / baseline["hz_mean"]
    out = {"drop_frac": round(drop, 4),
           "baseline_hz": baseline["hz_mean"],
           "treatment_hz": treatment["hz_mean"]}
    if "seq_loss_delta" in baseline and "seq_loss_delta" in treatment:
        out["loss_delta_change"] = (treatment["seq_loss_delta"]
                                    - baseline["seq_loss_delta"])
    if treatment["hz_mean"] < rate_floor_hz or drop > degrade_frac:
        out["verdict"] = VERDICT_DEGRADED
        out["reason"] = (f"treatment mean {treatment['hz_mean']} Hz vs "
                         f"baseline {baseline['hz_mean']} Hz "
                         f"(drop {drop:.1%}, floor {rate_floor_hz} Hz)")
    else:
        out["verdict"] = VERDICT_OK
        out["reason"] = (f"treatment within {degrade_frac:.0%} of baseline "
                         f"and above the {rate_floor_hz} Hz floor")
    return out


def run(collector_url, phase_s=60, ble_controller=None, clock=time.monotonic,
        sleep=time.sleep, sampler=sample_collector):
    """Two-phase benchmark. ble_controller: object with start()/stop()
    (e.g. host-side bleak scanner or ESP32 firmware scan trigger); None
    measures two back-to-back CSI-only phases (validity check of the bench
    itself - drift between identical phases calibrates the noise floor)."""
    phases = []
    base = sampler(collector_url, phase_s, clock=clock, sleep=sleep)
    phases.append({"phase": "csi_only", "stats": phase_stats(base)})
    if ble_controller is not None:
        ble_controller.start()
    try:
        treat = sampler(collector_url, phase_s, clock=clock, sleep=sleep)
    finally:
        if ble_controller is not None:
            ble_controller.stop()
    label = "csi_ble" if ble_controller is not None else "csi_only_repeat"
    phases.append({"phase": label, "stats": phase_stats(treat)})
    verdict = compare(phases[0]["stats"], phases[1]["stats"])
    return {"schema": SCHEMA, "kind": "MEASUREMENT",
            "collector_url": collector_url, "phase_s": phase_s,
            "ble": "none" if ble_controller is None else "active",
            "phases": phases, "comparison": verdict,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": ("CSI is primary; any DEGRADED verdict blocks BLE-on-"
                     "ESP32 deployment until resolved. Host-laptop BLE "
                     "scanning does not touch the ESP32 radios.")}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collector-url", default="http://localhost:8772")
    p.add_argument("--phase-s", type=float, default=60)
    p.add_argument("--with-ble", action="store_true",
                   help="start a host-side BLE scanner during phase 2 "
                        "(requires the optional bleak dependency)")
    args = p.parse_args()
    controller = None
    if args.with_ble:
        try:
            from phantom_ble_scan import HostBleScanner
            controller = HostBleScanner()
        except ImportError:
            raise SystemExit("host BLE scanning needs phantom_ble_scan.py "
                             "with bleak installed (pip install bleak)")
    report = run(args.collector_url, phase_s=args.phase_s,
                 ble_controller=controller)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
